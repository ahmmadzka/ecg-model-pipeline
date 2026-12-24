"""Sampling per epoch, pemilihan checkpoint, dan training loop."""
import hashlib
import time
from decimal import Decimal

import numpy as np
import tensorflow as tf
from sklearn.metrics import log_loss
from tensorflow import keras

from ecg_evaluation import classification_metrics
from ecg_models import build_model
from ecg_preprocessing import augment, normalize
from ecg_utils import (ROOT, load_ptbxl, load_statistics, read_csv, read_json, run_dir, split_indices,
                       training_indices, write_csv, write_json)

EPOCH_SIZE, BATCH_SIZE, MAX_EPOCHS, PATIENCE = 6560, 32, 60, 10


def sample_counts(expected, labels, seed, epoch, identity):
    """Jumlah pengambilan setiap rekaman pada satu epoch (0, 1, atau 2) sesuai nilai harapannya."""
    key = int.from_bytes(hashlib.sha256(identity.encode()).digest()[:4], "little")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 22430, key]))
    counts = np.zeros(len(expected), dtype="int64")
    for c in range(3):
        index = np.flatnonzero(labels == c)
        quota = int(round(float(expected[index].sum())))
        queue = np.roll(rng.permutation(index), -epoch % len(index))
        h = np.clip(expected[queue], 0, 2)
        whole = np.floor(h + 1e-12).astype("int64")
        fraction = np.maximum(h - whole, 0)
        missing = quota - int(whole.sum())
        if missing:
            offset = (float(rng.random()) + epoch * ((5 ** 0.5 - 1) / 2)) % 1
            edges = np.cumsum(fraction)
            edges[-1] = float(missing)
            np.add.at(whole, np.searchsorted(edges, offset + np.arange(missing), side="right"), 1)
        counts[queue] = whole
    assert counts.sum() == EPOCH_SIZE and counts.max() <= 2
    return counts


class EpochSampler:
    """Urutan 6.560 sampel untuk setiap epoch.

    Kohort 6560: setiap rekaman digunakan tepat satu kali.
    Kohort 7459: rekaman diambil menurut reference/sampling_recipe_7459.csv.
    """

    def __init__(self, cohort, labels, seed):
        self.cohort, self.labels, self.seed = cohort, np.asarray(labels), seed
        if cohort == "7459":
            recipe = read_csv(ROOT / "reference/sampling_recipe_7459.csv")
            self.expected = np.array([float(r["expected_per_epoch"]) for r in recipe])
            self.identity = read_json(ROOT / "reference/sampler_7459.json")["sampling_identity"]

    def order(self, epoch, rng):
        if self.cohort == "6560":
            return rng.permutation(len(self.labels))
        counts = sample_counts(self.expected, self.labels, self.seed, epoch, self.identity)
        return np.repeat(np.arange(len(counts)), counts)[rng.permutation(EPOCH_SIZE)]


class CheckpointRule:
    """Pemilihan epoch berdasarkan Macro-F1 validation dan early stopping."""

    TOLERANCE = Decimal("0.0001")

    def __init__(self):
        self.history, self.reference, self.stale = [], None, 0

    def tied_best(self):
        """Seluruh epoch dengan selisih Macro-F1 kurang dari toleransi terhadap nilai tertinggi."""
        highest = max(Decimal(str(h["macro_f1"])) for h in self.history)
        return [h for h in self.history if highest - Decimal(str(h["macro_f1"])) < self.TOLERANCE]

    def best(self):
        return min(self.tied_best(), key=lambda h: (h["ce"], h["epoch"]))

    def update(self, epoch, macro_f1, ce):
        """Catat satu epoch. Mengembalikan True bila training harus dihentikan."""
        self.history.append(dict(epoch=epoch, macro_f1=macro_f1, ce=ce))
        value = Decimal(str(macro_f1))
        if self.reference is None or value - self.reference > self.TOLERANCE:
            self.reference, self.stale = value, 0
        else:
            self.stale += 1
        return self.stale >= PATIENCE


def make_steps(model, class_weights):
    """Training step (AdamW, weighted cross-entropy) dan prediction step."""
    optimizer = keras.optimizers.AdamW(learning_rate=3e-4, weight_decay=1e-4, beta_1=0.9, beta_2=0.999,
                                       epsilon=1e-7, global_clipnorm=1.0)
    optimizer.build(model.trainable_variables)
    weights = tf.constant(class_weights, dtype=tf.float32)

    @tf.function(input_signature=[tf.TensorSpec([None, 1000, 1], tf.float32), tf.TensorSpec([None], tf.int32)])
    def train_step(x, y):
        with tf.GradientTape() as tape:
            p = model(x, training=True)
            loss = tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y, p) * tf.gather(weights, y))
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    @tf.function(input_signature=[tf.TensorSpec([None, 1000, 1], tf.float32)])
    def predict_step(x):
        return model(x, training=False)

    return train_step, predict_step


def load_split(cohort):
    """Sinyal dan label data latih serta data validation."""
    rows, signals = load_ptbxl()
    labels = np.array([r["label_index"] for r in rows], dtype="int32")
    train, validation = training_indices(rows, cohort), split_indices(rows, "validation")
    return np.asarray(signals[train]), labels[train], np.asarray(signals[validation]), labels[validation]


def train_run(cohort, architecture, seed, max_epochs=MAX_EPOCHS):
    """Latih satu model dan simpan hasilnya ke outputs/runs/<cohort>_<architecture>_s<seed>/."""
    folder = run_dir(cohort, architecture, seed)
    if (folder / "result.json").exists():
        raise FileExistsError(f"Run {folder.name} sudah tersedia.")
    folder.mkdir(parents=True, exist_ok=True)
    for file in folder.glob("epoch_*.weights.h5"):  # sisa run yang terhenti
        file.unlink()

    tf.config.experimental.enable_op_determinism()
    statistics = load_statistics(cohort)
    mean, sd = statistics["mean"], statistics["sd"]
    x_train, y_train, x_val, y_val = load_split(cohort)
    z_val = np.stack([normalize(x, mean, sd) for x in x_val])[..., None]

    model = build_model(architecture, seed)
    train_step, predict_step = make_steps(model, statistics["class_weights"])
    sampler, rule = EpochSampler(cohort, y_train, seed), CheckpointRule()
    order_rng = np.random.default_rng(seed)
    augment_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))

    def predict(z):
        return np.concatenate([predict_step(z[i:i + BATCH_SIZE]).numpy() for i in range(0, len(z), BATCH_SIZE)])

    history, val_predictions, started = [], {}, time.time()
    for epoch in range(1, max_epochs + 1):
        order, total = sampler.order(epoch, order_rng), 0.0
        for i in range(0, len(order), BATCH_SIZE):
            index = order[i:i + BATCH_SIZE]
            z = np.stack([normalize(augment(x, augment_rng), mean, sd) for x in x_train[index]])[..., None]
            loss = float(train_step(z, y_train[index]))
            if not np.isfinite(loss):
                raise FloatingPointError(f"Loss tidak valid pada epoch {epoch}")
            total += loss * len(index)
        p = predict(z_val)
        metrics, ce = classification_metrics(y_val, p), float(log_loss(y_val, p, labels=[0, 1, 2]))
        stop = rule.update(epoch, metrics["macro_f1"], ce)
        history.append(dict(epoch=epoch, train_loss=total / len(order), val_ce=ce, val_accuracy=metrics["accuracy"],
                            val_macro_f1=metrics["macro_f1"]))
        val_predictions[epoch] = p
        model.save_weights(folder / f"epoch_{epoch:02d}.weights.h5")
        keep = {h["epoch"] for h in rule.tied_best()}  # epoch lain tidak mungkin terpilih lagi
        for file in folder.glob("epoch_*.weights.h5"):
            if int(file.name[6:8]) not in keep:
                file.unlink()
        print(f"epoch {epoch:2d} | train loss {total / len(order):.4f} | val CE {ce:.4f} | "
              f"val Macro-F1 {metrics['macro_f1']:.4f} | best epoch {rule.best()['epoch']} | {time.time() - started:.0f} s")
        if stop:
            print(f"Early stopping: {PATIENCE} epoch tanpa peningkatan.")
            break

    best = rule.best()
    model.load_weights(folder / f"epoch_{best['epoch']:02d}.weights.h5")
    np.testing.assert_allclose(predict(z_val), val_predictions[best["epoch"]], atol=1e-6)
    model.save(folder / "model.keras")
    np.savez(folder / "predictions_validation.npz", p=val_predictions[best["epoch"]], y=y_val)
    write_csv(folder / "history.csv", history)
    write_json(folder / "result.json", dict(
        cohort=cohort, training_records=len(y_train), architecture=architecture, seed=seed, completed_epochs=len(history),
        selected_epoch=best["epoch"], validation_macro_f1=best["macro_f1"], validation_ce=best["ce"], mean=mean, sd=sd,
        class_weights=statistics["class_weights"], duration_seconds=round(time.time() - started)))
    for file in folder.glob("epoch_*.weights.h5"):
        file.unlink()
    return folder
