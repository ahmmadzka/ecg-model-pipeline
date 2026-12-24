"""Metrik klasifikasi dan inference pada tingkat rekaman."""
import numpy as np

from ecg_preprocessing import normalize, windows
from ecg_utils import load_ptbxl, load_run, load_sph, split_indices


def classification_metrics(y, p):
    """Confusion matrix dan metrik tiga kelas dari probabilitas p berbentuk [N, 3]."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y, p.argmax(1)), 1)
    tp, actual, predicted = cm.diagonal(), cm.sum(1), cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(3), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(3), where=actual > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(3), where=precision + recall > 0)
    return dict(accuracy=float(tp.sum() / cm.sum()), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), macro_f1=float(f1.mean()), precision=precision.tolist(),
                recall=recall.tolist(), f1=f1.tolist(), confusion_matrix=cm.tolist())


def predict_records(model, signals, mean, sd, batch_size=128):
    """Probabilitas per rekaman, yaitu rata-rata probabilitas seluruh window rekaman tersebut."""
    import tensorflow as tf

    @tf.function(input_signature=[tf.TensorSpec([None, 1000, 1], tf.float32)])
    def predict(x):
        return model(x, training=False)

    segments, owner = [], []
    for i, signal in enumerate(signals):
        for segment in windows(signal):
            segments.append(normalize(segment, mean, sd))
            owner.append(i)
    z = np.stack(segments)[..., None]
    p = np.concatenate([predict(z[i:i + batch_size]).numpy() for i in range(0, len(z), batch_size)])
    total = np.zeros((owner[-1] + 1, 3))
    np.add.at(total, owner, p)
    return total / np.bincount(owner)[:, None]


def load_test_data(name):
    """Kembalikan (ID, sinyal, label) untuk 'ptbxl' (fold 10) atau 'sph'."""
    if name == "ptbxl":
        rows, x = load_ptbxl()
        index = split_indices(rows, "internal_test")
        return [rows[i]["ecg_id"] for i in index], [x[i] for i in index], np.array([rows[i]["label_index"] for i in index])
    rows, x = load_sph()
    return ([r["ecg_id"] for r in rows], [x[r["start"]:r["start"] + r["length"]] for r in rows],
            np.array([r["label_index"] for r in rows]))


def evaluate_run(source, cohort, architecture, seed, name):
    """Probabilitas suatu run pada data uji. Hasil disimpan dan dipakai kembali bila sudah tersedia."""
    from tensorflow import keras

    model_file, info, folder = load_run(source, cohort, architecture, seed)
    output = folder / f"predictions_{name}.npz"
    if not output.exists():
        ids, signals, y = load_test_data(name)
        model = keras.models.load_model(model_file, compile=False)
        np.savez(output, ids=np.array(ids), y=y, p=predict_records(model, signals, info["mean"], info["sd"]))
    with np.load(output) as d:
        return d["y"], d["p"]
