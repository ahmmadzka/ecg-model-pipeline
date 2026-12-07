"""Produce a paired three-seed classification report from sealed Keras results."""

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[2]
OUTPUT = WORKSPACE / 'output/lstm_classification_20261124'
ART = Path.home() / '.codex/artifacts'
ARCH = ART / 'ecg_architecture_local_20261122/local-architecture'
READOUT = ART / 'ecg_lstm_readout_20261123/local-architecture'
SEEDS = tuple(range(20261211, 20261214))
DATASETS = {'ptbxl': ('PTB-XL internal', 778), 'sph': ('SPH', 14575), 'cpsc2018': ('CPSC2018', 2808)}
CLASSES = ('Normal', 'LBBB', 'RBBB')
MODELS = (
    ('LSTM 2×64 historis', ART / 'd23_final_models_20261103/RUNS', 'D23_FINAL_LSTM'),
    ('LSTM 2×32', ART / 'ecg_lstm_width32_20261123/local-architecture/runs', 'lstm_2x32'),
    ('LSTM 4×32', ART / 'ecg_lstm_width32_20261123/local-architecture/runs', 'lstm_4x32'),
    ('LSTM 3×64', ART / 'ecg_lstm_depth_20261123/local-architecture/runs', 'lstm_3x64'),
    ('LSTM 4×64', ART / 'ecg_lstm_depth_20261123/local-architecture/runs', 'lstm_4x64'),
    ('LSTM 2×256 kontrol', ARCH / 'runs', 'lstm_2x256'),
    ('LSTM 2×256 + average pooling', READOUT / 'runs', 'lstm_2x256_gap'),
    ('LSTM 2×256 + pooling + dropout input 0', READOUT / 'runs', 'lstm_2x256_gap_no_input_dropout'),
    ('LSTM 2×256 + dropout input 0', READOUT / 'runs', 'lstm_2x256_no_input_dropout'),
    ('LSTM 2×560', ARCH / 'runs', 'lstm_2x560'),
    ('LSTM 3×432', ARCH / 'runs', 'lstm_3x432'),
    ('LSTM 4×366', ARCH / 'runs', 'lstm_4x366'),
)
MANDATORY = {'lstm_2x256_gap', 'lstm_2x256_gap_no_input_dropout'}
KEYS = ('accuracy', 'balanced_accuracy', 'macro_precision', 'macro_recall', 'macro_f1') + tuple(
    f'{label}_{metric}' for label in CLASSES for metric in ('precision', 'recall', 'f1', 'support'))
CONFUSION = tuple(f'{true}_to_{predicted}' for true in CLASSES for predicted in CLASSES)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def expected_labels(dataset):
    path = ARCH / 'datasets' / dataset / 'labels.csv'
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    wanted = {row['record_id']: int(row['label_index']) for row in rows}
    if len(wanted) != len(rows) or len(wanted) != DATASETS[dataset][1]:
        raise RuntimeError(f'Unexpected frozen evaluator size for {dataset}')
    return wanted


def collect_run(name, key, seed, run, labels_by_dataset):
    result = read(run / 'RESULT.json')
    checkpoint = result['checkpoints']['macro_f1']
    if (result['status'] != 'COMPLETE' or result['seed'] != seed or result['primary_key'] != 'macro_f1'
            or sha(run / checkpoint['file']) != checkpoint['sha256']):
        raise RuntimeError(f'Invalid completed checkpoint for {run}')
    base = dict(model=name, model_id=key, seed=seed, parameters=result['parameter_count'], best_epoch=checkpoint['epoch'])
    validation = checkpoint['validation']
    rows = [dict(base, split='validation', dataset='ptbxl_fold9', **{k: validation[k] for k in KEYS})]
    for dataset, wanted in labels_by_dataset.items():
        stem = run / f'PRED_macro_f1_{dataset}'
        metrics = stem.with_name(stem.name + '_METRICS.json')
        if not metrics.is_file():
            continue
        seal = read(stem.with_suffix('.json'))
        prediction = run / seal['data_file']
        if (seal['status'] != 'SEALED' or seal['sha256'] != sha(prediction)
                or seal['checkpoint_sha256'] != checkpoint['sha256']
                or seal['numeric_state_hash'] != checkpoint['numeric_state_hash']):
            raise RuntimeError(f'Invalid prediction seal for {stem}')
        with np.load(prediction, allow_pickle=False) as data:
            mask = data['primary']
            ids = data['record_ids'][mask].astype(str)
            labels = data['labels'][mask]
            probs = data['probabilities'][mask]
        if len(ids) != len(wanted) or dict(zip(ids, labels)) != wanted or not np.isfinite(probs).all():
            raise RuntimeError(f'Records or labels differ from frozen evaluator for {stem}')
        primary = read(metrics)['primary']
        matrix = np.bincount(3 * labels + probs.argmax(1), minlength=9).reshape(3, 3)
        if not np.array_equal(matrix, primary['confusion_matrix']):
            raise RuntimeError(f'Confusion matrix differs from sealed predictions for {stem}')
        rows.append(dict(base, split='test', dataset=dataset,
                         **{k: primary[k] for k in KEYS}, **dict(zip(CONFUSION, matrix.reshape(-1).tolist()))))
    return rows


def atomic(path, content):
    tmp = path.with_name(f'{path.name}.{os.getpid()}.writing')
    tmp.write_text(content, encoding='utf-8')
    os.replace(tmp, path)


def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    labels_by_dataset = {dataset: expected_labels(dataset) for dataset in DATASETS}
    rows = []
    for model, root, key in MODELS:
        for seed in SEEDS:
            run = root / f'{key}_s{seed}'
            if (run / 'RESULT.json').is_file():
                rows.extend(collect_run(model, key, seed, run, labels_by_dataset))
    test = {(row['model_id'], row['seed'], row['dataset']): row for row in rows if row['split'] == 'test'}
    required = sum((key, seed, dataset) in test for key in MANDATORY for seed in SEEDS for dataset in DATASETS)
    timestamp = datetime.now(timezone(timedelta(hours=7))).strftime('%d-%m-%Y %H.%M WIB')
    lines = ['# Hasil klasifikasi LSTM', '', f'Diperbarui {timestamp}. Evaluasi Keras untuk dua kandidat baru siap {required}/18.', '',
             'Keras FP32 memakai checkpoint terbaik menurut macro-F1 PTB-XL fold 9. Evaluator utama memakai '
             '778 record PTB-XL internal, 14.575 SPH, dan 2.808 CPSC2018. Evaluasi per record memakai rerata '
             'probabilitas antar-window. SPH dan CPSC pernah digunakan dalam eksplorasi sebelumnya, '
             'sehingga hasil transfer ini bersifat eksploratif.', '',
             '## Macro-F1 pada seed berpasangan', '',
             'Semua skor memakai seed 20261211–20261213. Nilai dalam persen adalah rerata ± SD antarmodel. '
             'Kolom dengan prediksi parsial menunjukkan jumlah seed yang tersedia.', '',
             '| Model | Parameter | Validasi PTB-XL | PTB-XL internal | SPH | CPSC2018 |',
             '|---|---:|---:|---:|---:|---:|']
    def summary(values):
        if len(values) != len(SEEDS):
            return f'— ({len(values)}/3)'
        return f'{100*statistics.mean(values):.2f} ± {100*statistics.stdev(values):.2f}'.replace('.', ',')
    for model, _, key in MODELS:
        same_model = [row for row in rows if row['model_id'] == key]
        validation = [row['macro_f1'] for row in same_model if row['split'] == 'validation']
        params = f"{same_model[0]['parameters']:,}".replace(',', '.') if same_model else '—'
        cells = [summary([test[key, seed, dataset]['macro_f1'] for seed in SEEDS if (key, seed, dataset) in test]) for dataset in DATASETS]
        lines.append(f'| {model} | {params} | {summary(validation)} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Perubahan dari kontrol 2×256', '',
              '| Kandidat | Dataset | Selisih macro-F1 (pp) | Seed membaik |', '|---|---|---:|---:|']
    for model, _, key in MODELS:
        if key not in MANDATORY:
            continue
        for dataset, (label, _) in DATASETS.items():
            paired = [test[key, seed, dataset]['macro_f1'] - test['lstm_2x256', seed, dataset]['macro_f1'] for seed in SEEDS
                      if (key, seed, dataset) in test and ('lstm_2x256', seed, dataset) in test]
            delta = f'{100*statistics.mean(paired):+.2f}'.replace('.', ',') if len(paired) == 3 else '—'
            status = f'{sum(x > 0 for x in paired)}/3' if len(paired) == 3 else f'{len(paired)}/3 tersedia'
            lines.append(f'| {model} | {label} | {delta} | {status} |')
    lines += ['', '## Diagnosis RBBB', '',
              '| Model | Dataset | Recall RBBB | Precision RBBB | RBBB→Normal, total 3 seed |',
              '|---|---|---:|---:|---:|']
    selected = MANDATORY | {'lstm_2x256', 'lstm_3x64', 'lstm_4x32'}
    for model, _, key in MODELS:
        if key not in selected:
            continue
        for dataset, (label, _) in DATASETS.items():
            paired = [test[key, seed, dataset] for seed in SEEDS if (key, seed, dataset) in test]
            if len(paired) == len(SEEDS):
                recall = 100 * statistics.mean(row['RBBB_recall'] for row in paired)
                precision = 100 * statistics.mean(row['RBBB_precision'] for row in paired)
                confusion = sum(row['RBBB_to_Normal'] for row in paired)
                lines.append(f'| {model} | {label} | {recall:.2f}% | {precision:.2f}% | {confusion} |'.replace('.', ','))
    lines += ['', 'Detail per seed tersedia di `metrik_per_seed.csv`, termasuk akurasi, balanced accuracy, '
              'macro precision/recall/F1, precision/recall/F1 per kelas, support, dan confusion matrix pada evaluator utama. '
              'Metrik CSV disimpan dalam skala 0–1. Ketiga seed diperlakukan sebagai model individual.']
    csv_path = OUTPUT / 'metrik_per_seed.csv'
    temp = csv_path.with_name(f'{csv_path.name}.{os.getpid()}.writing')
    with temp.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=['model', 'model_id', 'seed', 'parameters', 'best_epoch', 'split', 'dataset', *KEYS, *CONFUSION])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, csv_path)
    atomic(OUTPUT / 'hasil_klasifikasi_lstm.md', '\n'.join(lines) + '\n')
    atomic(READOUT / 'CLASSIFICATION_REPORT_STATUS.json', json.dumps(dict(status='PASS' if required == 18 else 'IN_PROGRESS',
           new_keras_completed=required, new_keras_expected=18, rows=len(rows), updated=timestamp, output=str(OUTPUT)), indent=2))
    return required


if __name__ == '__main__':
    print(f'Keras kandidat baru terverifikasi {build()}/18')
