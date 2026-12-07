"""Select one readout using fold 9, then complete its paired five-seed report."""

import csv
import ctypes
import hashlib
import io
import json
import os
import statistics
import threading
import time

import numpy as np

import local_manager as manager
import lstm_parallel as parallel
from local_paths import DATA_OWNER, HERE, PARENT, PLAN, ROOT, read, run_dir, sha
from lstm_classification_report import CLASSES, CONFUSION, DATASETS, KEYS, atomic, collect_run, expected_labels


BASELINE, CANDIDATE = PLAN['baseline'], PLAN['candidate']
SCREEN, EXTRA = PLAN['screening'], PLAN['extra']
NAMES = {BASELINE: 'LSTM 2×256 average pooling', CANDIDATE: 'LSTM 2×256 average + max pooling'}
REPORT = HERE.parents[1] / 'output/lstm_concat_pool_20261124'
save = parallel.save


def phase(value):
    save(ROOT / 'PHASE.json', dict(phase=value, time=time.time()))


def historical_dir(seed):
    return PARENT / 'runs' / f'{BASELINE}_s{seed}'


def validation_labels():
    with (DATA_OWNER / 'datasets/validation/labels.csv').open(encoding='utf-8-sig', newline='') as source:
        labels = {row['record_id']: int(row['label_index']) for row in csv.DictReader(source)}
    if len(labels) != 773:
        raise RuntimeError('Unexpected fold-9 coverage')
    return labels


def validation(model, seed, folder, wanted, historical=False):
    result = read(folder / 'RESULT.json')
    checkpoint = result['checkpoints']['macro_f1']
    cfg = result['config']
    expected = PLAN['models'][model]
    manifest = PLAN['source_manifest_sha256'] if historical else sha(HERE / 'SOURCE_MANIFEST.json')
    identity = dict(campaign='VM_REPRODUCTION_V1', config=cfg, seed=seed,
                    cohort=read(ROOT / 'INPUTS.json')['cohort'],
                    recipe=sha(manager.DATA / 'processed/TRAINING_RECIPE.json'), code_manifest=manifest)
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    receipt = read(folder / checkpoint['validation_pred_receipt_file'])
    prediction = folder / checkpoint['validation_pred_file']
    if (result['status'] != 'COMPLETE' or result['seed'] != seed or cfg['id'] != model or
            any(cfg[k] != v for k, v in expected.items() if k != 'family') or
            result['parameter_count'] != expected['parameters'] or result['primary_key'] != 'macro_f1' or
            result['configuration_hash'] != identity_hash or
            read(folder / 'STARTED.json')['configuration_hash'] != identity_hash or
            read(folder / 'INITIAL_STATE.json')['pretrained_weights_loaded'] is not False or
            result['history_sha256'] != sha(folder / 'HISTORY.json') or
            checkpoint['sha256'] != sha(folder / checkpoint['file']) or
            receipt['sha256'] != checkpoint['validation_pred_sha256'] or receipt['sha256'] != sha(prediction) or
            receipt['cohort_sha256'] != identity['cohort'] or receipt['model_hash'] != checkpoint['numeric_state_hash'] or
            receipt['epoch'] != checkpoint['epoch'] or receipt['records'] != 773):
        raise RuntimeError(f'Invalid fold-9 result: {model}, {seed}')
    with np.load(prediction, allow_pickle=False) as dataset:
        ids = dataset['record_ids'].astype(str)
        labels = dataset['labels']
        prob = dataset['probabilities']
    if len(ids) != 773 or dict(zip(ids, labels)) != wanted or prob.shape != (773, 3) or not np.isfinite(prob).all():
        raise RuntimeError(f'Fold-9 cohort differs: {model}, {seed}')
    matrix = np.bincount(3 * labels + prob.argmax(axis=1), minlength=9).reshape(3, 3)
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * np.diag(matrix), denominator, out=np.zeros(3), where=denominator > 0).mean()
    metrics = checkpoint['validation']
    if abs(f1 - metrics['macro_f1']) > 1e-12:
        raise RuntimeError(f'Validation macro-F1 differs: {model}, {seed}')
    return dict(seed=seed, macro_f1=float(f1), rbbb_precision=metrics['RBBB_precision'],
                rbbb_recall=metrics['RBBB_recall'], normal_to_rbbb=int(matrix[0, 2]),
                epoch=checkpoint['epoch'], epochs=result['epochs'], checkpoint_sha256=checkpoint['sha256'],
                validation_sha256=receipt['sha256'])


def decide(baseline, wanted):
    candidate = []
    for seed, original in zip(SCREEN, baseline):
        folder = run_dir(CANDIDATE, seed)
        row = validation(CANDIDATE, seed, folder, wanted)
        for epoch in range(1, min(original['epochs'], row['epochs']) + 1):
            name = f'EXPOSURES/epoch_{epoch:02d}.json'
            if sha(historical_dir(seed) / name) != sha(folder / name):
                raise RuntimeError(f'Paired training inputs differ: {seed}, epoch {epoch}')
        candidate.append(row)
    deltas = [new['macro_f1'] - old['macro_f1'] for old, new in zip(baseline, candidate)]
    n_positive = sum(delta > 0 for delta in deltas)
    average = statistics.mean(deltas)
    return dict(status='LOCKED', winner=CANDIDATE if average > 0 and n_positive >= 2 else BASELINE,
                seeds=SCREEN, baseline=baseline, candidate=candidate, delta_macro_f1=deltas,
                mean_delta_macro_f1=average, positive_seeds=n_positive,
                rule=PLAN['selection'], manifest=sha(HERE / 'SOURCE_MANIFEST.json'))


def train(model, seeds, slots):
    pending = [seed for seed in seeds if not parallel.complete(model, seed)]
    if not pending:
        return True
    if slots > 1 and len(pending) > 1:
        return parallel.parallel_train(model, pending, slots)
    return all(manager.checked_worker('train', model, seed) for seed in pending)


def winner_dir(model, seed):
    return historical_dir(seed) if model == BASELINE and seed in SCREEN else run_dir(model, seed)


def evaluation(model):
    for seed in PLAN['seeds']:
        if manager.STOP.is_set():
            return
        folder = winner_dir(model, seed)
        if folder == historical_dir(seed):
            if not all((folder / f'PRED_macro_f1_{key}_METRICS.json').is_file() for key in DATASETS):
                raise RuntimeError(f'Missing inherited prediction: {seed}')
            continue
        while not manager.STOP.is_set() and not (folder / 'RESULT.json').is_file():
            manager.STOP.wait(3)
        if manager.STOP.is_set() or not manager.checked_worker('evaluate', model, seed):
            return
    save(ROOT / 'EVALUATION_DONE.json', dict(status='PASS', evaluations=15, time=time.time()))


def percent(value):
    return f'{100 * value:.2f}'.replace('.', ',')


def final_report(selection, wanted):
    winner = selection['winner']
    keys = {(CANDIDATE, seed) for seed in SCREEN} | {(winner, seed) for seed in EXTRA}
    ledger = [json.loads(line) for line in (ROOT / 'ADMISSION_LEDGER.jsonl').read_text().splitlines()]
    if len(ledger) != PLAN['maximum_new_runs'] or {(x['config']['id'], x['seed']) for x in ledger} != keys:
        raise RuntimeError('Admission ledger differs from locked five-run roster')
    labels = {dataset: expected_labels(dataset) for dataset in DATASETS}
    rows = []
    for seed in PLAN['seeds']:
        folder = winner_dir(winner, seed)
        validation(winner, seed, folder, wanted, folder == historical_dir(seed))
        metrics = collect_run(NAMES[winner], winner, seed, folder, labels)
        if len(metrics) != 4:
            raise RuntimeError(f'Incomplete evaluation: {seed}')
        subset = 'screening' if seed in SCREEN else 'tambahan'
        rows.extend(dict(row, subset=subset) for row in metrics)
    out = io.StringIO()
    fields = ('model', 'model_id', 'seed', 'subset', 'parameters', 'best_epoch', 'split', 'dataset', *KEYS, *CONFUSION)
    writer = csv.DictWriter(out, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    REPORT.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT / 'metrik_final_per_seed.csv'
    atomic(csv_path, out.getvalue())
    lines = ['# Uji average + max pooling dan hasil LSTM lima seed', '',
             f'Konfigurasi terkunci **{NAMES[winner]}**, dropout input 0.',
             'Pemilihan memakai validasi PTB-XL fold 9, dengan checkpoint macro-F1. '
             'Lima seed mencakup tiga seed penyaringan dan dua seed tambahan. '
             'SPH dan CPSC2018 sudah digunakan secara adaptif. Evaluasi menggunakan Keras FP32 pada CPU.', '',
             '## Pemilihan pada validasi', '',
             '| Seed | Average (%) | Average + max (%) | Delta (pp) | RBBB P/R average (%) | RBBB P/R average + max (%) |',
             '|---|---:|---:|---:|---:|---:|']
    for old, new, delta in zip(selection['baseline'], selection['candidate'], selection['delta_macro_f1']):
        lines.append(f"| {old['seed']} | {percent(old['macro_f1'])} | {percent(new['macro_f1'])} | {percent(delta)} | "
                     f"{percent(old['rbbb_precision'])} / {percent(old['rbbb_recall'])} | "
                     f"{percent(new['rbbb_precision'])} / {percent(new['rbbb_recall'])} |")
    lines += ['', f"Delta rerata {percent(selection['mean_delta_macro_f1'])} poin persentase. "
              f"{selection['positive_seeds']} dari 3 seed membaik.", '',
              '## Hasil evaluasi konfigurasi terkunci', '',
              '| Dataset | Cakupan | Macro-F1 penyaringan (%) | Macro-F1 tambahan (%) | Macro-F1 lima seed (%) | Akurasi lima seed (%) |',
              '|---|---:|---:|---:|---:|---:|']
    for dataset, (name, n) in DATASETS.items():
        group = [r for r in rows if r['dataset'] == dataset]
        f1 = [r['macro_f1'] for r in group]
        acc = [r['accuracy'] for r in group]
        lines.append(f'| {name} | {n} | {percent(statistics.mean(f1[:3]))} | {percent(statistics.mean(f1[3:]))} | '
                     f'{percent(statistics.mean(f1))} ± {percent(statistics.stdev(f1))} | '
                     f'{percent(statistics.mean(acc))} ± {percent(statistics.stdev(acc))} |')
    lines += ['', '## Hasil per kelas pada lima seed', '',
              '| Dataset | Kelas | Precision (%) | Recall (%) | F1 (%) |', '|---|---|---:|---:|---:|']
    for dataset, (name, _) in DATASETS.items():
        group = [r for r in rows if r['dataset'] == dataset]
        for label in CLASSES:
            values = [percent(statistics.mean(r[f'{label}_{metric}'] for r in group))
                      for metric in ('precision', 'recall', 'f1')]
            lines.append(f'| {name} | {label} | ' + ' | '.join(values) + ' |')
    lines += ['', 'Setiap nilai adalah rerata metrik model individual. SD mengukur variasi antarseed. '
              'Hasil dua seed tambahan mengecek konsistensi pelatihan pada evaluator yang sama.', '']
    markdown = REPORT / 'laporan_final_lstm.md'
    atomic(markdown, '\n'.join(lines))
    save(ROOT / 'FINAL_VERIFICATION.json', dict(status='PASS', winner=winner, new_runs=len(ledger),
         evaluators=15, metric_rows=len(rows), outputs={str(p): sha(p) for p in (csv_path, markdown)}, time=time.time()))


def supervise(preflight_only=False):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    status = 'STOPPED'
    thread = None
    try:
        phase('PREFLIGHT')
        save(ROOT / 'MANAGER.json', dict(status='PREPARING', pid=os.getpid(), time=time.time()))
        manager.profile_for_pipeline()
        manager.verify_local_wsl()
        threading.Thread(target=manager.telemetry, daemon=True).start()
        if not manager.checked_worker('prepare'):
            return
        wanted = validation_labels()
        baseline = [validation(BASELINE, s, historical_dir(s), wanted, True) for s in SCREEN]
        manifest = sha(HERE / 'SOURCE_MANIFEST.json')
        if not read(ROOT / 'PREFLIGHT.json', {}).get('manifest') == manifest:
            if not manager.checked_worker('smoke', CANDIDATE):
                return
            save(ROOT / 'PREFLIGHT.json', dict(status='PASS', manifest=manifest, time=time.time()))
        if preflight_only:
            return
        save(ROOT / 'MANAGER.json', dict(status='RUNNING', pid=os.getpid(), time=time.time()))
        phase('SCREENING')
        slots = 1 if all(parallel.complete(CANDIDATE, s) for s in SCREEN) else parallel.benchmark(CANDIDATE, 2)
        if not train(CANDIDATE, SCREEN, slots):
            return
        phase('SELECTING')
        selection = decide(baseline, wanted)
        old = read(ROOT / 'SELECTION.json')
        if old is not None and old != selection:
            raise RuntimeError('Frozen selection changed on resume')
        if old is None:
            save(ROOT / 'SELECTION.json', selection)
        winner = selection['winner']
        phase('FINAL_SEEDS_AND_EVALUATION')
        thread = threading.Thread(target=manager.lane_target, args=('CPU', lambda: evaluation(winner)))
        thread.start()
        if not train(winner, EXTRA, slots):
            return
        save(ROOT / 'GPU_DONE.json', dict(status='PASS', runs=5, winner=winner, time=time.time()))
        phase('EVALUATION')
        thread.join()
        failure = read(ROOT / 'CPU_ERROR.json')
        if failure:
            raise RuntimeError(failure['error'])
        if not read(ROOT / 'EVALUATION_DONE.json', {}).get('status') == 'PASS':
            return
        phase('FINAL_AUDIT')
        final_report(selection, wanted)
        status = 'COMPLETE'
        phase('REVIEW_READY')
    finally:
        manager.STOP.set()
        if thread is not None and thread.is_alive():
            (ROOT / 'cpu').mkdir(exist_ok=True)
            (ROOT / 'cpu/PAUSE_REQUEST').touch()
            thread.join()
        for lane in ('gpu', 'cpu'):
            (ROOT / lane / 'PAUSE_REQUEST').unlink(missing_ok=True)
        if (ROOT / 'WSL_PROFILE_OWNER.json').exists():
            manager.profile_for_pipeline(restore=True)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        save(ROOT / 'MANAGER.json', dict(status=status, pid=os.getpid(), time=time.time()))
        save(ROOT / 'PROGRESS.json', manager.snapshot())


def snapshot():
    return dict(parallel.snapshot(), phase=read(ROOT / 'PHASE.json'), selection=read(ROOT / 'SELECTION.json'))


if __name__ == '__main__':
    manager.read = parallel.read
    manager.save = save
    manager.supervise = supervise
    manager.snapshot = snapshot
    manager.main()
