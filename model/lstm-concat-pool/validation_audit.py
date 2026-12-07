"""Verify checkpoints and compare only paired PTB-XL validation probabilities."""

from statistics import mean, stdev

import numpy as np

from common import ARCH_STUDY, CACHE, CLASSES, COHORT, MAIN, ROOT, canonical, directory, json_hash, read, save, sha
from metrics import Metric
from worker import verify_result

CONTROL_NAME = 'lstm_2x256'
CONTROL_ROOT = ROOT.parents[1] / 'ecg_architecture_local_20261122/local-architecture/runs'
CONTROL_SOURCE = MAIN.parent / 'ecg-architecture-local'


def control(seed):
    path = CONTROL_ROOT / f'{CONTROL_NAME}_s{seed}'
    result = read(path / 'RESULT.json')
    config = canonical('lstm_2x256_gap')
    config.pop('readout')
    config.pop('input_dropout')
    config['id'] = CONTROL_NAME
    identity = json_hash(dict(campaign='VM_REPRODUCTION_V1', config=config, seed=seed,
                              cohort=sha(COHORT), recipe=sha(CACHE / 'TRAINING_RECIPE.json'),
                              code_manifest=sha(CONTROL_SOURCE / 'SOURCE_MANIFEST.json')))
    if (result['status'] != 'COMPLETE' or result['seed'] != seed or result['config'] != config
            or result['parameter_count'] != 790275 or result['configuration_hash'] != identity
            or read(path / 'STARTED.json')['configuration_hash'] != identity):
        raise RuntimeError(f'Historical control differs for {seed}')
    return path, result


def measure(path, result):
    checkpoint = result['checkpoints']['macro_f1']
    receipt = read(path / checkpoint['validation_pred_receipt_file'])
    prediction = path / checkpoint['validation_pred_file']
    if (checkpoint['sha256'] != sha(path / checkpoint['file'])
            or checkpoint['validation_pred_sha256'] != sha(prediction)
            or receipt['sha256'] != checkpoint['validation_pred_sha256']
            or receipt['cohort_sha256'] != sha(COHORT) or receipt['epoch'] != checkpoint['epoch']
            or receipt['records'] != 773 or result['history_sha256'] != sha(path / 'HISTORY.json')):
        raise RuntimeError(f'Checkpoint or validation seal differs for {path}')
    with np.load(prediction, allow_pickle=False) as archive:
        labels = archive['labels']
        probabilities = archive['probabilities']
        ids = archive['record_ids']
    if len(set(ids)) != 773 or np.bincount(labels, minlength=3).tolist() != [665, 54, 54]:
        raise RuntimeError(f'Validation support differs for {path}')
    predicted = probabilities.argmax(axis=1)
    matrix = np.bincount(3 * labels + predicted, minlength=9).reshape(3, 3)
    metrics = Metric(labels, probabilities).values()
    if abs(metrics['macro_f1'] - checkpoint['validation']['macro_f1']) > 1e-12:
        raise RuntimeError(f'Archived macro-F1 differs for {path}')
    row = dict(model=result['config']['id'], seed=result['seed'], best_epoch=checkpoint['epoch'],
               epochs=result['epochs'], macro_f1=metrics['macro_f1'], accuracy=metrics['accuracy'],
               recalls={label: metrics[f'{label}_recall'] for label in CLASSES},
               rbbb_to_normal=int(matrix[2, 0]), confusion=matrix.tolist(),
               validation_sha256=receipt['sha256'], checkpoint_sha256=checkpoint['sha256'])
    return row, ids, labels


def precheck_control(guard):
    rows = []
    source_manifest = read(CONTROL_SOURCE / 'SOURCE_MANIFEST.json')
    unchanged_execution = ['sampler.py', 'recipes.py', 'pipeline.py', 'pinned/checkpoint_state.py']
    for relative in unchanged_execution:
        key = f'training/engine/{relative}'
        if not sha(MAIN / key) == sha(CONTROL_SOURCE / key) == source_manifest[key]:
            raise RuntimeError(f'Execution parity differs for {key}')
    for seed in ARCH_STUDY['seeds']:
        guard()
        row, _, _ = measure(*control(seed))
        rows.append(row)
    save(ROOT / 'HISTORICAL_CONTROL_AUDIT.json', dict(status='PASS', records=773, rows=rows))


def audit(guard):
    seeds = ARCH_STUDY['seeds']
    rows, results = [], {}
    for seed in seeds:
        control_path, fit = control(seed)
        original, ids, labels = measure(control_path, fit)
        rows.append(original)
        for name in ARCH_STUDY['models']:
            guard()
            path = directory(name, seed)
            fit = verify_result(path)
            if fit['parameter_count'] != 790275 or read(path / 'INITIAL_STATE.json')['pretrained_weights_loaded'] is not False:
                raise RuntimeError(f'Unexpected initialization or parameter count for {path}')
            row, compared_ids, compared_labels = measure(path, fit)
            if not np.array_equal(compared_ids, ids) or not np.array_equal(compared_labels, labels):
                raise RuntimeError(f'Paired validation differs for {path}')
            shared_epochs = min(original['epochs'], fit['epochs'])
            for epoch in range(1, shared_epochs + 1):
                guard()
                replay = f'EXPOSURES/epoch_{epoch:02d}.json'
                if sha(path / replay) != sha(control_path / replay):
                    raise RuntimeError(f'Exposure order or membership differs for {path} epoch {epoch}')
            row['epochs_with_verified_paired_exposure'] = shared_epochs
            row['delta_macro_f1'] = row['macro_f1'] - original['macro_f1']
            row['delta_rbbb_recall'] = row['recalls']['RBBB'] - original['recalls']['RBBB']
            rows.append(row)
            results.setdefault(name, []).append(row)
    summary = {name: dict(macro_f1_mean=mean(r['macro_f1'] for r in group),
                          macro_f1_sd=stdev(r['macro_f1'] for r in group),
                          delta_macro_f1_mean=mean(r['delta_macro_f1'] for r in group),
                          delta_macro_f1_positive_seeds=sum(r['delta_macro_f1'] > 0 for r in group),
                          delta_rbbb_recall_mean=mean(r['delta_rbbb_recall'] for r in group))
               for name, group in results.items()}
    control_mean = mean(row['macro_f1'] for row in rows if row['model'] == CONTROL_NAME)
    ranking = sorted(summary, key=lambda name: (-summary[name]['macro_f1_mean'], name))
    save(ROOT / 'VALIDATION_AUDIT.json', dict(status='PASS', cohort='PTB-XL fold 9', records=773,
                                             seeds=seeds, control_mean=control_mean, rows=rows,
                                             ranking=ranking, summary=summary))
