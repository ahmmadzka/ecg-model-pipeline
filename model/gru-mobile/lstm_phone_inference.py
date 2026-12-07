"""Profile four sealed checkpoints on the physical Android device."""

import argparse
import csv
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np

from lstm_classification_report import atomic, read, WORKSPACE


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'ecg-lstm-concat-pool-local'
ART = Path(os.environ.get('ECG_ARTIFACT_BASE', str(Path.home() / '.codex/artifacts')))
STAGE = ART / 'ecg_phone_inference_20261124'
ROOT = STAGE / 'local-architecture'
PACKAGES = ART / 'ecg_architecture_local_20261122/local-architecture/datasets'
FROZEN_SUBSETS = ART / 'd23_phone_targets_20261105/DATASETS'
OUTPUT = WORKSPACE / 'output/ecg_phone_inference_20261124'
SEED = 20261211
MODELS = {
    'lstm_concat': ('LSTM 2×256 average + max pooling', 'ecg_lstm_concat_pool_20261124/local-architecture/runs', 'lstm_2x256_concat_pool'),
    'lstm_small': ('LSTM 2×64 lama', 'd23_final_models_20261103/RUNS', 'D23_FINAL_LSTM'),
    'resnet': ('ResNet18-1D', 'd23_cycle2_20261102/RUNS', 'D23_C2_E35'),
    'mobile': ('MobileNetV2-1D α 0,35', 'ecg_architecture_local_20261122/local-architecture/runs', 'mobilenet_width035'),
}
DATASETS = {'ptbxl': 778, 'sph': 200, 'cpsc2018': 200}
FILES = ('samples.npy', 'labels.csv', 'records.csv')
PREFIX = 'd23_phone1124'


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def run_dir(model, seed):
    return ROOT / 'runs' / f'{model}_s{seed}'


def source_run(model):
    _, parent, arm = MODELS[model]
    return ART / parent / f'{arm}_s{SEED}'


def verify_checkpoint(model):
    run = source_run(model)
    result = read(run / 'RESULT.json')
    checkpoint = result['checkpoints']['macro_f1']
    cp = run / checkpoint['file']
    prediction = run / checkpoint['validation_pred_file']
    if (result['status'] != 'COMPLETE' or result['seed'] != SEED or result['primary_key'] != 'macro_f1'
            or result['config']['id'] != MODELS[model][2] or
            sha(cp) != checkpoint['sha256'] or sha(prediction) != checkpoint['validation_pred_sha256']):
        raise RuntimeError(f'Invalid sealed checkpoint for {model}')
    return cp, prediction, checkpoint


def prepare_dataset(dataset):
    source = PACKAGES / dataset
    target = ROOT / 'datasets' / dataset
    target.mkdir(parents=True, exist_ok=True)
    source_package = read(source / 'PACKAGE.json')
    if sha(source / 'dataset.zip') != source_package['zip']:
        raise RuntimeError(f'Original dataset checksum differs: {dataset}')
    if dataset == 'ptbxl':
        # Reuse the original package without changing the evaluator.
        import shutil
        for filename in ('dataset.zip', 'dataset_metadata.json', *FILES[1:]):
            shutil.copyfile(source / filename, target / filename)
        return
    legacy = FROZEN_SUBSETS / f'{dataset}_profile200' / 'membership.json'
    membership = read(legacy)
    chosen = {row['record_id']: row for row in membership}
    if len(chosen) != DATASETS[dataset]:
        raise RuntimeError(f'Frozen profile count differs: {dataset}')
    target_zip = target / 'dataset.zip'
    if (target / 'PACKAGE.json').is_file():
        receipt = read(target / 'PACKAGE.json')
        if receipt != dict(zip=sha(target_zip), source=source_package['zip'], membership=sha(legacy)):
            raise RuntimeError(f'Existing profile package checksum differs: {dataset}')
        if read(target / 'dataset_metadata.json')['dataset_id'] == f'{PREFIX}_{dataset}_profile200':
            return
    labels = {row['record_id']: row for row in table(source / 'labels.csv')}
    records = [row for row in table(source / 'records.csv') if row['record_id'] in chosen]
    if {row['record_id'] for row in records} != set(chosen):
        raise RuntimeError(f'Unmatched profile membership: {dataset}')
    inputs = np.load(source / 'samples.npy', mmap_mode='r')
    signal = []
    cursor = 0
    with (target / 'records.csv').open('w', encoding='utf-8', newline='') as rf, (
            target / 'labels.csv').open('w', encoding='utf-8', newline='') as lf:
        rw, lw = csv.writer(rf), csv.writer(lf)
        rw.writerow(('record_id', 'offset', 'length'))
        lw.writerow(('record_id', 'label_index', 'label_name'))
        for row in records:
            rid = row['record_id']
            location, length = int(row['offset']), int(row['length'])
            label = labels[rid]
            if int(label['label_index']) != chosen[rid]['class_index'] or length != chosen[rid]['length']:
                raise RuntimeError(f'Profile label or duration differs: {rid}')
            signal.append(inputs[location:location + length])
            rw.writerow((rid, cursor, length))
            lw.writerow((rid, label['label_index'], label['label_name']))
            cursor += length
    np.save(target / 'samples.npy', np.concatenate(signal))
    digest = hashlib.sha256()
    for filename in FILES:
        content = (target / filename).read_bytes()
        digest.update(len(content).to_bytes(8, 'big'))
        digest.update(content)
    metadata = read(source / 'dataset_metadata.json')
    metadata.update(dataset_id=f'{PREFIX}_{dataset}_profile200', n_samples=len(records),
                    total_points=cursor, sha256=digest.hexdigest(), primary=False)
    save(target / 'dataset_metadata.json', metadata)
    temp = target_zip.with_suffix('.writing')
    with zipfile.ZipFile(temp, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in (*FILES, 'dataset_metadata.json'):
            archive.write(target / filename, filename)
    temp.replace(target_zip)
    save(target / 'PACKAGE.json', dict(zip=sha(target_zip), source=source_package['zip'], membership=sha(legacy)))


def convert(model):
    sys.path.insert(0, str(SOURCE))
    import local_backend as backend

    guard = backend.LaptopGuard('cpu')
    try:
        guard.preflight()
        backend.verify()
        cp, validation, _ = verify_checkpoint(model)
        backend.convert(guard, cp, run_dir(model, SEED) / 'tflite',
                        f'{PREFIX}_{model}_s{SEED}', model, SEED, validation)
    finally:
        guard.close()


def converted(model):
    folder = run_dir(model, SEED) / 'tflite'
    receipt_file = folder / 'ACCEPTED.json'
    if not receipt_file.is_file():
        return False
    receipt = read(receipt_file)
    meta = read(folder / 'model_metadata.json')
    if (receipt['status'] != 'PASS' or receipt['agreement'] < .995 or receipt['maxabs'] > .005
            or receipt['validation_records'] != 773 or sha(folder / 'model.zip') != receipt['zip']
            or sha(folder / 'model.tflite') != receipt['sha256'] or meta['sha256'] != receipt['sha256']
            or meta['model_id'] != f'{PREFIX}_{model}_s{SEED}'
            or receipt['checkpoint_sha256'] != verify_checkpoint(model)[2]['sha256']):
        raise RuntimeError(f'Existing TFLite conversion failed integrity checks: {model}')
    return True


def verified_result(model, dataset):
    folder = ROOT / 'phone' / f'{PREFIX}_{model}_s{SEED}_{dataset}'
    receipt = read(folder / 'COMPLETE.json')
    raw = folder / receipt['result']
    if sha(raw) != receipt['result_sha256']:
        raise RuntimeError(f'Phone result checksum differs: {model}, {dataset}')
    paths = ROOT / 'datasets' / dataset
    records = {r['record_id']: int(r['label_index']) for r in table(paths / 'labels.csv')}
    result = read(raw)
    rows = {r['record_id']: r for r in result['classification']['predictions']}
    if set(rows) != set(records) or len(rows) != DATASETS[dataset]:
        raise RuntimeError('Phone record coverage differs from the frozen profile')
    classes = ('Normal', 'LBBB', 'RBBB')
    if any(rows[key]['true_label'] != classes[label] for key, label in records.items()):
        raise RuntimeError('Phone labels differ from the frozen profile')
    run = source_run(model)
    pred = run / f'PRED_macro_f1_{dataset}.npz'
    seal = read(pred.with_suffix('.json'))
    historical = {'lstm_small': 'd2_3_final_models_20261103', 'resnet': 'd2_3_cycle2_20261102'}
    expected_cohort = (sha(WORKSPACE / 'Model/experiments' / historical[model] / 'COHORT.json')
                        if model in historical else read(PACKAGES / dataset / 'PACKAGE.json')['cohort'])
    if (sha(pred) != seal['sha256'] or seal['checkpoint_sha256'] != verify_checkpoint(model)[2]['sha256']
            or seal['cohort_sha256'] != expected_cohort):
        raise RuntimeError('Laptop prediction seal differs')
    with np.load(pred, allow_pickle=False) as matrix:
        ids = matrix['record_ids'][matrix['primary']].astype(str)
        probabilities = matrix['probabilities'][matrix['primary']]
        labels = matrix['labels'][matrix['primary']]
    wanted = {key: (value, label) for key, value, label in zip(ids, probabilities, labels) if key in records}
    if set(wanted) != set(records) or any(wanted[k][1] != y for k, y in records.items()):
        raise RuntimeError('Laptop and phone evaluator masks differ')
    laptop = np.asarray([wanted[k][0] for k in records])
    phone = np.asarray([rows[k]['probabilities'] for k in records])
    if phone.shape != laptop.shape or not np.isfinite(phone).all():
        raise RuntimeError('Phone probabilities are invalid')
    delta = float(np.max(np.abs(phone - laptop)))
    agreement = float(np.mean(phone.argmax(axis=1) == laptop.argmax(axis=1)))
    detail = result['measurement_details']
    invoke, record = detail['invoke_only_ms'], detail['record_processing_ms']
    if not invoke or len(record) != len(rows):
        raise RuntimeError('Incomplete Android latency measurements')
    ram = [r.get('pss_mib', r.get('pssMiB')) for r in detail['resource_samples']]
    size = (run_dir(model, SEED) / 'tflite/model.tflite').stat().st_size
    return dict(model=MODELS[model][0], model_id=model, seed=SEED, dataset=dataset, records=len(rows),
                windows=len(invoke), invoke_median_ms=statistics.median(invoke),
                invoke_p95_ms=float(np.percentile(invoke, 95)), record_median_ms=statistics.median(record),
                record_p95_ms=float(np.percentile(record, 95)), pss_peak_mib=max(
                    (r for r in ram if isinstance(r, (int, float))), default=None), tflite_bytes=size,
                argmax_agreement=agreement, max_abs_probability_delta=delta,
                parity_pass=agreement >= .995 and delta <= .005, result_sha256=receipt['result_sha256'])


def publish(rows, device):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    csv_path = OUTPUT / 'inferensi_hp_per_sesi.csv'
    atomic(csv_path, data.getvalue())
    lines = ['# Uji inferensi TFLite pada HP fisik', '',
             f"Perangkat {device['model']}. Seed {SEED} untuk keempat model. FP32, 4 thread CPU, 50 warm-up per sesi.",
             'PTB-XL memakai 778 record internal. SPH dan CPSC2018 memakai subset tetap 200 record masing-masing.', '',
             '| Model | Dataset | Record | Window | Invoke median / p95 (ms) | Proses record median / p95 (ms) | PSS puncak (MiB) | Argmax sama |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        pss = f"{row['pss_peak_mib']:.1f}" if row['pss_peak_mib'] is not None else '—'
        lines.append(f"| {row['model']} | {row['dataset']} | {row['records']} | {row['windows']} | "
                     f"{row['invoke_median_ms']:.2f} / {row['invoke_p95_ms']:.2f} | "
                     f"{row['record_median_ms']:.2f} / {row['record_p95_ms']:.2f} | {pss} | "
                     f"{100 * row['argmax_agreement']:.2f}% |")
    lines += ['', 'Waktu invoke mengukur panggilan interpreter per window. Waktu proses record mencakup '
              'pekerjaan yang diukur harness, termasuk pembentukan window dan agregasi. Resampling dan '
              'normalisasi dilakukan sebelumnya. Statistik latensi bersifat deskriptif untuk satu sesi per pasangan '
              'model–dataset pada perangkat ini. PSS merupakan puncak dari sampel proses yang teramati.', '',
              '## Ukuran model dan paritas konversi', '',
              '| Model | TFLite (MiB) | Validasi Keras vs TFLite, maxabs | Argmax sama |',
              '|---|---:|---:|---:|']
    for model, (name, _, _) in MODELS.items():
        folder = run_dir(model, SEED) / 'tflite'
        accepted = read(folder / 'ACCEPTED.json')
        lines.append(f"| {name} | {(folder/'model.tflite').stat().st_size/2**20:.2f} | "
                     f"{accepted['maxabs']:.6f} | {100*accepted['agreement']:.2f}% |")
    misses = [r for r in rows if not r['parity_pass']]
    if misses:
        lines += ['', 'Sesi yang melampaui batas selisih probabilitas 0,005 atau kesepakatan 99,5%:']
        lines += [f"- {r['model']} / {r['dataset']}: maxabs {r['max_abs_probability_delta']:.6f}, "
                  f"argmax sama {100*r['argmax_agreement']:.2f}%." for r in misses]
    lines += ['', 'Uji ini memakai rekaman dataset dan mengukur inferensi Android. Evaluasi klasifikasi utama tetap memakai laporan lima seed.', '']
    report = OUTPUT / 'laporan_inferensi_hp.md'
    atomic(report, '\n'.join(lines))
    save(ROOT / 'FINAL_VERIFICATION.json', dict(status='PASS' if not misses else 'PARITY_REVIEW',
         sessions=len(rows), parity_pass_sessions=len(rows) - len(misses),
         files={str(p): sha(p) for p in (report, csv_path)}, time=time.time()))


def supervise():
    import msvcrt
    sys.path.insert(0, str(SOURCE))
    import local_manager as manager
    import local_phone as phone

    STOP = manager.STOP
    manager.ROOT = ROOT
    manager.ART = STAGE
    manager.PARENT = ART / 'ecg_lstm_concat_pool_20261124/local-architecture'
    phone.DATASETS = ROOT / 'datasets'
    phone.ROOT = ROOT
    phone.run_dir = run_dir
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'manager.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        power = ctypes.windll.kernel32.SetThreadExecutionState
        power(0x80000001)
        wsl_owned = False
        try:
            save(ROOT / 'MANAGER.json', dict(stage='PREPARING', pid=os.getpid(), time=time.time()))
            for dataset in DATASETS:
                prepare_dataset(dataset)
            pending = [model for model in MODELS if not converted(model)]
            if pending:
                manager.profile_for_pipeline()
                wsl_owned = True
                manager.verify_local_wsl()
                threading.Thread(target=manager.telemetry, daemon=True).start()
            for model in pending:
                if not manager.wait_resources('cpu'):
                    return
                save(ROOT / 'MANAGER.json', dict(stage='CONVERTING', model=model, pid=os.getpid(), time=time.time()))
                paths = {'ECG_ARTIFACT_BASE': ART, 'ECG_DATA_ROOT': manager.DATA,
                         'ECG_OUTPUT_ROOT': STAGE, 'ECG_FROZEN_DATA': manager.FROZEN,
                         'ECG_DATASET_PACKAGES': PACKAGES}
                env = [f'{name}={manager.path_wsl(path)}' for name, path in paths.items()]
                argv = ['wsl.exe', '-d', manager.DISTRO, '--', 'env', *env, 'ECG_SESSION=local-architecture',
                        'CUDA_VISIBLE_DEVICES=-1', manager.path_wsl(SOURCE.parent / 'code/.venv-training/bin/python'),
                        '-B', '-u', manager.path_wsl(Path(__file__)), 'convert', model]
                with (ROOT / f'convert_{model}.log').open('ab') as out:
                    subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, check=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                if not converted(model):
                    raise RuntimeError(f'Missing TFLite conversion acceptance: {model}')
            phone.initialize()
            settings = [('system', 'screen_brightness'), ('system', 'screen_brightness_mode'),
                        ('system', 'screen_off_timeout'), ('global', 'stay_on_while_plugged_in')]
            original = ROOT / 'DEVICE_SETTINGS_BEFORE.json'
            restored = ROOT / 'DEVICE_SETTINGS_RESTORED.json'
            before = read(original) if original.exists() and not restored.exists() else {
                f'{ns}/{key}': phone.call('shell', 'settings', 'get', ns, key) for ns, key in settings}
            save(original, before)
            restored.unlink(missing_ok=True)
            try:
                for (ns, key), value in zip(settings, ('90', '0', '600000', '3')):
                    phone.call('shell', 'settings', 'put', ns, key, value)
                phone.call('shell', 'input', 'keyevent', 'KEYCODE_WAKEUP')
                results = []
                for dataset in DATASETS:
                    for model in MODELS:
                        save(ROOT / 'MANAGER.json', dict(stage='PHONE', model=model, dataset=dataset,
                             complete=len(results), pid=os.getpid(), time=time.time()))
                        for attempt in range(3):
                            try:
                                phone.execute(model, SEED, dataset, STOP)
                                break
                            except (phone.AttemptError, phone.DeviceWait, subprocess.TimeoutExpired) as exc:
                                if STOP.is_set() or attempt == 2:
                                    raise
                                save(ROOT / 'PHONE_RETRY.json', dict(model=model, dataset=dataset,
                                     attempt=attempt + 1, reason=str(exc), time=time.time()))
                                STOP.wait(5)
                        results.append(verified_result(model, dataset))
                publish(results, read(ROOT / 'PHONE_PREFLIGHT.json'))
            finally:
                for ns, key in settings:
                    value = before[f'{ns}/{key}']
                    if value == 'null':
                        phone.call('shell', 'settings', 'delete', ns, key)
                    else:
                        phone.call('shell', 'settings', 'put', ns, key, value)
                after = {f'{ns}/{key}': phone.call('shell', 'settings', 'get', ns, key) for ns, key in settings}
                dynamic = {'system/screen_brightness'} if before['system/screen_brightness_mode'] == '1' else set()
                if any(after[key] != value for key, value in before.items() if key not in dynamic):
                    raise RuntimeError('Phone settings readback differs from their saved values')
                save(restored, dict(status='PASS', adaptive_brightness=bool(dynamic), observed=after, time=time.time()))
            save(ROOT / 'MANAGER.json', dict(stage='COMPLETE', pid=os.getpid(), time=time.time()))
        except Exception as exc:
            save(ROOT / 'MANAGER_ERROR.json', dict(error=str(exc), time=time.time()))
            raise
        finally:
            STOP.set()
            if wsl_owned:
                manager.profile_for_pipeline(restore=True)
            power(0x80000000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('run', 'convert'))
    parser.add_argument('model', nargs='?', choices=tuple(MODELS))
    args = parser.parse_args()
    supervise() if args.action == 'run' else convert(args.model)
