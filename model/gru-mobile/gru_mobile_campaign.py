"""Verify Android compatibility, train the five frozen seeds, and compare results."""

import csv
import ctypes
import io
import json
import os
import statistics
import subprocess
import threading
import time
from contextlib import contextmanager

import local_manager as manager
import local_phone as phone
import lstm_parallel as parallel
import lstm_phone_inference as scoring
from local_paths import ART, DATASETS, HERE, PLAN, ROOT, read, run_dir, save, sha
from lstm_classification_report import CLASSES, CONFUSION, DATASETS as TESTS, KEYS, WORKSPACE
from lstm_classification_report import atomic, collect_run, expected_labels


MODEL, = PLAN['models']
NAME = 'GRU 2×208, 8 sampel per langkah'
SEED = PLAN['phone_seed']
PREFIX = 'd23_gru'
ARTIFACTS = ART.parent
REPORT = WORKSPACE / 'output/ecg_gru_mobile_20261125'
BASELINE = WORKSPACE / 'output/lstm_concat_pool_20261124/perbandingan_model_per_seed.csv'
PHONE_BASELINE = WORKSPACE / 'output/ecg_phone_inference_20261124/inferensi_hp_per_sesi.csv'
PHONES = dict(ptbxl=778, sph=200, cpsc2018=200)
PHONE_DATA = ROOT / 'datasets'
FIXTURE_ID = f'{PREFIX}_fixture_{MODEL}'


def phase(name):
    save(ROOT / 'PHASE.json', dict(phase=name, time=time.time()))


@contextmanager
def phone_settings():
    manager.phone.initialize()
    keys = [('system', 'screen_brightness'), ('system', 'screen_brightness_mode'),
            ('system', 'screen_off_timeout'), ('global', 'stay_on_while_plugged_in')]
    before_path, restored = ROOT / 'DEVICE_SETTINGS_BEFORE.json', ROOT / 'DEVICE_SETTINGS_RESTORED.json'
    before = read(before_path) if not restored.exists() else None
    if before is None:
        before = {f'{ns}/{key}': phone.call('shell', 'settings', 'get', ns, key) for ns, key in keys}
    save(before_path, before)
    restored.unlink(missing_ok=True)
    try:
        for (ns, key), value in zip(keys, ('90', '0', '600000', '3')):
            phone.call('shell', 'settings', 'put', ns, key, value)
        phone.call('shell', 'input', 'keyevent', 'KEYCODE_WAKEUP')
        yield
    finally:
        for ns, key in keys:
            value = before[f'{ns}/{key}']
            args = ('delete', ns, key) if value == 'null' else ('put', ns, key, value)
            phone.call('shell', 'settings', *args)
        after = {f'{ns}/{key}': phone.call('shell', 'settings', 'get', ns, key) for ns, key in keys}
        dynamic = {'system/screen_brightness'} if before['system/screen_brightness_mode'] == '1' else set()
        if any(after[key] != value for key, value in before.items() if key not in dynamic):
            raise RuntimeError('Phone settings readback differs from saved settings')
        save(restored, dict(status='PASS', observed=after, time=time.time()))


def phone_task(dataset, fixture=False):
    for attempt in range(3):
        try:
            phone.execute(MODEL, SEED, dataset, manager.STOP, fixture=fixture)
            return
        except (phone.AttemptError, phone.DeviceWait, subprocess.TimeoutExpired) as exc:
            if manager.STOP.is_set() or attempt == 2:
                raise
            save(ROOT / 'PHONE_RETRY.json', dict(dataset=dataset, attempt=attempt + 1, reason=str(exc), time=time.time()))
            manager.STOP.wait(5)


def preflight(manifest):
    receipt = read(ROOT / 'PREFLIGHT.json', {})
    if receipt.get('status') == 'PASS' and receipt.get('manifest') == manifest:
        return True
    if not manager.checked_worker('prepare') or not manager.checked_worker('smoke', MODEL):
        return False
    phase('SYNTHETIC_TFLITE')
    if not manager.checked_worker('fixture', MODEL):
        return False
    phase('ANDROID_PREFLIGHT')
    phone.DATASETS = DATASETS
    with phone_settings():
        phone_task('fixture', fixture=True)
    leaf = ROOT / 'phone' / f'{FIXTURE_ID}_fixture'
    seal = read(leaf / 'COMPLETE.json')
    data = read(leaf / seal['result'])
    samples = data['measurement_details']['invoke_only_ms']
    if not samples:
        raise RuntimeError('Missing synthetic latency sample')
    binding = ROOT / 'smoke' / MODEL
    if sha(leaf / seal['result']) != seal['result_sha256'] or sha(binding / 'model.tflite') != seal['model_sha']:
        raise RuntimeError('Synthetic Android result is not bound to the tested model')
    save(ROOT / 'PREFLIGHT.json', dict(status='PASS', manifest=manifest, parameters=PLAN['models'][MODEL]['parameters'],
         android_records=seal['records'], android_windows=len(samples), threads=4,
         median_invoke_ms=statistics.median(samples), phone_result_sha256=seal['result_sha256'],
         model_sha256=seal['model_sha'], time=time.time()))
    return True


def evaluate():
    for seed in PLAN['seeds']:
        while not manager.STOP.is_set() and not (run_dir(MODEL, seed) / 'RESULT.json').is_file():
            manager.STOP.wait(3)
        if manager.STOP.is_set() or not manager.checked_worker('evaluate', MODEL, seed):
            return
        if seed == SEED:
            if not manager.checked_worker('convert', MODEL, seed):
                return
            if not scoring.converted(MODEL):
                raise RuntimeError('Missing validation parity for the device checkpoint')
            save(ROOT / 'PHONE_READY.json', dict(status='PASS', seed=seed))
    save(ROOT / 'EVALUATION_DONE.json', dict(status='PASS', evaluations=15))


def profile_android():
    while not manager.STOP.is_set() and not (ROOT / 'PHONE_READY.json').is_file():
        manager.STOP.wait(3)
    if manager.STOP.is_set():
        return
    phone.DATASETS = PHONE_DATA
    for dataset in PHONES:
        scoring.prepare_dataset(dataset)
    rows = []
    with phone_settings():
        for dataset in PHONES:
            phone_task(dataset)
            rows.append(scoring.verified_result(MODEL, dataset))
    if not all(row['parity_pass'] for row in rows):
        raise RuntimeError('Physical-device parity failed')
    save(ROOT / 'PHONE_RESULTS.json', rows)


def write_table(path, rows, fields):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, buffer.getvalue())


def publish():
    ledger = [json.loads(line) for line in (ROOT / 'ADMISSION_LEDGER.jsonl').read_text().splitlines()]
    if len(ledger) != 5 or {(entry['config']['id'], entry['seed']) for entry in ledger} != {
        (MODEL, seed) for seed in PLAN['seeds']
    }:
        raise RuntimeError('Admission ledger differs from the frozen five-seed roster')
    labels = {dataset: expected_labels(dataset) for dataset in TESTS}
    rows = []
    for seed in PLAN['seeds']:
        results = collect_run(NAME, MODEL, seed, run_dir(MODEL, seed), labels)
        if len(results) != 4 or not all(row['parameters'] == 398115 for row in results):
            raise RuntimeError(f'Incomplete GRU evaluation or parameter mismatch: {seed}')
        rows.extend(results)
    phones = read(ROOT / 'PHONE_RESULTS.json')
    if len(phones) != 3 or {row['dataset']: row['records'] for row in phones} != PHONES:
        raise RuntimeError('Incomplete physical phone evaluation')
    baseline = scoring.table(BASELINE)
    REPORT.mkdir(parents=True, exist_ok=True)
    cls = REPORT / 'klasifikasi_gru_per_seed.csv'
    device = REPORT / 'inferensi_gru_hp.csv'
    summary = REPORT / 'laporan_gru_mobile.md'
    write_table(cls, rows, ('model', 'model_id', 'seed', 'parameters', 'best_epoch', 'split', 'dataset', *KEYS, *CONFUSION))
    write_table(device, phones, tuple(phones[0]))
    def pair(arm, dataset):
        group = {int(row['seed']): float(row['macro_f1']) for row in (rows if arm == MODEL else baseline)
                 if row['dataset'] == dataset and (arm == MODEL or row['model_id'] == arm)}
        return [group[s] for s in PLAN['seeds']]
    def score(values):
        return f'{100 * statistics.mean(values):.2f} ± {100 * statistics.stdev(values):.2f}'.replace('.', ',')
    historical_arms = ('resnet18', 'mobilenet_width035', 'lstm_2x256_concat_pool')
    arms_found = {row['model_id'] for row in baseline}
    if historical_arms[0] not in arms_found:
        resnet, = [row['model_id'] for row in baseline[:1] if row['model'].startswith('ResNet')] or list({
            row['model_id'] for row in baseline if row['model'].startswith('ResNet')})
        historical_arms = (resnet, *historical_arms[1:])
    lines = ['# Perbandingan GRU dengan MobileNet, ResNet, dan LSTM', '',
             'GRU searah dua lapis, masing-masing 208 unit. Reshape membentuk 125 langkah dari 1.000 sampel. '
             'Klasifikasi memakai lima seed berpasangan dan checkpoint terbaik pada validasi PTB-XL. '
             'SPH dan CPSC2018 telah dipakai secara adaptif.', '',
             '| Dataset | ResNet macro-F1 (%) | LSTM macro-F1 (%) | MobileNet macro-F1 (%) | GRU macro-F1 (%) | Delta GRU−MobileNet (pp) | Seed GRU unggul |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for ds, (label, _) in TESTS.items():
        resnet, mobile, lstm = (pair(arm, ds) for arm in historical_arms)
        gru = pair(MODEL, ds)
        delta = [a - b for a, b in zip(gru, mobile)]
        lines.append(f'| {label} | {score(resnet)} | {score(lstm)} | {score(mobile)} | {score(gru)} '
                     f'| {100 * statistics.mean(delta):+.2f} | {sum(x > 0 for x in delta)}/5 |')
    lines += ['', '## Inferensi fisik pada Galaxy A24', '',
              'Seed 20261211, TFLite FP32, CPU empat thread, 50 warmup. Dataset HP memakai PTB-XL internal penuh '
              'serta subset tetap 200 record untuk masing-masing SPH dan CPSC2018.', '',
              '| Dataset | Record | MobileNet median / p95 (ms/window) | GRU median / p95 (ms/window) | LSTM median / p95 (ms/window) |',
              '|---|---:|---:|---:|---:|']
    old_phone = scoring.table(PHONE_BASELINE)
    def latency(row):
        return f"{float(row['invoke_median_ms']):.2f} / {float(row['invoke_p95_ms']):.2f}"
    for row in phones:
        ds = row['dataset']
        mobile, lstm = (next(old for old in old_phone if old['dataset'] == ds and old['model_id'] == arm)
                        for arm in ('mobile', 'lstm_concat'))
        lines.append(f"| {TESTS[ds][0]} | {row['records']} | {latency(mobile)} | {latency(row)} | {latency(lstm)} |")
    lines += ['', 'Parameter GRU 398.115 dan MobileNet 398.019. Ketepatan klasifikasi, ukuran berkas, '
              'latensi, dan PSS RAM berasal dari pengukuran masing-masing. Latensi dicatat per pemanggilan interpreter.', '']
    atomic(summary, '\n'.join(lines))
    save(ROOT / 'FINAL_VERIFICATION.json', dict(status='PASS', runs=5, keras_evaluations=15, phone_sessions=3,
         outputs={str(path): sha(path) for path in (cls, device, summary)}, time=time.time()))


def supervise(preflight_only=False):
    power = ctypes.windll.kernel32.SetThreadExecutionState
    power(0x80000001)
    threads = []
    status = 'STOPPED'
    try:
        if read(ROOT / 'FINAL_VERIFICATION.json', {}).get('status') == 'PASS':
            status = 'COMPLETE'
            return
        phase('PREFLIGHT')
        save(ROOT / 'MANAGER.json', dict(status='PREPARING', pid=os.getpid(), time=time.time()))
        manager.profile_for_pipeline()
        manager.verify_local_wsl()
        threading.Thread(target=manager.telemetry, daemon=True).start()
        manifest = sha(HERE / 'SOURCE_MANIFEST.json')
        if not preflight(manifest) or preflight_only:
            return
        save(ROOT / 'PRELAUNCH.json', dict(status='READY', manifest=manifest, maximum=5))
        save(ROOT / 'MANAGER.json', dict(status='RUNNING', pid=os.getpid(), time=time.time()))
        phase('TRAINING_AND_EVALUATION')
        threads = [threading.Thread(target=manager.lane_target, args=(lane, job))
                   for lane, job in (('CPU', evaluate), ('PHONE', profile_android))]
        for thread in threads:
            thread.start()
        parallel.gpu_lane()
        if not (ROOT / 'GPU_DONE.json').is_file():
            return
        phase('EVALUATION')
        for thread in threads:
            thread.join()
        for lane in ('CPU', 'PHONE'):
            failure = read(ROOT / f'{lane}_ERROR.json')
            if failure:
                raise RuntimeError(failure['error'])
        if manager.STOP.is_set():
            return
        phase('FINAL_AUDIT')
        publish()
        phase('REVIEW_READY')
        status = 'COMPLETE'
    finally:
        manager.STOP.set()
        for lane in ('gpu', 'cpu'):
            path = ROOT / lane / 'PAUSE_REQUEST'
            path.parent.mkdir(exist_ok=True)
            path.touch()
        for thread in threads:
            thread.join()
        for lane in ('gpu', 'cpu'):
            (ROOT / lane / 'PAUSE_REQUEST').unlink(missing_ok=True)
        if (ROOT / 'WSL_PROFILE_OWNER.json').is_file():
            manager.profile_for_pipeline(restore=True)
        power(0x80000000)
        save(ROOT / 'MANAGER.json', dict(status=status, pid=os.getpid(), time=time.time()))
        save(ROOT / 'PROGRESS.json', snapshot())


def snapshot():
    return dict(parallel.snapshot(), phase=read(ROOT / 'PHASE.json'), preflight=read(ROOT / 'PREFLIGHT.json'))


if __name__ == '__main__':
    scoring.PREFIX, scoring.ROOT = PREFIX, ROOT
    scoring.MODELS = {MODEL: (NAME, 'ecg_gru_mobile_local_20261125/local-architecture/runs', MODEL)}
    manager.supervise, manager.snapshot = supervise, snapshot
    manager.read, manager.save = parallel.read, save
    manager.main()
