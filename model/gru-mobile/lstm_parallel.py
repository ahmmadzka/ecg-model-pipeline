"""Benchmark and schedule concurrent seeds without editing either frozen campaign."""
from collections import deque
from pathlib import Path
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
which = 'readout'
SOURCE = HERE
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE))
import local_manager as m
from local_paths import ART, DATA, DATASETS, FROZEN, ROOT, PLAN, read as read_atomic, run_dir, save as save_atomic, sha

CONTROL = ROOT / 'parallel'
GPU_LOCK = ART.parent / 'ecg_architecture_local_20261122/local-architecture/gpu.lock'
WORKER = HERE / 'lstm_parallel_worker.py'
BASE_SNAPSHOT = m.snapshot
RESOURCE_KEYS = ('project_RAM_bytes', 'gpu_memory_used_MiB', 'gpu_temp_C')
TELEMETRY = ROOT / 'HOST.json'
PRE_RECOVERY_CODE = {
    'lstm_parallel.py': '6e43d3c9d19b775a4027b68a6dcec7f016ec17545da0888ada4a817ac0b23bbf',
    'lstm_parallel_worker.py': 'a2b2695b6ebe0c34f0c15b17c6853018ec242a37329a568f9956b02fa5a40211',
    'SOURCE_MANIFEST.json': 'a0e3753fa5be9cebe15686fb664166460cf500cbd38748cfac39228ac65bfe73',
}


def read(path, default=None):
    for attempt in range(8):
        try:
            return read_atomic(path, default)
        except (PermissionError, FileNotFoundError):
            if attempt == 7:
                # Missing telemetry makes the normal guard withhold launches.
                if path == TELEMETRY:
                    return default
                raise
            time.sleep(.05)


def save(path, value):
    for attempt in range(8):
        try:
            return save_atomic(path, value)
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.05)


def launch(action, name, seed, group):
    env = {
        'ECG_SESSION': 'local-architecture', 'ECG_DATA_ROOT': m.path_wsl(DATA),
        'ECG_OUTPUT_ROOT': m.path_wsl(ART), 'ECG_FROZEN_DATA': m.path_wsl(FROZEN),
        'ECG_DATASET_PACKAGES': m.path_wsl(DATASETS),
        'CUDA_VISIBLE_DEVICES': '0', 'PYTHONDONTWRITEBYTECODE': '1',
        'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
    }
    argv = ['wsl.exe', '-d', m.DISTRO, '--', 'env', *[f'{k}={v}' for k, v in env.items()],
            'flock', '-s', '-n', '-E', '91', m.path_wsl(GPU_LOCK),
            m.path_wsl(HERE.parent/'code/.venv-training/bin/python'), '-u', m.path_wsl(WORKER),
            m.path_wsl(SOURCE), action, name, str(seed), m.path_wsl(group)]
    with (group / f'{seed}.log').open('a', encoding='utf-8') as out:
        return subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)


def run_group(action, name, seeds, slots, group):
    group.mkdir(parents=True)
    waiting, active, codes, peak = deque(seeds), {}, {}, {}
    start = time.monotonic()
    initial = {}
    try:
        while waiting or active:
            host = read(TELEMETRY, {})
            for key in RESOURCE_KEYS:
                if key in host:
                    peak[key] = max(peak.get(key, 0), host[key])
            if not initial and host.get('gpu_memory_total_MiB'):
                initial = host
            if m.STOP.is_set() or any(codes.values()) or (action == 'probe' and time.monotonic()-start > 360):
                (group / 'ABORT').touch()
                waiting.clear()
            old = dict(active)
            for seed, proc in old.items():
                status = proc.poll()
                if status is not None:
                    codes[seed] = status
                    del active[seed]
            if any(codes.values()):
                (group / 'ABORT').touch()
                waiting.clear()
            while waiting and len(active) < slots and m.host_safe('gpu'):
                seed = waiting.popleft()
                pause = CONTROL / name / str(seed) / 'PAUSE_STATUS.json'
                if action == 'train' and pause.exists():
                    raise RuntimeError(f'Uncleared worker pause for {name} seed {seed}')
                active[seed] = launch(action, name, seed, group)
            if old != active:
                save(CONTROL/'WORKERS.json', dict(action=action, model=name, active={s:p.pid for s,p in active.items()}, time=time.time()))
            if action == 'probe' and not waiting and active and not (group/'ABORT').exists():
                if all((group/str(seed)/'READY').exists() for seed in seeds) and not (group/'GO').exists():
                    (group/'GO').touch()
            if waiting or active:
                time.sleep(.5)
        evidence = dict(codes=codes, peak=peak, total_vram_MiB=initial.get('gpu_memory_total_MiB'), time=time.time())
        save(group/'EXECUTION.json', evidence)
        return evidence
    finally:
        if active:
            (group/'ABORT').touch()
            for proc in active.values():
                proc.wait()
        save(CONTROL/'WORKERS.json', dict(action='IDLE', active={}, time=time.time()))


def benchmark(name, max_slots):
    folder = CONTROL/name
    receipt = folder/'BENCHMARK.json'
    identity = {p.name:sha(p) for p in (Path(__file__), WORKER, SOURCE/'SOURCE_MANIFEST.json')}
    recorded = read(receipt)
    if recorded and recorded['code'] == identity and recorded['max_tested'] >= max_slots:
        return min(recorded['selected_workers'], max_slots)
    if (which=='depth' and name=='lstm_4x64' and max_slots==2 and recorded
            and recorded['code']==PRE_RECOVERY_CODE and identity['SOURCE_MANIFEST.json']==PRE_RECOVERY_CODE['SOURCE_MANIFEST.json']):
        measured = {r['workers']:r for r in recorded['measurements']}
        single, dual = measured[1], measured[2]
        if single['eligible'] and dual['eligible'] and dual['batches_per_second']>=1.10*single['batches_per_second']:
            save(folder/'BENCHMARK_RECOVERY.json', dict(source_sha256=sha(receipt), code=identity,
                 workers=2, reason='Prior two-worker probe accepted; recovery changes file access only', time=time.time()))
            return 2
    measurements = []
    stamp = uuid.uuid4().hex[:8]
    for count in range(1, max_slots+1):
        if not m.wait_resources('gpu'):
            return 1
        save(CONTROL/'STATE.json', dict(status='BENCHMARK', model=name, workers=count, time=time.time()))
        path = folder / f'probe_{stamp}_{count}'
        seeds = PLAN['seeds'][:count]
        measurement = run_group('probe', name, seeds, count, path)
        peak = measurement['peak']
        if peak.get('gpu_temp_C',0) >= 85:
            raise RuntimeError(f'Critical GPU temperature during {name} probe')
        rows = [read(path/str(seed)/'TIMING.json') for seed in seeds]
        eligible = (all(rows) and len(measurement['codes'])==count and not any(measurement['codes'].values())
                    and peak.get('project_RAM_bytes',9e9) < 8.3e9 and peak.get('gpu_temp_C',85) < 78
                    and (measurement['total_vram_MiB'] or 0) - peak.get('gpu_memory_used_MiB',6144) >= 512)
        rate = sum(r['batches'] for r in rows)/(max(r['end'] for r in rows)-min(r['start'] for r in rows)) if all(rows) else None
        measurements.append(dict(workers=count, eligible=bool(eligible), batches_per_second=rate, path=str(path), **measurement))
    baseline = measurements[0]
    choices = [r for r in measurements[1:] if r['eligible'] and baseline['eligible']
               and r['batches_per_second'] >= 1.10*baseline['batches_per_second']]
    fastest = max((r['batches_per_second'] for r in choices), default=0)
    selected = min((r['workers'] for r in choices if r['batches_per_second'] >= .95*fastest), default=1)
    save(receipt, dict(model=name, selected_workers=selected, max_tested=max_slots, measurements=measurements,
                       code=identity, batch_size=32, precision='FP32', time=time.time()))
    return selected


def complete(name, seed):
    path = run_dir(name, seed)
    result = read(path/'RESULT.json')
    if not result:
        return False
    assert result['status']=='COMPLETE' and result['seed']==seed and result['config']['id']==name
    checkpoint = result['checkpoints']['macro_f1']
    assert sha(path/checkpoint['file'])==checkpoint['sha256']
    return True


def parallel_train(name, seeds, slots):
    if not m.wait_resources('gpu'):
        return False
    folder = CONTROL/name/'training'/uuid.uuid4().hex[:8]
    save(CONTROL/'STATE.json', dict(status='PARALLEL_TRAINING', model=name, workers=slots, time=time.time()))
    outcome = run_group('train', name, seeds, slots, folder)
    if m.STOP.is_set():
        return False
    paused = []
    if outcome['peak'].get('gpu_temp_C',0) >= 85:
        raise RuntimeError('Critical GPU temperature during parallel training')
    for seed, rc in outcome['codes'].items():
        if rc==0:
            continue
        path = CONTROL/name/str(seed)/'PAUSE_STATUS.json'
        issue = read(path, {})
        log = (folder/f'{seed}.log').read_text(encoding='utf-8',errors='replace')
        reason = issue.get('reason','')
        if issue.get('checkpoint_error') or '85C' in reason or (
            rc != 75 and not any(s in log for s in ('ResourceExhaustedError','CUDA_ERROR_OUT_OF_MEMORY','OOM when allocating'))
        ):
            raise RuntimeError(f'Parallel training failed for {name} seed {seed}, exit {rc}. See {folder}')
        paused.append(path)
    pending = [seed for seed in seeds if not complete(name,seed)]
    if pending:
        save(CONTROL/'FALLBACK.json', dict(model=name, seeds=pending, outcome=outcome, time=time.time()))
        save(ROOT/'gpu/PAUSE_STATUS.json', dict(status='PAUSED', reason='Parallel resources require serial recovery'))
        for path in paused:
            path.unlink(missing_ok=True)
        return all(m.checked_worker('train',name,seed) for seed in pending)
    return True


def gpu_lane():
    CONTROL.mkdir(exist_ok=True)
    for name in PLAN['models']:
        seeds = [seed for seed in PLAN['seeds'] if not complete(name, seed)]
        if not seeds:
            continue
        m.verify_local_wsl()
        max_workers = 2 if which == 'readout' else 4
        slots = benchmark(name, min(max_workers,len(seeds))) if len(seeds)>1 else 1
        if m.STOP.is_set():
            return
        if slots==1:
            save(CONTROL/'STATE.json', dict(status='SERIAL_TRAINING', model=name, time=time.time()))
            if not all(m.checked_worker('train',name,seed) for seed in seeds):
                return
        elif not parallel_train(name,seeds,slots):
            return
    save(ROOT/'GPU_DONE.json',dict(status='PASS',runs=len(m.JOBS)))
    save(CONTROL/'STATE.json',dict(status='TRAINING_COMPLETE',time=time.time()))


def snapshot():
    status = BASE_SNAPSHOT()
    status['parallel'] = dict(state=read(CONTROL/'STATE.json'), workers=read(CONTROL/'WORKERS.json'),
                              progress=[read(p) for p in sorted(CONTROL.glob('*/*/CURRENT_WORK.json'))])
    return status


if __name__ == '__main__':
    m.read = read
    m.save = save
    if which=='depth':
        from lstm_depth_resume import wait_for_fixture
        m.phone_lane=wait_for_fixture
    m.gpu_lane=gpu_lane
    m.snapshot=snapshot
    m.main()
