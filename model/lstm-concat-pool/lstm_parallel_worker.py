"""Run one isolated training worker or a throughput probe on a frozen model."""
import argparse
import fcntl
from pathlib import Path
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('action', choices=('probe', 'train'))
parser.add_argument('name')
parser.add_argument('seed', type=int)
parser.add_argument('group', type=Path)
args = parser.parse_args()
sys.path.insert(0, str(args.source))

from local_backend import LaptopGuard, ROOT, canonical, save, verify
from common import directory
from safety import SafePause
import worker

CONTROL = ROOT / 'parallel'
run = args.group / str(args.seed) if args.action == 'probe' else CONTROL / args.name / str(args.seed)


class ParallelGuard(LaptopGuard):
    def __init__(self):
        super().__init__('gpu')
        self.output_root = run

    def __call__(self, force=False):
        if (args.group / 'ABORT').exists() or (ROOT / 'STOP_REQUEST').exists() or (ROOT / 'gpu/PAUSE_REQUEST').exists():
            self._pause('Controller pause requested')
        return super().__call__(force)

    def _reason(self, sample, preflight=False, resuming=False):
        reason = super()._reason(sample, preflight, resuming)
        if reason:
            return reason
        if sample['gpu_memory_total_MiB'] - sample['gpu_memory_used_MiB'] < 512:
            return 'Global VRAM headroom below 512 MiB'
        return None

    def _sample(self):
        for attempt in range(8):
            try:
                return super()._sample()
            except (PermissionError, FileNotFoundError):
                if attempt == 7:
                    raise
                time.sleep(.05)


def train(guard, model):
    admit, write, event = worker.admit_training, worker.save, worker.event

    def locked_admit(*params, **kw):
        with (CONTROL / 'admission.lock').open('a+b') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            return admit(*params, **kw)

    def scoped_write(path, value):
        if path == ROOT / 'CURRENT_WORK.json':
            path = run / 'CURRENT_WORK.json'
        return write(path, value)

    def locked_event(*params, **kw):
        with (CONTROL / 'event.lock').open('a+b') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            return event(*params, **kw)

    worker.admit_training = locked_admit
    worker.save = scoped_write
    worker.event = locked_event
    with (run / 'worker.lock').open('a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker.train(model, args.seed, guard)
        result = worker.verify_result(directory(model, args.seed))
        save(run / 'DONE.json', dict(status=result['status'], seed=args.seed, time=time.time()))


def probe(guard, config):
    import numpy as np
    from data import train_arrays
    from pipeline import preprocess
    from recipes import recipe
    from sampler import epoch_indices

    worker.event = lambda *a, **kw: None
    tf, keras = worker.gpu()
    model = worker.build(tf, keras, args.seed, config)
    step, _ = worker.functions(tf, keras, model, worker.optimizer(keras, model), recipe(config)['statistics']['class_weights'])
    x, y, _ = train_arrays(config, 'train')
    random = np.random.default_rng(args.seed)
    augment = np.random.default_rng(np.random.SeedSequence([args.seed, 1]))
    order = np.asarray(epoch_indices(config, args.seed, 1), dtype='int64')[random.permutation(6560)]

    def batch(index):
        guard()
        ids = order[32*index:32*(index+1)]
        windows, _ = preprocess(x[ids], config, augment, True)
        if not np.isfinite(float(step(windows, y[ids].astype('int32')))):
            raise RuntimeError('Non-finite probe loss')

    for index in range(8):
        batch(index)
    (run / 'READY').touch()
    until = time.monotonic() + 240
    while not (args.group / 'GO').exists():
        guard()
        if time.monotonic() > until:
            raise RuntimeError('Probe start timed out')
        time.sleep(.1)
    start = time.monotonic()
    for index in range(8, 56):
        batch(index)
    save(run / 'TIMING.json', dict(seed=args.seed, start=start, end=time.monotonic(), batches=48,
                                    allocator_peak_MiB=tf.config.experimental.get_memory_info('GPU:0')['peak']/2**20))


if __name__ == '__main__':
    try:
        verify()
        run.mkdir(parents=True, exist_ok=True)
        config = canonical(args.name)
        guard = ParallelGuard()
        try:
            guard.preflight()
            (probe if args.action == 'probe' else train)(guard, config)
        finally:
            guard.close()
    except SafePause as exc:
        print(exc, file=sys.stderr)
        sys.exit(75)
