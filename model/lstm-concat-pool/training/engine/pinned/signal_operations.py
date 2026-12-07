import numpy as np
from decimal import Decimal
def windows(x):
    x = np.asarray(x)
    if len(x) < 1000:
        return []
    starts = list(range(0, len(x) - 999, 1000))
    if starts[-1] + 1000 < len(x):
        starts.append(len(x) - 1000)
    return [(start, x[start:start + 1000]) for start in starts]

def normalize(x, kind, stats):
    x = np.asarray(x, dtype='float64')
    sd = float(x.std(ddof=0)) if kind == 'per_window_standardization' else stats['population_std_mV']
    mean = float(x.mean()) if kind == 'per_window_standardization' else stats['mean_mV']
    zero = kind == 'per_window_standardization' and sd < 0.0001
    z = np.zeros_like(x) if zero else (x - mean) / sd
    return (z.astype('float32'), zero)

def augment(x, rng):
    x = np.asarray(x, dtype='float64').reshape(-1).copy()
    trace = {}
    if rng.random() < 0.5:
        factor = float(rng.uniform(0.98, 1.02))
        n = max(1, round(len(x) * factor))
        z = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
        x = z[:len(x)] if n >= len(x) else np.pad(z, (0, len(x) - n), mode='constant')
        trace['jitter_factor'] = factor
    if rng.random() < 0.5:
        gain = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        x *= gain
        trace['gain'] = gain
    if rng.random() < 0.5:
        hz = float(rng.uniform(0.1, 0.5))
        phase = float(rng.uniform(0, 2 * np.pi))
        ampSD = float(rng.uniform(0.5, 2))
        sd = float(x.std(ddof=0))
        x += ampSD * sd * np.sin(2 * np.pi * hz * np.arange(len(x)) / 100 + phase)
        trace.update(wander_hz=hz, wander_amplitude_SD=ampSD, phase=phase)
    if rng.random() < 0.5:
        snr = float(rng.uniform(10, 30))
        noise = rng.normal(size=x.shape)
        power = float(np.mean(x * x))
        noise = noise / np.sqrt(np.mean(noise * noise)) * np.sqrt(power / 10 ** (snr / 10))
        trace['SNR_dB'] = snr
        trace['actual_SNR_dB'] = float(10 * np.log10(power / np.mean(noise * noise))) if power else None
        x += noise
    return (x, trace)

class CheckpointRule:

    def __init__(self):
        self.best = None
        self.reference = None
        self.stale = 0
        self.history = []

    def update(self, epoch, auc, loss):
        a = Decimal(str(float(auc)))
        l = float(loss)
        tol = Decimal('0.0001')
        previous = self.best
        self.history.append(dict(epoch=epoch, auc=float(auc), loss=l))
        maximum = max((Decimal(str(r['auc'])) for r in self.history))
        tied = [r for r in self.history if maximum - Decimal(str(r['auc'])) < tol]
        self.best = min(tied, key=lambda r: (r['loss'], r['epoch']))
        chosen = previous is None or self.best['epoch'] != previous['epoch']
        if self.reference is None or a - self.reference > tol:
            self.reference = a
            self.stale = 0
        else:
            self.stale += 1
        return (chosen, self.stale >= 10)
