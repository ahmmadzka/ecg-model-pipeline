"""Preprocessing sinyal: resampling, windowing, standardization, dan augmentation."""
import numpy as np
from scipy.signal import resample_poly

FS_RAW, FS_MODEL, WINDOW_SIZE = 500, 100, 1000  # Hz, Hz, sampel per window (10 detik)


def resample_to_100hz(x):
    """Resampling 500 Hz ke 100 Hz dengan anti-aliasing filter (Kaiser window, beta 5)."""
    return resample_poly(np.asarray(x, dtype="float64"), 1, FS_RAW // FS_MODEL, window=("kaiser", 5.0),
                         padtype="constant", cval=0.0)


def windows(x):
    """Bagi sinyal menjadi window 1.000 sampel. Window terakhir ditambatkan pada akhir sinyal."""
    x = np.asarray(x)
    if len(x) < WINDOW_SIZE:
        return []
    starts = list(range(0, len(x) - WINDOW_SIZE + 1, WINDOW_SIZE))
    if starts[-1] + WINDOW_SIZE < len(x):
        starts.append(len(x) - WINDOW_SIZE)
    return [x[s:s + WINDOW_SIZE] for s in starts]


def normalize(x, mean, sd):
    """Standardization menggunakan mean dan SD data latih."""
    return ((np.asarray(x, dtype="float64") - mean) / sd).astype("float32")


def augment(x, rng):
    """Empat augmentation acak dengan probabilitas masing-masing 0,5. Hanya untuk data latih."""
    x = np.asarray(x, dtype="float64").reshape(-1).copy()
    if rng.random() < 0.5:  # time scaling 0,98-1,02
        factor = float(rng.uniform(0.98, 1.02))
        n = max(1, round(len(x) * factor))
        z = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
        x = z[:len(x)] if n >= len(x) else np.pad(z, (0, len(x) - n))
    if rng.random() < 0.5:  # amplitude scaling 0,5-2,0 (log-uniform)
        x *= float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    if rng.random() < 0.5:  # baseline wander 0,1-0,5 Hz
        frequency = float(rng.uniform(0.1, 0.5))
        phase = float(rng.uniform(0, 2 * np.pi))
        amplitude = float(rng.uniform(0.5, 2))
        x += amplitude * float(x.std()) * np.sin(2 * np.pi * frequency * np.arange(len(x)) / FS_MODEL + phase)
    if rng.random() < 0.5:  # Gaussian noise, SNR 10-30 dB
        snr = float(rng.uniform(10, 30))
        noise = rng.normal(size=x.shape)
        power = float(np.mean(x * x))
        x += noise / np.sqrt(np.mean(noise * noise)) * np.sqrt(power / 10 ** (snr / 10))
    return x
