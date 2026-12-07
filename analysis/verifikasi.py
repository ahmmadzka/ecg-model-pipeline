"""Pemeriksaan reproduksi analisis untuk KN-08.

1. Sidik SHA-256 empat berkas model = Tabel 5.7.
2. Rerata ± SB macro-F1 lima seed = Tabel 6.7.
3. Uji berpasangan = referensi (Tabel 6.19, Lampiran E).
Keluar dengan kode 0 bila semua cocok.
"""
import hashlib, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from uji_berpasangan import ROOT, load, paired

ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("COCOK " if cond else "BEDA  ") + name + (f"  {detail}" if detail else ""))

# 1. Tabel 5.7
T57 = {"resnet18_1d": "aa97f25fb164", "mobilenetv2_1d_a035": "55694f6d56be",
       "lstm_2x256": "2b1ce63e90ac", "gru_2x208": "3040296bfe54"}
for name, prefix in T57.items():
    h = hashlib.sha256((ROOT / "models" / name / "model.tflite").read_bytes()).hexdigest()
    check(f"SHA-256 {name}", h.startswith(prefix), h[:12])

# 2. Tabel 6.7 (rerata ± SB, %)
T67 = {("ResNet18-1D", "ptbxl"): (96.33, 1.16), ("ResNet18-1D", "sph"): (95.21, 1.45), ("ResNet18-1D", "cpsc2018"): (83.97, 1.53),
       ("LSTM", "ptbxl"): (94.82, 1.36), ("LSTM", "sph"): (91.83, 2.37), ("LSTM", "cpsc2018"): (83.69, 1.79),
       ("MobileNetV2-1D", "ptbxl"): (96.53, 1.52), ("MobileNetV2-1D", "sph"): (94.27, 2.25), ("MobileNetV2-1D", "cpsc2018"): (83.42, 0.83),
       ("GRU", "ptbxl"): (94.29, 0.77), ("GRU", "sph"): (88.28, 3.64), ("GRU", "cpsc2018"): (84.62, 1.37)}
t = load()
for (m, ds), (mu, sd) in T67.items():
    s = t[(t.model == m) & (t.dataset == ds)].macro_f1 * 100
    got = (round(s.mean(), 2), round(s.std(ddof=1), 2))
    check(f"Tabel 6.7 {m} {ds}", len(s) == 5 and got == (mu, sd), f"{got[0]:.2f} ± {got[1]:.2f}")

# 3. Uji berpasangan
ref = pd.read_csv(ROOT / "analysis" / "referensi_uji_berpasangan.csv")
new = paired(t)
mg = new.merge(ref, on=["dataset", "perbandingan", "metrik"], suffixes=("", "_ref"))
for c in ["delta", "ci_low", "ci_high", "p_t", "p_w"]:
    check(f"Uji berpasangan {c} ({len(mg)} baris)", np.allclose(mg[c], mg[c + "_ref"], atol=1e-9, equal_nan=True))
print("\nHASIL:", "SEMUA COCOK" if ok else "ADA YANG BEDA")
sys.exit(0 if ok else 1)
