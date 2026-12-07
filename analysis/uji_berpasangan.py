"""Uji berpasangan antar-seed (Subbab 2.7.3, 3.6.2; Tabel 6.19).

Membaca metrik per seed pada results/klasifikasi dan menulis analysis/uji_berpasangan.csv.
Tidak ada pelatihan ulang.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
K = ROOT / "results" / "klasifikasi"

def load():
    a = pd.read_csv(K / "perbandingan_model_per_seed.csv")
    b = pd.read_csv(K / "klasifikasi_gru_per_seed.csv")
    df = pd.concat([a, b])
    df = df[df.model != "LSTM 2×64 lama"]
    t = df[df.split == "test"].copy()
    t["model"] = t.model.str.split().str[0]
    t["FP_N2R_rate"] = t.Normal_to_RBBB / t.Normal_support * 100
    return t

def paired(t):
    rows = []
    for ds in t.dataset.unique():
        for x, y in [("LSTM", "ResNet18-1D"), ("GRU", "MobileNetV2-1D")]:
            X = t[(t.dataset == ds) & (t.model == x)].set_index("seed")
            Y = t[(t.dataset == ds) & (t.model == y)].set_index("seed").loc[X.index]
            assert len(X) == 5
            for m in ["macro_f1", "RBBB_recall", "FP_N2R_rate", "Normal_to_RBBB"]:
                sc = 1 if m in ("FP_N2R_rate", "Normal_to_RBBB") else 100
                d = (X[m] - Y[m]) * sc
                n = len(d); mean = d.mean(); sd = d.std(ddof=1)
                half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
                tt = stats.ttest_rel(X[m], Y[m])
                w = stats.wilcoxon(d, method="exact") if (d != 0).any() else None
                rows.append(dict(dataset=ds, perbandingan=f"{x}-{y}", metrik=m, n=n,
                                 delta=mean, ci_low=mean - half, ci_high=mean + half,
                                 p_t=tt.pvalue, p_w=w.pvalue if w else np.nan,
                                 pos=int((d > 0).sum()), zero=int((d == 0).sum()), neg=int((d < 0).sum())))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    r = paired(load())
    r.to_csv(ROOT / "analysis" / "uji_berpasangan.csv", index=False)
    print(r.round(3).to_string())
