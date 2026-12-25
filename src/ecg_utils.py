"""Konfigurasi, input/output file, dan akses ke data serta model hasil training."""
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Normal", "LBBB", "RBBB"]
ARCHITECTURES = ["resnet", "mobilenet", "lstm", "gru"]
SEEDS = [20261211, 20261212, 20261213, 20261214, 20261215]
COHORTS = ("6560", "7459")
FINAL_COHORT = "6560"  # kohort latih pada notebook 01, 03, dan 05

_config_file = Path(os.environ.get("ECG_CONFIG", ROOT / "config.json"))
if not _config_file.exists():
    _config_file = ROOT / "config.example.json"
CONFIG = json.loads(_config_file.read_text(encoding="utf-8"))


def config_path(name):
    """Path dari config. Path relatif dihitung terhadap root repository."""
    path = Path(CONFIG[name])
    return path if path.is_absolute() else (ROOT / path).resolve()


OUTPUT_DIR = Path(os.environ.get("ECG_OUTPUT_DIR", config_path("output_dir")))
RUNS_DIR = config_path("output_dir") / "runs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------- file ----------
def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")


def json_hash(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def show_source(*objects):
    """Tampilkan source code fungsi atau class di dalam notebook."""
    from IPython.display import Markdown

    return Markdown("```python\n" + "\n\n".join(inspect.getsource(o) for o in objects) + "\n```")


# ---------- data hasil notebook 01-03 ----------
def load_ptbxl():
    """Kohort PTB-XL dan sinyal 100 Hz dengan urutan baris yang sama."""
    rows = read_csv(OUTPUT_DIR / "ptbxl_cohort.csv")
    for r in rows:
        r["fold"], r["label_index"], r["is_base"] = int(r["fold"]), int(r["label_index"]), r.get("is_base", "True") == "True"
    return rows, np.load(OUTPUT_DIR / "ptbxl_signals_100hz.npy", mmap_mode="r")


def load_sph():
    """Kohort SPH dan sinyal 100 Hz. Rekaman i berada di signals[start:start + length]."""
    rows = read_csv(OUTPUT_DIR / "sph_cohort.csv")
    for r in rows:
        r["label_index"], r["start"], r["length"] = int(r["label_index"]), int(r["start"]), int(r["length"])
    return rows, np.load(OUTPUT_DIR / "sph_signals_100hz.npy", mmap_mode="r")


def training_indices(rows, cohort):
    """Indeks baris data latih untuk kohort '6560' atau '7459'."""
    if cohort not in COHORTS:
        raise ValueError(f"cohort harus salah satu dari {COHORTS}")
    index = [i for i, r in enumerate(rows) if r["split"] == "train" and (r["is_base"] or cohort == "7459")]
    if cohort == "7459":  # urutan mengikuti sampling recipe: kohort dasar, NORM, IRBBB, ILBBB
        order = {r["ecg_id"]: n for n, r in enumerate(read_csv(ROOT / "reference/sampling_recipe_7459.csv"))}
        index.sort(key=lambda i: order[rows[i]["ecg_id"]])
    return index


def split_indices(rows, split):
    """Indeks 'validation' atau 'internal_test'. Keduanya selalu mengikuti kriteria kohort dasar."""
    return [i for i, r in enumerate(rows) if r["split"] == split and r["is_base"]]


def load_statistics(cohort):
    """Mean, SD, dan class weight yang dihitung dari data latih."""
    return read_json(OUTPUT_DIR / f"training_statistics_{cohort}.json")


# ---------- model hasil training ----------
def research_run_dir(architecture, seed):
    """Folder salah satu dari 20 model penelitian (read-only)."""
    return config_path("research_runs") / CONFIG["research_run_folders"][architecture].format(seed)


def run_dir(cohort, architecture, seed):
    """Folder output training dari repository ini."""
    return RUNS_DIR / f"{cohort}_{architecture}_s{seed}"


def load_run(source, cohort, architecture, seed):
    """Kembalikan (path file .keras, informasi run, folder output).

    source="research": salah satu dari 20 model penelitian (kohort 7.459)
    source="notebook": model yang dilatih melalui repository ini
    """
    if source == "notebook":
        folder = run_dir(cohort, architecture, seed)
        if not (folder / "result.json").exists():
            raise FileNotFoundError(f"Run {folder.name} belum tersedia. Jalankan notebook 05 dengan RUN_TRAINING = True.")
        return folder / "model.keras", read_json(folder / "result.json"), folder
    if source != "research":
        raise ValueError("source harus 'research' atau 'notebook'")
    if cohort not in (None, "7459"):
        raise ValueError("Model penelitian hanya tersedia untuk kohort 7459.")
    origin = research_run_dir(architecture, seed)
    selected = read_json(origin / "RESULT.json")["checkpoints"]["macro_f1"]
    statistics = read_json(ROOT / "reference/training_statistics.json")["7459"]
    folder = RUNS_DIR / f"7459_{architecture}_s{seed}_research"
    folder.mkdir(parents=True, exist_ok=True)
    info = dict(cohort="7459", training_records=7459, architecture=architecture, seed=seed,
                selected_epoch=selected["epoch"], validation_macro_f1=selected["validation"]["macro_f1"],
                mean=statistics["mean"], sd=statistics["sd"])
    return origin / selected["file"], info, folder
