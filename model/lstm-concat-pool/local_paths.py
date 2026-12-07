"""Shared paths and atomic local status files."""
import hashlib
import json
import os
from pathlib import Path
import threading

HERE=Path(__file__).resolve().parent
ART=Path.home()/'.codex/artifacts/ecg_lstm_concat_pool_20261124'
ROOT=ART/'local-architecture'
PARENT=ART.parent/'ecg_lstm_readout_20261123/local-architecture'
DATA_OWNER=ART.parent/'ecg_architecture_local_20261122/local-architecture'
DATA=DATA_OWNER.parent/'data'
DATASETS=DATA_OWNER/'datasets'
FROZEN=ART.parent/'vm_ecg_20261113/neutral_data'
PLAN=json.loads((HERE/'configs/local_architecture.json').read_text())
JOBS=[(name,seed) for name in PLAN['models'] for seed in PLAN['seeds']]

def run_dir(name, seed):
    return ROOT/'runs'/f'{name}_s{seed}'

def read(path, default=None):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else default

def save(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(f'{path.name}.{os.getpid()}.{threading.get_ident()}.writing')
    with temp.open('w',encoding='utf-8') as f:
        json.dump(payload,f,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp,path)

def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
