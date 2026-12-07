#!/usr/bin/env bash
source "$(dirname "$0")/study-env.sh"
docker ps -a --filter "name=^/${container}$" --format '{{.Names}} {{.Status}}'
if [[ -f "$state/QUEUE.json" && -z "$(docker ps -q --filter "name=^/${container}$")" ]]; then
  echo 'Controller sedang tidak aktif. Periksa status terakhir dan log sebelum resume.'
fi
for file in QUEUE CURRENT_WORK RESOURCE_STATUS PAUSE_STATUS; do
  if [[ -f "$state/$file.json" ]]; then printf '\n%s\n' "$file"; cat "$state/$file.json"; fi
done
printf '\nRun selesai dalam sesi ini: '
if [[ -d "$state/runs" ]]; then find "$state/runs" -name RESULT.json | wc -l; else echo 0; fi
python3 - "$state" <<'PY'
from pathlib import Path
import json,sys,time
root=Path(sys.argv[1])
q=root/'QUEUE.json'
if q.exists():
    job=json.loads(q.read_text())
    if job.get('status')=='TRAINING':
        folder=root/'runs'/f"{job['model']}_s{job['seed']}"
        history=folder/'HISTORY.json'
        if history.exists():
            n=len(json.loads(history.read_text()))
            started=json.loads((folder/'STARTED.json').read_text())['time']
            scale=(time.time()-started)/max(1,n)/60
            print(f"Epoch tersimpan: {n}. Rerata kalender {scale:.1f} menit/epoch termasuk jeda. Estimasi hingga epoch 60: {scale*(60-n):.0f} menit; early stopping dapat lebih awal.")
PY
