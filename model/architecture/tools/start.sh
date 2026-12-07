#!/usr/bin/env bash
source "$(dirname "$0")/study-env.sh"
[[ -f "$state/ACCEPTANCE.json" ]] || { echo 'Run preflight.sh first'; exit 2; }
[[ ! -e "$state/PAUSE_REQUEST" ]] || { echo 'Use resume.sh'; exit 2; }
docker compose run --rm -d --name "$container" --entrypoint python worker -Bu /app/study.py queue
echo "Antrean berjalan. Periksa dengan bash tools/status.sh."
