#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
set -a
source .env
source .env.image.lock
set +a
state="$ECG_OUTPUT_DIR/eksplorasi-arsitektur"
container=ecg-architecture-queue
study() { docker compose run --rm -T --entrypoint python worker -Bu /app/study.py "$@"; }
