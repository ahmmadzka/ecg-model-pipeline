#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="${ECG_WORKSPACE:-$HOME/skripsi-ecg}"
mkdir -p "$root"/{transfer,data,runs,exports}
if [[ ! -e .env ]]; then
  printf 'ECG_DATA_DIR=%q\nECG_OUTPUT_DIR=%q\nECG_EXPORT_DIR=%q\nECG_UID=%s\nECG_GID=%s\nECG_GPU_DEVICE=0\n' "$root/data" "$root/runs" "$root/exports" "$(id -u)" "$(id -g)" > .env
fi
set -a; source .env; set +a
python3 tools/freeze_source.py --check
if [[ ! -f "$ECG_DATA_DIR/processed/READY.json" ]]; then
  if [[ ! -f "$ECG_DATA_DIR/IMPORT_VERIFIED.json" ]]; then
    checksum_file="$PWD/configs/data.sha256"
    (cd "$root/transfer"; sha256sum -c "$checksum_file")
    python3 tools/import_data.py --archive "$root/transfer/ECG_DATA.tar.gz" --destination "$ECG_DATA_DIR"
  fi
fi
[[ -f .env.image.lock ]] || bash tools/docker-build.sh
source tools/study-env.sh
[[ "$(sha256sum SOURCE_MANIFEST.json | cut -d' ' -f1)" == "$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$ECG_IMAGE")" ]] || { echo 'Image/source mismatch'; exit 2; }
docker compose run --rm -T cpu doctor
if [[ ! -f "$ECG_DATA_DIR/processed/READY.json" ]]; then
  docker compose run --rm -T cpu cohort
  docker compose run --rm -T cpu preprocess --rebuild
fi
docker compose run --rm -T cpu verify --inputs-only
