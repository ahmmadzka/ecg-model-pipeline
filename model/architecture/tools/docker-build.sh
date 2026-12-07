#!/usr/bin/env bash
# Manual bounded build. Does not train or start a following stage.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .env ]]; then set -a; . ./.env; set +a; fi
: "${ECG_OUTPUT_DIR:?Set ECG_OUTPUT_DIR in .env before building}"
mkdir -p "$ECG_OUTPUT_DIR"
exec 9>"$ECG_OUTPUT_DIR/.heavy-stage.lock"
flock -n 9 || { echo 'STOP: another project stage owns the shared lock' >&2; exit 75; }
if [[ -e .env.image.lock ]]; then
  echo 'STOP: immutable image lock already exists. Use that image, or archive the release before building a new version.' >&2
  exit 2
fi
# Admission check is host-wide; builder's own hard limits are verified below.
python3 - "$ECG_OUTPUT_DIR" <<'PY'
import os,sys
v={}
for line in open('/proc/meminfo'):
 k,x=line.split(':',1);v[k]=int(x.split()[0])*1024
if v['MemAvailable']<.2*v['MemTotal']+8*1024**3:
 raise SystemExit('STOP: insufficient host RAM for 8GiB builder plus 20% reserve')
s=os.statvfs(sys.argv[1]);total=s.f_blocks*s.f_frsize;free=s.f_bavail*s.f_frsize
if free<max(.2*total,20*1024**3):raise SystemExit('STOP: disk reserve below20% or20GiB')
PY
command -v docker >/dev/null
docker buildx version
python_base=python:3.10.12-slim-bookworm
builder=ecg-classification-builder
image=ecg-architecture:vm-v1
if ! docker buildx inspect "$builder" >/dev/null 2>&1; then
  docker buildx create --name "$builder" --driver docker-container \
    --driver-opt memory=8g --driver-opt memory-swap=8g \
    --driver-opt cpu-quota=400000 --driver-opt cpu-period=100000 \
    --driver-opt restart-policy=no
fi
# Inspect the selected builder before spending resources; do not delete other builders.
docker buildx inspect --bootstrap "$builder"
builder_container="buildx_buildkit_${builder}0"
limits=$(docker inspect --format '{{.HostConfig.Memory}} {{.HostConfig.MemorySwap}} {{.HostConfig.CpuQuota}} {{.HostConfig.CpuPeriod}}' "$builder_container")
if [[ "$limits" != "8589934592 8589934592 400000 100000" ]]; then
  echo "STOP: builder has unexpected limits: $limits" >&2; exit 2
fi
docker pull "$python_base"
base_digest=$(docker image inspect --format '{{index .RepoDigests 0}}' "$python_base")
[[ "$base_digest" == *@sha256:* ]] || { echo 'STOP: base image digest unavailable' >&2; exit 2; }
source_sha=$(sha256sum SOURCE_MANIFEST.json | cut -d ' ' -f 1)
docker buildx build --builder "$builder" --platform linux/amd64 --load \
  --build-arg "PYTHON_BASE=$base_digest" --build-arg "SOURCE_SHA=$source_sha" \
  --metadata-file .docker-build-metadata.json -t "$image" .
image_id=$(docker image inspect --format '{{.Id}}' "$image")
[[ "$image_id" == sha256:* ]] || { echo 'STOP: built image identity unavailable' >&2; exit 2; }
printf 'ECG_IMAGE=%s\n' "$image_id" > .env.image.lock
printf 'PYTHON_BASE=%s\nSOURCE_MANIFEST_SHA256=%s\n' "$base_digest" "$source_sha" > .env.build.lock
docker image inspect "$image_id" > .docker-image-inspect.json
echo "Image built and locked: $image_id"
echo 'Load manually before each shell session: set -a; . ./.env.image.lock; set +a'
echo 'No research run has been started.'
