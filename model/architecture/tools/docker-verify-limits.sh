#!/usr/bin/env bash
# Verify a running, project-owned container without changing its limits.
set -euo pipefail
if [[ $# -ne 1 ]]; then echo "Usage: bash tools/docker-verify-limits.sh CONTAINER_ID" >&2; exit 2; fi
container=$1
project=$(docker inspect --format '{{index .Config.Labels "com.docker.compose.project"}}' "$container")
[[ "$project" == ecg-architecture-study ]] || { echo 'STOP: container is not this Compose project' >&2; exit 2; }
docker inspect --format 'CPU nano={{.HostConfig.NanoCpus}} RAM={{.HostConfig.Memory}} RAM+swap={{.HostConfig.MemorySwap}} PIDs={{.HostConfig.PidsLimit}} ReadOnly={{.HostConfig.ReadonlyRootfs}}' "$container"
limits=$(docker inspect --format '{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}} {{.HostConfig.MemorySwap}}' "$container")
[[ "$limits" == '4000000000 8589934592 8589934592' ]] || { echo 'STOP: container limits differ from approved profile' >&2; exit 2; }
docker exec "$container" sh -c 'cat /sys/fs/cgroup/cpu.max; cat /sys/fs/cgroup/memory.max; cat /sys/fs/cgroup/memory.swap.max'
echo 'PASS: Docker hard CPU/RAM/no-swap limits. This is not a GPU-compute utilization cap.'
