#!/usr/bin/env bash
source "$(dirname "$0")/study-env.sh"
docker compose run --rm -T worker doctor --gpu
study preflight
