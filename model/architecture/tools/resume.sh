#!/usr/bin/env bash
source "$(dirname "$0")/study-env.sh"
if docker ps -q --filter "name=^/${container}$" | grep -q .; then echo 'Antrean masih aktif'; exit 2; fi
study resume-check
bash tools/start.sh
