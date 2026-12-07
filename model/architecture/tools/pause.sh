#!/usr/bin/env bash
source "$(dirname "$0")/study-env.sh"
mkdir -p "$state"
touch "$state/PAUSE_REQUEST"
echo 'Jeda diminta. Periksa status sebelum resume.'
