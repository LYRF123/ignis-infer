#!/usr/bin/env bash
set -euo pipefail

if [[ ! -f CMakePresets.json ]]; then
  echo 'Run this script from the ignis-infer repository root.' >&2
  exit 2
fi
exec rsync -az --delete --exclude='/build/' --exclude='/.git/' --exclude='/.cache/' \
  --exclude='__pycache__/' --exclude='.DS_Store' \
  -e 'ssh -p 16534 -o ConnectTimeout=15 -o ServerAliveInterval=15' ./ h100:/workdir/ignis-infer/
