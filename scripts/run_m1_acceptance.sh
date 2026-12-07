#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="/workdir1/root_conda/envs/ignis-cu124/bin:$PATH"
py=${IGNIS_QWEN4_PY:-/workdir1/root_conda/envs/py310/bin/python}

if [[ -z ${IGNIS_QWEN4_DIR:-} ]]; then
  config=$(find /workdir /workdir1 -maxdepth 7 -name config.json \
    -ipath '*Qwen4-35B-A3B-FP8*' -print -quit 2>/dev/null || true)
  if [[ -n $config ]]; then export IGNIS_QWEN4_DIR=$(dirname "$config"); fi
fi
if [[ -z ${IGNIS_QWEN4_DIR:-} || ! -f $IGNIS_QWEN4_DIR/model.safetensors.index.json ]]; then
  echo 'Set IGNIS_QWEN4_DIR to an existing local Qwen4-35B-A3B-FP8 checkpoint.' >&2
  exit 1
fi
IGNIS_QWEN4_DIR=$(cd "$IGNIS_QWEN4_DIR" && pwd)
export IGNIS_QWEN4_DIR

golden=$(mktemp -d /workdir/ignis-qwen4-golden.XXXXXXXX)
trap 'rm -rf -- "$golden"' EXIT
export IGNIS_GOLDEN_DIR=$golden

git rev-parse HEAD
git status --short
hostname
PYTHONPATH=python "$py" -m ignis_tools.qwen4_reference all \
  --model-dir "$IGNIS_QWEN4_DIR" --out "$golden"

cmake --preset linux-cpu-debug-nosan
cmake --build --preset linux-cpu-debug-nosan
ctest --preset linux-cpu-debug-nosan

cmake --preset linux-cpu-release
cmake --build --preset linux-cpu-release
ctest --preset m1-acceptance --output-junit build/linux-cpu-release/m1-acceptance.xml
if grep -q '<skipped' build/linux-cpu-release/m1-acceptance.xml; then
  echo 'M1 acceptance must run every selected test.' >&2
  exit 1
fi

cli=build/linux-cpu-release/bin/ignis_cli
symbols=$(objdump -T "$cli" | grep -oE 'GLIBC(XX)?_[0-9.]+' | sort -uV)
printf '%s\n' "$symbols"
while IFS= read -r symbol; do
  case "$symbol" in
    GLIBCXX_*) maximum=3.4.19 ;;
    GLIBC_*) maximum=2.17 ;;
  esac
  version=${symbol#*_}
  if [[ $(printf '%s\n' "$version" "$maximum" | sort -V | tail -n1) != "$maximum" ]]; then
    printf 'Unsupported version %s\n' "$symbol" >&2
    exit 1
  fi
done <<<"$symbols"

"$cli" inspect --model "$IGNIS_QWEN4_DIR" | tee build/linux-cpu-release/m1-inspect.json
