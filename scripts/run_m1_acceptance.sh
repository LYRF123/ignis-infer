#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
repo_root=$(pwd)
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

base_golden=${IGNIS_GOLDEN_DIR:-/workdir/ignis-golden}
if [[ ! -f $base_golden/tokenizer/qwen2.5-0.5b.jsonl || ! -f $base_golden/tokenizer/qwen3-0.6b.jsonl ]]; then
  printf 'Missing provisioned M0 tokenizer goldens under %s/tokenizer.\n' "$base_golden" >&2
  exit 1
fi
base_golden=$(cd "$base_golden" && pwd)

golden=$(mktemp -d /workdir/ignis-qwen4-golden.XXXXXXXX)
trap 'rm -rf -- "$golden"' EXIT
ln -s "$base_golden/tokenizer" "$golden/tokenizer"
export IGNIS_GOLDEN_DIR=$golden

check_junit() {
  local report=$1
  shift
  if [[ ! -s $report ]]; then
    printf 'Missing or empty JUnit report: %s\n' "$report" >&2
    return 1
  fi
  "$py" - "$report" "$@" <<'PY'
import sys
import xml.etree.ElementTree as ET

report = sys.argv[1]
required = sys.argv[2:]
root = ET.parse(report).getroot()
for attr in ('failures', 'errors', 'skipped'):
    if int(root.attrib.get(attr, '0')) != 0:
        raise SystemExit(f'Non-zero {attr} in {report}: {root.attrib.get(attr)}')

cases = root.findall('.//testcase')
if not cases:
    raise SystemExit(f'No testcases recorded in {report}')

seen = {}
for case in cases:
    name = case.attrib.get('name', '')
    status = case.attrib.get('status', '')
    if case.find('failure') is not None or case.find('error') is not None:
        raise SystemExit(f'Test failed in {report}: {name}')
    if case.find('skipped') is not None or status != 'run':
        raise SystemExit(f'Test did not run cleanly in {report}: {name} (status={status!r})')
    out = case.findtext('system-out') or ''
    if any(marker in out for marker in (
        'The rest of the test output was removed',
        'This part of the test output was removed',
    )):
        raise SystemExit(f'CTest truncated test output in {report}: {name}')
    if '[  SKIPPED ]' in out:
        raise SystemExit(f'GoogleTest skipped inside {report}: {name}')
    seen[name] = status

missing = [name for name in required if name not in seen]
if missing:
    raise SystemExit(f'Required tests missing from {report}: {missing}')
print(f'Verified {len(cases)} tests passed with 0 skips in {report}')
PY
}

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

junit="$repo_root/build/linux-cpu-release/m1-acceptance.xml"
rm -f -- "$junit"
ctest --preset m1-acceptance --test-output-size-passed 0 --test-output-size-failed 0 \
  --output-junit "$junit"
check_junit "$junit" \
  Qwen4Fp8Golden.BitExactWithPyTorch26 \
  Qwen4RealManifest.BindsCheckpointAndReconcilesEveryByteCategory \
  Qwen4TokenizerGolden.CompatibilityAndTiktoken \
  TokenizerGolden.Qwen25 \
  TokenizerGolden.Qwen3 \
  smoke.cli_inspect_qwen4

if [[ -f $golden/tokenizer/llama-3.2-1b.jsonl ]]; then
  llama_junit="$repo_root/build/linux-cpu-release/m1-llama-tokenizer.xml"
  rm -f -- "$llama_junit"
  ctest --preset linux-cpu-release -R '^TokenizerGolden[.]OptionalLlama32$' \
    --test-output-size-passed 0 --test-output-size-failed 0 --output-junit "$llama_junit"
  check_junit "$llama_junit" TokenizerGolden.OptionalLlama32
else
  printf 'Optional Llama-3.2 tokenizer golden not provisioned at %s/tokenizer/llama-3.2-1b.jsonl.\n' \
    "$base_golden"
fi

cli="$repo_root/build/linux-cpu-release/bin/ignis_cli"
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

"$cli" inspect --model "$IGNIS_QWEN4_DIR" | tee "$repo_root/build/linux-cpu-release/m1-inspect.json"
