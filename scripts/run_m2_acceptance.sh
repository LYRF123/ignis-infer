#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
repo_root=$(pwd)
export PATH="/workdir1/root_conda/envs/ignis-cu124/bin:$PATH"
export PYTHONPATH="$repo_root/python${PYTHONPATH:+:$PYTHONPATH}"
export IGNIS_M2_THREADS=${IGNIS_M2_THREADS:-12}
py=${IGNIS_M2_PY:-/workdir/venvs/ignis-m2-golden/bin/python}
m1_py=${IGNIS_QWEN4_PY:-/workdir1/root_conda/envs/py310/bin/python}
gpu=${IGNIS_M2_GPU:-${CUDA_VISIBLE_DEVICES:-0}}
gpu=${gpu%%,*}
export CUDA_VISIBLE_DEVICES=$gpu
export CUBLAS_WORKSPACE_CONFIG=:4096:8

git rev-parse HEAD
git status --short
hostname
nproc
if [[ -r /sys/fs/cgroup/memory.max ]]; then
  memory_limit=$(cat /sys/fs/cgroup/memory.max)
elif [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]]; then
  memory_limit=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)
else
  memory_limit=max
fi
printf 'memory.max=%s\n' "$memory_limit"
if [[ -r /sys/fs/cgroup/cpu.max ]]; then
  printf 'cpu.max=%s\n' "$(cat /sys/fs/cgroup/cpu.max)"
elif [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us && -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]]; then
  printf 'cpu.max=%s %s\n' "$(cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us)" "$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us)"
fi
free -g
host_kb=$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)
if [[ $memory_limit != max ]] && (( memory_limit < 64 * 1024 * 1024 * 1024 )); then
  printf 'M2 needs at least 64 GiB of cgroup memory.\n' >&2
  exit 1
fi
if (( host_kb < 64 * 1024 * 1024 )); then
  printf 'M2 needs at least 64 GiB of host memory.\n' >&2
  exit 1
fi

status=$(nvidia-smi -i "$gpu" --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits)
printf '%s\n' "$status"
applications=$(nvidia-smi -i "$gpu" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits)
printf '%s\n' "$applications"
if ! awk -F, 'NF != 3 || $2 !~ /^[[:space:]]*[0-9]+[[:space:]]*$/ ||
    $3 !~ /^[[:space:]]*[0-9]+[[:space:]]*$/ || $3 - $2 < 61440 {exit 1}' <<<"$status" ||
   ! awk -F, 'NF && ($NF !~ /^[[:space:]]*[0-9]+[[:space:]]*$/ || $NF > 2048) {exit 1}' <<<"$applications"; then
  printf 'M2 needs 60 GiB of free GPU memory and no competing compute process above 2 GiB.\n' >&2
  exit 1
fi

if [[ -z ${IGNIS_QWEN4_DIR:-} ]]; then
  IGNIS_QWEN4_DIR=/workdir/models/Qwen4-35B-A3B-FP8
  if [[ ! -f $IGNIS_QWEN4_DIR/model.safetensors.index.json ]]; then
    model_config=$(find /workdir /workdir1 -maxdepth 7 -name config.json \
      -ipath '*Qwen4-35B-A3B-FP8*' -print -quit 2>/dev/null || true)
    if [[ -n $model_config ]]; then IGNIS_QWEN4_DIR=$(dirname "$model_config"); fi
  fi
fi
if [[ ! -f $IGNIS_QWEN4_DIR/model.safetensors.index.json ]]; then
  printf 'Set IGNIS_QWEN4_DIR to the local checkpoint.\n' >&2
  exit 1
fi
IGNIS_QWEN4_DIR=$(cd "$IGNIS_QWEN4_DIR" && pwd)
export IGNIS_QWEN4_DIR
if [[ ! -x $py ]]; then
  printf 'Missing %s. Run scripts/setup_m2_golden_env.sh separately.\n' "$py" >&2
  exit 1
fi
"$py" -m ignis_tools.qwen4_m2_golden check-env

release="$repo_root/build/linux-cpu-release"
debug="$repo_root/build/linux-cpu-debug-nosan"
golden=$(mktemp -d /workdir/ignis-qwen4-m2-golden.XXXXXXXX)
trap 'rm -rf -- "$golden"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export IGNIS_QWEN4_M2_GOLDEN_DIR=$golden
base_golden=${IGNIS_GOLDEN_DIR:-/workdir/ignis-golden}
m0_pattern='^(DTypeGolden|TokenizerGolden[.](Qwen25|Qwen3)|TinyGolden|RealGolden|ForwardNoAlloc[.]PrefillAndDecodeEveryArchitecture|smoke[.]cli_synthetic_(llama|qwen2|qwen3)$)'
timings="$golden/timings.tsv"

timed() {
  local stage=$1 start elapsed code=0
  shift
  start=$(date +%s)
  "$@" || code=$?
  elapsed=$(( $(date +%s) - start ))
  printf '%s\t%s\t%s\n' "$stage" "$elapsed" "$code" >>"$timings"
  return "$code"
}

timed_with_rss() {
  local stage=$1
  shift
  timed "$stage" "$py" - "$golden/$stage-rss-kib.txt" "$@" <<'PY'
from pathlib import Path
import resource
import subprocess
import sys

output, *command = sys.argv[1:]
result = subprocess.run(command)
peak_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
Path(output).write_text(f"{peak_kib}\n")
raise SystemExit(result.returncode if result.returncode >= 0 else 128 - result.returncode)
PY
}

check_junit() {
  "$py" - "$@" <<'PY'
import sys
import xml.etree.ElementTree as ET

report, *required = sys.argv[1:]
root = ET.parse(report).getroot()
for suite in [root, *root.findall(".//testsuite")]:
    for attr in ("failures", "errors", "skipped"):
        if int(suite.attrib.get(attr, "0")):
            raise SystemExit(f"Nonzero {attr} in {report}")

cases = root.findall(".//testcase")
if not cases:
    raise SystemExit(f"No test cases in {report}")
seen = set()
for case in cases:
    name = case.attrib.get("name", "")
    codes = ("failure", "error", "skipped")
    if not name or case.attrib.get("status") != "run" or any(case.find(k) is not None for k in codes):
        raise SystemExit(f"Incomplete test in {report}: {name}")
    out = "\n".join(case.findtext(k) or "" for k in ("system-out", "system-err"))
    for marker in ("The rest of the test output was removed", "This part of the test output was removed",
                   "[  SKIPPED ]"):
        if marker in out:
            raise SystemExit(f"{name} in {report}: {marker}")
    seen.add(name)
if missing := sorted(set(required) - seen):
    raise SystemExit(f"Missing tests in {report}: {missing}")
print(f"Verified {len(cases)} tests in {report}")
PY
}

ctest_junit() {
  local preset=$1 report=$2
  shift 2
  ctest --preset "$preset" --test-output-size-passed 0 --test-output-size-failed 0 \
    --output-junit "$report" "$@"
}

timed debug_configure cmake --preset linux-cpu-debug-nosan
timed debug_build cmake --build --preset linux-cpu-debug-nosan
timed debug_tests ctest_junit linux-cpu-debug-nosan "$debug/m2-unit.xml" -L '^(unit|lint|smoke)$'
timed release_configure cmake --preset linux-cpu-release
timed release_build cmake --build --preset linux-cpu-release
timed release_tests ctest_junit linux-cpu-release "$release/m2-unit.xml" -L '^(unit|lint|smoke)$'
cli="$release/bin/ignis_cli"
"$cli" inspect --synthetic qwen4 --synthetic-dir "$golden/tiny" >"$golden/tiny-inspect.json"
timed selftest "$py" -m ignis_tools.qwen4_m2_golden selftest --model-dir "$golden/tiny"
timed tiny "$py" -m ignis_tools.qwen4_m2_golden tiny --check-committed \
  --model-dir "$golden/tiny" --out "$repo_root/tests/data/qwen4"
timed_with_rss real "$py" -m ignis_tools.qwen4_m2_golden real \
  --model-dir "$IGNIS_QWEN4_DIR" --tiny-model-dir "$golden/tiny" --out "$golden" --device cuda
if [[ ${IGNIS_M2_STOCK:-0} == 1 ]]; then
  if ! timed_with_rss stock "$py" -m ignis_tools.qwen4_m2_golden real-stock \
      --model-dir "$IGNIS_QWEN4_DIR" --out "$golden" --device cuda; then
    printf 'Optional real-stock run failed. See its process status in the report.\n' >&2
  fi
fi

junit="$release/m2-acceptance.xml"
timed_with_rss acceptance ctest --preset m2-acceptance \
  --test-output-size-passed 0 --test-output-size-failed 0 --output-junit "$junit"
check_junit "$junit" \
  Qwen4TinyHfGolden.ExactAndStock Qwen4TinyHfGolden.GreedyContinuation \
  Qwen4RealGolden.PrefillLogitsP1toP6 Qwen4RealGolden.LayerwiseP1 Qwen4RealGolden.SparseLongP7 \
  Qwen4RealGolden.TeacherForcedDecode Qwen4RealGolden.GreedyContinuation Qwen4RealGolden.ChunkedEqualsPrefillP1 \
  ForwardNoAlloc.Qwen4PrefillChunkDecode smoke.cli_generate_qwen4_real

timed_with_rss cli "$cli" --model "$IGNIS_QWEN4_DIR" \
  --prompt 'The capital of France is' --max-new-tokens 16 --threads "$IGNIS_M2_THREADS" --print-ids \
  >"$golden/cli.out" 2>"$golden/cli.err"
cat "$golden/cli.out" "$golden/cli.err"

export IGNIS_GOLDEN_DIR=$base_golden
timed m0 ctest_junit m0-acceptance "$release/m2-m0-regression.xml" -R "$m0_pattern"
check_junit "$release/m2-m0-regression.xml" ForwardNoAlloc.PrefillAndDecodeEveryArchitecture \
  DTypeGolden.PyTorchConversions TinyGolden.ForwardAndDecodeAcrossThreeArchitecturesAndTwoDtypes \
  RealGolden.FullForwardP0
m1_golden="$golden/m1"
mkdir -p "$m1_golden"
ln -s "$(cd "$base_golden" && pwd)/tokenizer" "$m1_golden/tokenizer"
"$m1_py" -m ignis_tools.qwen4_reference all --model-dir "$IGNIS_QWEN4_DIR" --out "$m1_golden"
export IGNIS_GOLDEN_DIR=$m1_golden
timed m1 ctest_junit m1-acceptance "$release/m2-m1-regression.xml"
check_junit "$release/m2-m1-regression.xml" Qwen4Fp8Golden.BitExactWithPyTorch26 \
  Qwen4RealManifest.BindsCheckpointAndReconcilesEveryByteCategory Qwen4TokenizerGolden.CompatibilityAndTiktoken

symbols=$(objdump -T "$cli" | grep -oE 'GLIBC(XX)?_[0-9.]+' | sort -uV)
printf '%s\n' "$symbols"
while IFS= read -r symbol; do
  case "$symbol" in
    GLIBCXX_*) maximum=3.4.19 ;;
    GLIBC_*) maximum=2.17 ;;
  esac
  version=${symbol#*_}
  if [[ $(printf '%s\n' "$version" "$maximum" | sort -V | tail -n1) != "$maximum" ]]; then
    printf 'Unsupported ABI symbol %s\n' "$symbol" >&2
    exit 1
  fi
done <<<"$symbols"

"$py" - "$junit" "$golden" "$release/m2-report.json" <<'PY'
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import xml.etree.ElementTree as ET

junit, temporary, report = map(Path, sys.argv[1:])
root = ET.parse(junit).getroot()
measurements = {}
for case in root.findall(".//testcase"):
    for line in (case.findtext("system-out") or "").splitlines():
        if line.startswith("M2_METRIC "):
            for metric in line.split()[1:]:
                key, value = metric.split("=", 1)
                measurements[key] = float(value)
for key, value in re.findall(r"(prefill_ms|decode_tok_s)=([0-9.eE+-]+)", (temporary / "cli.err").read_text()):
    measurements[f"cli_{key}"] = float(value)
stages = {}
for line in (temporary / "timings.tsv").read_text().splitlines():
    name, seconds, code = line.split("\t")
    stages[name] = {"seconds": int(seconds), "exit_code": int(code)}
    rss = temporary / f"{name}-rss-kib.txt"
    if rss.is_file():
        stages[name]["peak_rss_kib"] = int(rss.read_text())
provenance = json.loads((temporary / "real_hf_golden.json").read_text())
if "cuda_peak_allocated_bytes" in provenance:
    stages["real"]["cuda_peak_allocated_bytes"] = provenance["cuda_peak_allocated_bytes"]
    stages["real"]["cuda_peak_reserved_bytes"] = provenance["cuda_peak_reserved_bytes"]
stock = temporary / "real_stock.json"
data = {"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "host": socket.gethostname(), "preset": "m2-acceptance", "measurements": measurements,
        "stages": stages}
if stock.is_file():
    data["stock"] = json.loads(stock.read_text())
report.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
print(report)
PY
