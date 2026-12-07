#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="/workdir1/root_conda/envs/ignis-cu124/bin:$PATH"
py=${IGNIS_GOLDEN_PY:-/workdir1/root_conda/envs/py310/bin/python}
debug_preset=${IGNIS_DEBUG_TEST_PRESET:-linux-cpu-debug-nosan}
debug_build_preset=${debug_preset%-noleak}
golden=$(mktemp -d /workdir/ignis-golden.XXXXXXXX)
export IGNIS_GOLDEN_DIR="$golden"

labels=(debug golden acceptance cuda abi_and_smoke)
results=(PENDING PENDING PENDING PENDING PENDING)
current=0
summary() {
  local exit_code=$?
  if (( exit_code != 0 && current < ${#labels[@]} )); then results[$current]=FAIL; fi
  printf '\n%-20s %s\n' 'Step' 'Result'
  local i
  for i in "${!labels[@]}"; do printf '%-20s %s\n' "${labels[i]}" "${results[i]}"; done
  rm -rf -- "$golden"
  return "$exit_code"
}
trap summary EXIT

find_model() {
  local pattern=$1 config
  config=$(find /workdir /workdir1 -maxdepth 6 -name config.json -ipath "$pattern" -print -quit)
  if [[ -z $config ]]; then return 1; fi
  dirname "$config"
}

runner=()
if [[ -n ${SETARCH:-} ]]; then
  read -r -a runner <<<"$SETARCH"
elif [[ $debug_build_preset == linux-cpu-debug && -r /proc/sys/vm/mmap_rnd_bits && $(cat /proc/sys/vm/mmap_rnd_bits) == 32 ]]; then
  runner=(setarch x86_64 -R)
fi

cmake --preset "$debug_build_preset"
cmake --build --preset "$debug_build_preset"
"${runner[@]}" ctest --preset "$debug_preset"
results[current++]=PASS

qwen2=${IGNIS_QWEN2_DIR:-$(find_model '*Qwen2.5-0.5B*' || true)}
qwen3=${IGNIS_QWEN3_DIR:-$(find_model '*Qwen3-0.6B*' || true)}
llama=${IGNIS_LLAMA_DIR:-$(find_model '*Llama-3.2-1B*' || true)}
if [[ -z $qwen2 || -z $qwen3 ]]; then
  echo 'Provide local Qwen2.5-0.5B and Qwen3-0.6B directories via IGNIS_QWEN2_DIR and IGNIS_QWEN3_DIR.' >&2
  exit 1
fi
(
  cd python
  "$py" -m ignis_tools.gen_golden dtype --out "$golden"
  "$py" -m ignis_tools.gen_golden tokenizer --tokenizer-json "$qwen2/tokenizer.json" --name qwen2.5-0.5b --out "$golden"
  "$py" -m ignis_tools.gen_golden tokenizer --tokenizer-json "$qwen3/tokenizer.json" --name qwen3-0.6b --out "$golden"
  if [[ -n $llama && -f $llama/tokenizer.json ]]; then
    "$py" -m ignis_tools.gen_golden tokenizer --tokenizer-json "$llama/tokenizer.json" --name llama-3.2-1b --out "$golden"
  else
    echo 'Optional Llama-3.2-1B tokenizer unavailable.'
  fi
  "$py" -m ignis_tools.gen_golden tiny --out "$golden"
  "$py" -m ignis_tools.gen_golden model --model-dir "$qwen2" --name qwen2.5-0.5b --out "$golden"
)
results[current++]=PASS

cmake --preset linux-cpu-release
cmake --build --preset linux-cpu-release
ctest --preset m0-acceptance
results[current++]=PASS

cmake --preset cuda-sm90
cmake --build --preset cuda-sm90
ctest --preset cuda-sm90 -L cuda
results[current++]=PASS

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
"$cli" --synthetic qwen2 --prompt 'hello world' --max-new-tokens 16
"$cli" --model "$qwen2" --prompt 'The capital of France is' --max-new-tokens 16
results[current++]=PASS
