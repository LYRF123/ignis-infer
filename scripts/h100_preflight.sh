#!/usr/bin/env bash
set -euo pipefail

cxx=${IGNIS_CXX:-/opt/rh/devtoolset-11/root/usr/bin/g++}
py=${IGNIS_GOLDEN_PY:-/workdir1/root_conda/envs/py310/bin/python}

uname -r
cat /etc/centos-release
ldd --version
"$cxx" --version
cmake --version
ninja --version
ccache --version
nvcc --version
[[ $("$cxx" -dumpfullversion) == 11.2.1 ]]
cmake_version=$(cmake --version | awk 'NR==1 {print $3}')
if [[ $(printf '%s\n' 3.25 "$cmake_version" | sort -V | head -n1) != 3.25 ]]; then
  echo 'CMake 3.25 or newer is required.' >&2
  exit 1
fi
nvcc --version | grep -E 'release 12\.4,'
stdlib=$("$cxx" -print-file-name=libstdc++.so)
cat "$stdlib"
grep -q 'libstdc++_nonshared' "$stdlib"
sanitizers_available=1
for name in libasan.so libubsan.so; do
  location=$("$cxx" -print-file-name="$name")
  printf '%s -> %s\n' "$name" "$location"
  if [[ $location != /* || ! -f $location ]]; then
    sanitizers_available=0
  fi
done
if (( ! sanitizers_available )); then
  echo 'NOTICE: 64-bit libasan/libubsan not installed for devtoolset-11; use linux-cpu-debug-nosan on H100 (ASan/UBSan runs in Ubuntu CI).'
fi

runner=()
if [[ -r /proc/sys/vm/mmap_rnd_bits ]]; then
  rnd_bits=$(cat /proc/sys/vm/mmap_rnd_bits)
  printf 'vm.mmap_rnd_bits=%s\n' "$rnd_bits"
  if [[ $rnd_bits == 32 ]]; then
    echo 'USE: setarch x86_64 -R'
    runner=(setarch x86_64 -R)
  fi
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat >"$tmp/probe.cpp" <<'CPP'
#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <span>
#include <thread>

int main() {
  std::array<float, 1> values{1.0f};
  std::span<const float> view(values);
  std::thread worker([] {});
  worker.join();
  return std::filesystem::exists("/") && std::bit_cast<std::uint32_t>(view[0]) == 0x3f800000 ? 0 : 1;
}
CPP
if (( sanitizers_available )); then
  "$cxx" -std=c++20 -pthread -fsanitize=address,undefined "$tmp/probe.cpp" -o "$tmp/probe"
  ASAN_OPTIONS=detect_leaks=0 ${runner[@]+"${runner[@]}"} "$tmp/probe"
  cat >"$tmp/leak.cpp" <<'CPP'
#include <cstdlib>
int main() {
  char* memory = static_cast<char*>(std::malloc(32));
  if (!memory) return 1;
  static_cast<volatile char*>(memory)[0] = 1;
  return 0;
}
CPP
  "$cxx" -std=c++20 -fsanitize=address "$tmp/leak.cpp" -o "$tmp/leak"
  leak_report=$(ASAN_OPTIONS=detect_leaks=1 ${runner[@]+"${runner[@]}"} "$tmp/leak" 2>&1) || true
  case "$leak_report" in
    *'detected memory leaks'*) echo 'LeakSanitizer detected the intentional leak.' ;;
    *'fatal error'*) echo 'LeakSanitizer fatal error. Use the noleak preset only with approval.' ;;
    *) printf 'Unexpected LeakSanitizer output\n%s\n' "$leak_report" >&2; exit 1 ;;
  esac
else
  "$cxx" -std=c++20 -pthread "$tmp/probe.cpp" -o "$tmp/probe"
  "$tmp/probe"
fi
env | grep -E '^(CFLAGS|CXXFLAGS|CPPFLAGS|CUDAFLAGS|LDFLAGS|CC|CXX)=' || true
for file in /sys/fs/cgroup/{memory.max,memory/memory.limit_in_bytes,cpu.max}; do
  if [[ -r $file ]]; then printf '%s ' "$file"; cat "$file"; fi
done
nproc
free -g
df -h /workdir
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
"$py" -c 'import torch, transformers, tokenizers, safetensors; print(torch.__version__, transformers.__version__, tokenizers.__version__, safetensors.__version__)'
for url in https://github.com https://huggingface.co; do
  if curl --head --silent --show-error --fail --location --max-time 15 "$url" >/dev/null; then
    printf 'Reachable %s\n' "$url"
  else
    printf 'Unreachable %s\n' "$url"
  fi
done
find /workdir /workdir1 -maxdepth 6 -name config.json \
  \( -ipath '*Qwen2.5-0.5B*' -o -ipath '*Qwen3-0.6B*' -o -ipath '*Llama-3.2-1B*' \) -print
