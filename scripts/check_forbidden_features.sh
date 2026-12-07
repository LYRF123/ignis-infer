#!/usr/bin/env bash
set -euo pipefail

root=${1:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$root"
failed=0
check() {
  local rule=$1 pattern=$2 result
  shift 2
  local code=0
  result=$(grep -nEr --include='*.h' --include='*.cpp' --include='*.cu' -- "$pattern" "$@") || code=$?
  if (( code == 0 )); then
    printf '%s\n%s\n' "$rule" "$result" >&2
    failed=1
  elif (( code != 1 )); then
    printf 'Could not check %s\n' "$rule" >&2
    failed=1
  fi
}

check 'Unsupported standard header' \
  '^[[:space:]]*#[[:space:]]*include[[:space:]]*[<"](format|expected|print|stacktrace|generator|mdspan|flat_map|ranges)[>"]' src include
check 'Unsupported standard API' \
  'std[[:space:]]*::[[:space:]]*(move_only_function|to_underlying|unreachable|byteswap|views|chars_format)([^_[:alnum:]]|$)' src include
check 'Unsupported glibc API' \
  '(^|[^_[:alnum:]])(gettid|memfd_create|getrandom|reallocarray|explicit_bzero|copy_file_range|statx)[[:space:]]*\(' src include
check 'Explicit exception' '(^|[^_[:alnum:]])throw([^_[:alnum:]]|$)' src include
check 'Allocation or async API in source' 'std[[:space:]]*::[[:space:]]*(stable_sort|async)[[:space:]]*[(<]' src
check 'Direct output in source' 'std[[:space:]]*::[[:space:]]*cout([^_[:alnum:]]|$)|(^|[^_[:alnum:]])(printf|fprintf|snprintf|sprintf)[[:space:]]*\(' \
  src/backend src/models src/runtime src/core/{allocator,arena,buffer,device,dtype,shape,status,tensor_view}.cpp
if (( failed )); then exit 1; fi
echo 'Forbidden feature check passed.'
