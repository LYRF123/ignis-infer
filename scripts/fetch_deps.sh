#!/usr/bin/env bash
set -euo pipefail

out=${1:-/workdir/ignis-deps}
mkdir -p "$out"
cd "$out"
if command -v sha256sum >/dev/null; then
  checksum=(sha256sum -c)
else
  checksum=(shasum -a 256 -c)
fi

fetch() {
  local name=$1 url=$2 hash=$3
  if [[ -f $name ]] && "${checksum[@]}" <<<"$hash  $name"; then
    return
  fi
  local tmp
  tmp=$(mktemp "./$name.XXXXXX")
  if ! curl --fail --location --show-error --silent "$url" -o "$tmp" ||
     ! "${checksum[@]}" <<<"$hash  $tmp"; then
    rm -f "$tmp"
    return 1
  fi
  mv -f "$tmp" "$name"
}
fetch googletest-1.17.0.tar.gz \
  https://github.com/google/googletest/archive/refs/tags/v1.17.0.tar.gz \
  65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
fetch nlohmann-json-3.12.0.tar.xz \
  https://github.com/nlohmann/json/releases/download/v3.12.0/json.tar.xz \
  42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa
fetch utf8proc-2.10.0.tar.gz \
  https://github.com/JuliaStrings/utf8proc/archive/refs/tags/v2.10.0.tar.gz \
  6f4f1b639daa6dca9f80bc5db1233e9cbaa31a67790887106160b33ef743f136
