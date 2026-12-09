#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
repo_root=$(pwd)
base_py=${IGNIS_M2_BASE_PY:-/workdir1/root_conda/envs/py311/bin/python}
venv=${IGNIS_M2_VENV:-/workdir/venvs/ignis-m2-golden}
if [[ ! -x $base_py && -z ${IGNIS_M2_BASE_PY:-} ]]; then
  base_py=$(command -v python3.11 || true)
fi
if [[ -z $base_py || ! -x $base_py ]]; then
  printf 'Set IGNIS_M2_BASE_PY to an existing Python 3.11+ interpreter.\n' >&2
  exit 1
fi
if [[ -e $venv && ! -f $venv/pyvenv.cfg ]]; then
  printf 'Expected a venv at %s\n' "$venv" >&2
  exit 1
fi
"$base_py" -c 'import sys; assert sys.version_info[:2] >= (3, 11), "Pinned Transformers requires Python 3.11+"'
# Reuse the base Torch only if the optional kernels are absent there.
if "$base_py" -c 'from importlib.util import find_spec; import torch; assert torch.__version__ == "2.6.0+cu124"; assert all(find_spec(x) is None for x in ("fla", "causal_conv1d", "kernels"))' 2>/dev/null; then
  "$base_py" -m venv --system-site-packages "$venv"
else
  "$base_py" -m venv "$venv"
fi
py="$venv/bin/python"
"$py" -c 'import sys; assert sys.prefix != sys.base_prefix'
torch_index=${IGNIS_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}
if ! "$py" -c 'import torch; assert torch.__version__ == "2.6.0+cu124"' 2>/dev/null; then
  "$py" -m pip install --require-virtualenv --extra-index-url "$torch_index" 'torch==2.6.0+cu124'
fi
# At this pinned revision, even the base package declares kernels. Install
# the pinned source with dependency resolution disabled for that package only.
requirements="$repo_root/python/requirements-m2-golden.txt"
transformers=$(sed -n '/^transformers @ /p' "$requirements")
"$py" -m pip install --require-virtualenv -r <(sed '/^transformers @ /d' "$requirements")
"$py" -m pip install --require-virtualenv --no-deps "$transformers"
PYTHONPATH="$repo_root/python" "$py" -m ignis_tools.qwen4_m2_golden check-env
