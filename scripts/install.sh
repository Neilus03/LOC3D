#!/usr/bin/env bash
# Linux x86_64, CPython 3.12 and a host CUDA 12.4 developer toolkit.
set -euo pipefail
cd "$(dirname "$0")/.."
fail() { echo "LOC3D setup: $*" >&2; exit 1; }
[ "$(uname -sm)" = "Linux x86_64" ] || fail "This profile requires Linux x86_64."
for tool in git python3.12 nvcc g++; do
  command -v "$tool" >/dev/null || fail "Missing $tool. See docs/installation.md."
done
nvcc --version | grep -q 'release 12.4,' || fail "Use CUDA Toolkit 12.4 (nvcc) and a compatible driver."
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
[ -x "$CUDA_HOME/bin/nvcc" ] || fail "Invalid CUDA_HOME: $CUDA_HOME"
export MAX_JOBS="${MAX_JOBS:-3}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;8.6}"
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH
if [ -e .venv ] && [ ! -f .venv/.loc3d ]; then
  fail "Preserving an existing .venv. Use a clean checkout."
fi
if [ ! -f .venv/.loc3d ]; then
  python3.12 -m venv .venv
  touch .venv/.loc3d
fi
source .venv/bin/activate
mirror=()
if [ -n "${LOC3D_INSTALL_CACHE:-}" ]; then
  cache="$(cd "$LOC3D_INSTALL_CACHE" && pwd)"
  [ -d "$cache/LitePT.git" ] && [ -d "$cache/wheels" ] || fail "Invalid LOC3D_INSTALL_CACHE"
  export PIP_NO_INDEX=1 PIP_FIND_LINKS="$cache/wheels"
  mirror=(--mirror "$cache/LitePT.git")
fi
python -m pip install 'setuptools==70.2.0' 'wheel==0.46.3' 'packaging==26.0'
if [ -n "${LOC3D_INSTALL_CACHE:-}" ]; then
  python -m pip install -r environment/constraints.txt
  attention=$(sed -n 's/.*#sha256=//p' environment/attention.txt)
  flash=("$cache"/wheels/flash_attn-*.whl)
  [ "${#flash[@]}" = 1 ] && [ -f "${flash[0]}" ] || fail "Expected one FlashAttention wheel"
  echo "$attention  ${flash[0]}" | sha256sum --check -
  python -m pip install --no-deps "${flash[0]}"
else
  python -m pip install -r environment/cuda124.txt
  python -m pip install --no-deps -r environment/attention.txt
fi
python -m pip install --no-build-isolation --no-deps .
source_root="$VIRTUAL_ENV/share/loc3d/LitePT"
if [ ! -f "$source_root/loc3d_source_record.json" ]; then
  loc3d prepare --action dependencies --source litept --destination "$source_root" "${mirror[@]}"
fi
python - "$source_root" <<'PY'
import sys
from loc3d.runtime.setup import verify_source
verify_source("litept", sys.argv[1])
PY
python -m pip install --no-build-isolation --no-deps "$source_root/libs/pointrope" "$source_root/libs/pointops"
python -m pip check
loc3d doctor --cpu
echo "Activate with source .venv/bin/activate, then run loc3d doctor on the GPU."
