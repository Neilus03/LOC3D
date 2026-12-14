#!/usr/bin/env bash
# Prepare for installation on an offline Linux host with the same Python ABI.
set -euo pipefail
cd "$(dirname "$0")/.."
cache=${1:?Provide a new directory for Python wheels and LitePT}
mkdir "$cache"
cache="$(cd "$cache" && pwd)"
python3.12 -m pip download --only-binary=:all: --no-deps -d "$cache/wheels" \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --find-links https://data.pyg.org/whl/torch-2.4.0+cu124.html \
  -r environment/constraints.txt -r environment/attention.txt
source_url="$(python3.12 -c 'import json; print(json.load(open("src/loc3d/runtime/assets/sources.lock.json"))["sources"]["litept"]["url"])')"
git clone --bare "$source_url" "$cache/LitePT.git"
echo "Copy $cache to the offline host and set LOC3D_INSTALL_CACHE to its location."
