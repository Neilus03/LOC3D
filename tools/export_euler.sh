#!/usr/bin/env bash
# Use inside an existing Euler GPU allocation. All writes go to the new site
# destination and temporary storage. Model code and checkpoints are read-only.
set -eo pipefail
module load stack/2024-06 gcc/12.2.0 python/3.12.8 cuda/12.4.1 openblas/0.3.24
set -u
tool_dir=$(cd "$(dirname "$0")" && pwd)
project_data=/cluster/work/igp_psr/nedela
stage=$(mktemp -d "${TMPDIR:-/tmp}/loc3d-web.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
archive="$project_data/delimit3d_feature_parts_six_articulate3d_20261020_v1/source/encoder_source.tar"
export DELIMIT3D_LITEPT_ROOT="$project_data/loc3d_projection_head_4gpu_50ep_20261119_v1/code/deps/LitePT"
printf '%s  %s\n' 2b524f1de86fc1252395b1a0724866f6b5e84dd777808dbb4663f0d66903d341 "$archive" \
  29375f64629b87fdded54fb4bf0fcb3023c67d83af938ba65bc76c749987e27c "$DELIMIT3D_LITEPT_ROOT/litept/model.py" | sha256sum --check --status
tar -xf "$archive" -C "$stage"
export PYTHONPATH="$HOME/.cache/loc3d-export-v1:$project_data/litept_mask3d_artifacts/pointrope_sm80_sm86_py312:$stage/legacy:$stage/utonia:$stage/sonata:$stage/concerto:$DELIMIT3D_LITEPT_ROOT"
export XDG_CACHE_HOME="$stage/cache" CUDA_CACHE_PATH="$stage/cache/cuda" TORCH_EXTENSIONS_DIR="$stage/cache/torch"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset POINTROPE_FORCE_TORCH
"$project_data/litept-env/bin/python" -B "$tool_dir/export_scene.py" --mode fresh "$@"
