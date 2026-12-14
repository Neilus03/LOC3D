# Installation

The default profile targets Linux x86-64, CPython 3.12, PyTorch 2.4.1 with CUDA 12.4, and an NVIDIA GPU. The recorded reference environment used Python 3.12.8. The native PointROPE build targets SM 80 and 86. Use an A100 or RTX 3090 for those targets, or compatible hardware such as an RTX 4090. Training and evaluation require CUDA. The CPU checks below cover file formats, protocols and scoring.

## Recommended installation

Install Git, Python 3.12 with `venv`, a CUDA 12.4 toolkit including `nvcc`, a compatible NVIDIA driver and a C++ compiler such as GCC 12. Run from a clean checkout. Use a filesystem with room for the toolkit, wheel cache, build tree and environment. Reserve at least 20 GB for setup, in addition to the datasets and run outputs.

```bash
bash scripts/install.sh
source .venv/bin/activate
loc3d doctor
```

The script creates a project-local environment. It preserves unrelated virtual environments, checks the toolkit, installs the [pinned profile](../environment/cuda124.txt) and the hash-locked FlashAttention wheel, then checks out a pinned LitePT revision, verifies the runtime patch and compiles PointROPE and pointops. It does not download model weights or training data.

`loc3d doctor` loads the extensions and runs a k-nearest-neighbor query and a LitePT forward pass with random parameters. Look for `"check": "native"`, a shape ending in 72 and a GPU name. The doctor reports an uncached model as `absent`. The first demo downloads and verifies the selected model from [GitHub Releases](https://github.com/Neilus03/LOC3D/releases/tag/v1.0.0). To fetch it ahead of time and run the built-in example, use the following commands.

```bash
loc3d download loc3d-encoder-e150
loc3d demo --example room --mode features
```

See [model files and checksums](models.md) for the instance and interactive models.

## When the GPU host is offline

On a connected Linux x86-64 host with Python 3.12, run `bash scripts/cache_install.sh "$HOME/loc3d-dependencies"`. Copy the resulting folder to the GPU host along with the checkout. Run `LOC3D_INSTALL_CACHE="$HOME/loc3d-dependencies" bash scripts/install.sh` there. This selects a local wheel directory and Git mirror. The installer checks the FlashAttention hash, LitePT commit and patched source files as usual. Copy the [model files](models.md#offline-use) separately and point `LOC3D_WEIGHTS_DIR` to that directory. Set `LOC3D_OFFLINE=1` to use a read-only cache.

## Manual steps

Use a fresh checkout and environment. The pinned FlashAttention wheel is for the PyTorch Linux binary ABI.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export TORCH_CUDA_ARCH_LIST="8.0;8.6" MAX_JOBS=3
python -m pip install setuptools==70.2.0 wheel==0.46.3 packaging==26.0
python -m pip install -r environment/cuda124.txt
python -m pip install --no-deps -r environment/attention.txt
python -m pip install --no-deps --no-build-isolation .
export LOC3D_LITEPT_ROOT="$VIRTUAL_ENV/share/loc3d/LitePT"
loc3d prepare --action dependencies --source litept --destination "$LOC3D_LITEPT_ROOT"
python -m pip install --no-deps --no-build-isolation \
  "$LOC3D_LITEPT_ROOT/libs/pointrope" "$LOC3D_LITEPT_ROOT/libs/pointops"
python -m pip check
loc3d doctor
```

The CLI and Python API automatically find the LitePT source under the active environment. Set `LOC3D_LITEPT_ROOT` when using a different location. To update a local install after editing, reinstall the package with `python -m pip install --no-deps --no-build-isolation .`. The wheel includes its own copy of the presets.

## Apptainer

Build a local runtime image from the clean, compiled environment above. Keep credentials, additional packages and research data outside `.venv`. The definition copies installed site packages and LitePT runtime code into a versioned Python image. It does not embed model weights or data. Do not redistribute a built image without reviewing the included dependencies.

```bash
apptainer build loc3d.sif environment/Apptainer.def
export LOC3D_WEIGHTS_DIR="${LOC3D_WEIGHTS_DIR:-$PWD/checkpoints}"
mkdir -p "$LOC3D_WEIGHTS_DIR"
loc3d download loc3d-encoder-e150
apptainer run --cleanenv --bind "$LOC3D_WEIGHTS_DIR:/weights:ro" \
  --env LOC3D_WEIGHTS_DIR=/weights --env LOC3D_OFFLINE=1 loc3d.sif doctor --cpu
apptainer run --cleanenv --nv --bind "$LOC3D_WEIGHTS_DIR:/weights:ro" \
  --env LOC3D_WEIGHTS_DIR=/weights --env LOC3D_OFFLINE=1 loc3d.sif doctor
apptainer run --cleanenv --nv --bind "$LOC3D_WEIGHTS_DIR:/weights:ro" \
  --env LOC3D_WEIGHTS_DIR=/weights --env LOC3D_OFFLINE=1 loc3d.sif demo --example room --mode features --no-browser
```

On systems without a writable home directory inside the container, bind a writable cache and set `XDG_CACHE_HOME` there. Bind your data and output directories explicitly when using evaluation commands. If your host requires a privileged image builder, build on a machine that permits it and transfer the image privately to the GPU host.

## CPU development

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
loc3d doctor --cpu
python -m pytest -q
```

Native tests skip without CUDA. With a GPU, an installed native profile, `pytest` and the three verified downloads, run `LOC3D_TEST_WEIGHTS=1 python -m pytest -q tests/test_publication.py`. To check both task optimizers, frozen and trainable backbones, the three model downloads and checkpoint recovery, run from a fresh shell with one visible GPU.

```bash
source .venv/bin/activate
python -m pip install -r environment/dev.txt
LOC3D_NATIVE_CHECKS=1 LOC3D_TEST_WEIGHTS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  python -m pytest -q tests/test_native_runtime.py tests/test_publication.py tests/test_contrastive_sampler.py
```

The Mask3D recovery test requests deterministic PyTorch algorithms to isolate the restored optimizer state from CUDA reduction order. The default training recipe can show small numerical differences between repeats. See [training](training.md) for the pretraining recovery check. Use the separate [SAM 2 profile](data.md) only to generate teacher annotations.

## Troubleshooting

- If `nvcc` is missing, install the developer toolkit and check `CUDA_HOME` and `PATH`. A PyTorch runtime alone cannot compile these extensions.
- For build memory errors, retry with `MAX_JOBS=1 bash scripts/install.sh`.
- For a missing GPU kernel, compare the GPU capability to the compiled targets. Check the loaded extension with `python -c 'import torch, pointrope; print(pointrope.__file__)'`. A PyTorch fallback is insufficient for native verification.
- For missing LitePT or an import from the wrong checkout, clear stale `PYTHONPATH` entries, activate the intended environment and check `LOC3D_LITEPT_ROOT`.
- If an error needs more context, rerun the command with `LOC3D_DEBUG=1`. Review configured data roots when the doctor reports a missing path.
