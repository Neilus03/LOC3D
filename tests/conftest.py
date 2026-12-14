"""Configure the opt-in recovery test before PyTorch creates a CUDA context."""
import os

if os.environ.get("LOC3D_NATIVE_CHECKS") == "1":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
