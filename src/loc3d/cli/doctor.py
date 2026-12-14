"""Environment checks. Native mode executes kernels without fetching any weights."""
import importlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

from loc3d import __version__, catalog, room
from loc3d.registry import cache_dir, verify
from loc3d.runtime.config import preset


def check(cpu=False):
    report = {"loc3d": __version__, "paths": {}, "weights": {}}
    for module in ("numpy", "safetensors", "torch", "scipy", "yaml", "plyfile"):
        report[module] = getattr(importlib.import_module(module), "__version__", "installed")
    directory = cache_dir()
    if directory.is_dir() and os.environ.get("LOC3D_OFFLINE") == "1":
        report.update(cache=str(directory), cache_mode="offline")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory):
            report.update(cache=str(directory), free_bytes=shutil.disk_usage(directory).free)
    for model in catalog().values():
        preset(model.config)
        path = directory / model.filename
        report["weights"][model.id] = "verified" if path.exists() and verify(path, model) else "absent"
    for var in sorted(os.environ):
        if var.startswith("LOC3D_") and var.endswith(("_ROOT", "_SCANS", "_LIST", "_NORMALS", "_OBJECTS")):
            report["paths"][var] = "found" if Path(os.environ[var]).expanduser().exists() else "missing"
    scene = room()
    report["example_points"] = len(scene.points)
    if not cpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA device visible. Check the driver and GPU allocation or run loc3d doctor --cpu")
        from loc3d.inference.api import litept_root
        from loc3d.models.litept_wrapper import LitePTBackbone
        report.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
        for name in ["spconv.pytorch", "torch_scatter", "torch_cluster", "pointrope", "pointops._C", "flash_attn"]:
            report[name] = getattr(importlib.import_module(name), "__version__", "loaded")
        from pointops import knn_query
        import numpy as np
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        sample = torch.as_tensor(scene.points[::8].copy(), device="cuda")
        vector = torch.as_tensor(np.column_stack([scene.colors / 255, scene.normals])[::8].copy(),
                                 dtype=torch.float32, device="cuda")
        index, _ = knn_query(2, sample[:64], torch.tensor([64], device="cuda", dtype=torch.int32))
        if index.shape != (64, 2) or (index < 0).any() or (index >= 64).any():
            raise RuntimeError("pointops kNN returned invalid results")
        with torch.inference_mode():
            model = LitePTBackbone(litept_root=str(litept_root()), in_channels=6,
                                   grid_size=.05, litept_variant="litept_s_star").eval().cuda()
            from libs.pointrope import PointROPE
            if not PointROPE.__module__.endswith("pointrope_cuda"):
                raise RuntimeError("PointROPE CUDA extension did not load")
            x = model(sample, vector).scene_tokens
            if x.shape[1] != 72 or not torch.isfinite(x).all():
                raise RuntimeError("Invalid LitePT descriptor output")
            torch.cuda.synchronize()
            report.update(native_shape=list(x.shape), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          forward_check_s=round(time.perf_counter() - start, 3))
    report["check"] = "cpu" if cpu else "native"
    print(json.dumps(report, indent=2))
    if "missing" in report["paths"].values():
        raise ValueError("A configured data or source path is missing")
