"""Split, original vertex checks and atomic scene caches for the semantic probe."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from loc3d.runtime.config import preset
from loc3d.training.contracts import load_scene_ids


def split(name):
    return load_scene_ids(preset(f"splits/scannet_{name}.txt"))


def save(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **values)
    Path(f.name).replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def ordered(points, other):
    if not np.array_equal(points, other):
        raise ValueError("ScanNet mesh vertex coordinates or order differ between inputs")


def point_data(root, subset, scene):
    folder = root / subset / scene
    data = {
        k: np.load(folder / (k + ".npy"), allow_pickle=False).astype(np.float32)
        for k in ("coord", "color", "normal")
    }
    data["segment"] = np.load(folder / "segment20.npy", allow_pickle=False).astype(np.int64).reshape(-1)
    normal = data["normal"]
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    if (
        not all(
            v.shape == (len(data["segment"]), 3) and np.isfinite(v).all()
            for k, v in data.items()
            if k != "segment"
        )
        or data["color"].min() < 0
        or not 1.5 < data["color"].max() <= 255
        or data["segment"].min() < -1
        or data["segment"].max() >= 20
    ):
        raise ValueError(f"Invalid Pointcept ScanNet data for {scene}")
    return data
