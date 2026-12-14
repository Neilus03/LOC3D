"""Point-aligned public inference API."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path

import numpy as np

from loc3d.registry import for_mode, download
from loc3d.runtime.config import preset
from .scene import Scene, load_scene


def litept_root() -> Path:
    default = Path(sys.prefix) / "share/loc3d/LitePT"
    root = Path(os.getenv("LOC3D_LITEPT_ROOT", default)).expanduser().resolve()
    if not (root / "litept/model.py").is_file():
        raise FileNotFoundError("Run bash scripts/install.sh or set LOC3D_LITEPT_ROOT to patched LitePT")
    return root


def room() -> Scene:
    return load_scene(files("loc3d.resources").joinpath("room.npz").read_bytes(), filename="room.npz")


def room_clicks() -> list[dict]:
    return json.loads(files("loc3d.resources").joinpath("clicks.json").read_text())


def project(tokens: np.ndarray) -> np.ndarray:
    """Map the first three principal axes to display RGB with stable signs."""
    x = tokens.astype(np.float64) - tokens.mean(axis=0, dtype=np.float64)
    axes = np.linalg.eigh(x.T @ x)[1][:, -1:-4:-1]
    axes *= np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(3)])
    z = x @ axes
    lo, hi = np.percentile(z, [2, 98], axis=0)
    return np.rint(255 * np.clip((z - lo) / np.maximum(hi - lo, 1e-8), 0, 1)).astype('u1')


def cosine(tokens: np.ndarray, inverse: np.ndarray, point: int) -> np.ndarray:
    """Cosine between one original point and every point, in input order."""
    if not 0 <= point < len(inverse):
        raise ValueError("Query point is outside the scene")
    unit = tokens / np.maximum(np.linalg.norm(tokens, axis=1, keepdims=True), 1e-8)
    return (unit @ unit[inverse[point]]).clip(-1, 1)[inverse]


def encode(scene: Scene, *, grid_size: float = .02, device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Return native [V,72] descriptors and [N] indices into the descriptor array."""
    from loc3d.retrieval.encoder import load_encoder, encode_scene
    import torch
    from loc3d.evaluation.features import configure_attention_backend
    weights = download(for_mode("features").id)
    if torch.device(device).type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("The feature demo needs a visible CUDA device")
        configure_attention_backend(torch.device(device), "auto")
    model = load_encoder(weights, device=device, grid_size=grid_size, litept_root=litept_root())
    return encode_scene(model, scene.points, scene.colors, scene.normals, scene_id=scene.name)


class Session:
    """Cache one model and scene at a time. A new selection reuses scene features."""

    def __init__(self, scene: Scene, mode: str, grid_size: float = .05):
        if scene.normals is None:
            raise ValueError("This model requires oriented unit normals")
        self.scene, self.model = scene, for_mode(mode)
        if mode == "features":
            tokens, inverse = encode(scene, grid_size=grid_size)
            self.features = dict(tokens=tokens, inverse=inverse, pca=project(tokens)[inverse])
            self.provenance = dict(model_id=self.model.id, sha256=self.model.sha256, grid_m=grid_size)
        else:
            from .backends import ModelRunner
            entry = asdict(self.model)
            entry.update(checkpoint=download(self.model.id), config=preset(self.model.config),
                         config_overrides={"model": {"litept_root": str(litept_root())}})
            self.runner = ModelRunner(entry)

    def predict(self, clicks=None, threshold=.5) -> dict:
        clicks = clicks or []
        if self.model.mode != "features":
            return self.runner.predict(self.scene, clicks, score_threshold=threshold)
        result = dict(self.features, provenance=self.provenance)
        if clicks:
            index = clicks[-1]["point_index"]
            result["similarity"] = cosine(result["tokens"], result["inverse"], index)
        return result


def save_result(path, result, scene, clicks):
    """Store arrays plus UTF-8 JSON strings. Reading never requires pickle."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Expected an .npz output path")
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {k: v for k, v in result.items() if k != "provenance"}
    meta = dict(result["provenance"], scene_sha256=scene.sha256, clicks=clicks)
    with path.open("xb") as file:
        np.savez_compressed(file, **values, metadata=json.dumps(meta, sort_keys=True))
