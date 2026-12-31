"""Native, full-scene LOC3D encoder used by the feature demo and retrieval."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


def load_encoder(weights, device="cuda", grid_size=0.02, litept_root=None, *, allow_custom=False):
    """Load the released encoder or, by explicit opt-in, a locally trained encoder."""
    from safetensors import safe_open
    from loc3d.models.litept_wrapper import LitePTBackbone

    if not np.isfinite(grid_size) or grid_size <= 0:
        raise ValueError("grid_size must be positive and finite")
    with safe_open(str(weights), framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        released = meta.get("model_id") == "loc3d-encoder-e150" and meta.get("epoch") == "150"
        epoch = meta.get("epoch", "")
        custom = allow_custom and "model_id" not in meta and epoch.isdecimal() and int(epoch) > 0
        if meta.get("format") != "pt" or meta.get("task") != "encoder" or not (released or custom):
            raise ValueError("Expected loc3d-encoder-e150 safetensors")
        state = {key: file.get_tensor(key) for key in file.keys()}
    from loc3d.inference.api import litept_root as installed_litept
    source = litept_root or installed_litept()
    model = LitePTBackbone(
        litept_root=str(Path(source).expanduser().resolve()),
        in_channels=6, litept_variant="litept_s_star", grid_size=grid_size,
        voxel_reduce="representative", representative_sampling="first",
        cache_training_voxelization=False,
    )
    expected = model.state_dict()
    if state.keys() != expected.keys() or any(
        t.dtype != expected[k].dtype or t.shape != expected[k].shape or not torch.isfinite(t).all()
        for k, t in state.items()
    ):
        raise ValueError("Incorrect encoder keys, shapes, dtypes or non-finite values")
    model.load_state_dict(state, strict=True)
    return model.requires_grad_(False).eval().to(device)


def center_points(points):
    """Pointcept CenterShift with the ground at the lowest scene elevation."""
    xyz = np.asarray(points, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Expected nonempty, finite XYZ coordinates shaped [N, 3]")
    lo, hi = xyz.min(0), xyz.max(0)
    return xyz - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]], np.float32)


def scene_inputs(points, colors, normals, *, normalize_normals=True):
    centered = center_points(points)
    rgb = np.asarray(colors, dtype=np.float32)
    normal = np.asarray(normals, dtype=np.float32)
    if rgb.shape != centered.shape or normal.shape != centered.shape:
        raise ValueError("Colors and surface normals must each be aligned [N, 3] arrays")
    if not np.isfinite(normal).all() or not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 255:
        raise ValueError("Expected RGB between 0 and 255 and finite normals")
    if np.issubdtype(np.asarray(colors).dtype, np.floating) and rgb.max() <= 1:
        rgb = rgb * 255
    if normalize_normals:
        normal = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    return centered, np.concatenate((rgb / 255, normal), axis=1)


@torch.inference_mode()
def encode_scene(model, points, colors, normals, scene_id="example", *, normalize_normals=True):
    """Return raw float32 [V,72] features and original point → token indices [N]."""
    if any(m.training for m in model.modules()):
        raise ValueError("Retrieval requires eval mode on all modules")
    xyz, features = scene_inputs(points, colors, normals, normalize_normals=normalize_normals)
    device = next(model.parameters()).device
    # LitePT shuffles serialization orders even during inference. Reuse the
    # same seed for a scene, independent of traversal order and sharding.
    seed = int.from_bytes(hashlib.sha256(("feature-segmentation-input:" + scene_id).encode()).digest()[:4], "big")
    devices = [device.index] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        output = model(torch.from_numpy(xyz).to(device), torch.from_numpy(features).to(device))
    tokens = output.scene_tokens.float().cpu().numpy()
    inverse = output.inverse_map.long().cpu().numpy()
    ids, first = np.unique(inverse, return_index=True)
    if (tokens.shape != (len(ids), 72) or not np.isfinite(tokens).all()
            or inverse.shape != (len(xyz),) or not np.array_equal(ids, np.arange(len(ids)))
            or not np.allclose(output.scene_xyz.cpu().numpy(), xyz[first], rtol=0, atol=1e-5)):
        raise ValueError("Invalid native features or original-point mapping")
    return tokens, inverse
