"""Input contract for comparing native token descriptors on the same original points."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from loc3d.retrieval.encoder import encode_scene, load_encoder
from loc3d.runtime.records import file_sha256


def arguments(parser, *, controls=False):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--weights", type=Path, help="LOC3D encoder safetensors, including custom exports"
    )
    source.add_argument("--features", type=Path, help="External native features, <scene>.npz")
    from .comparisons import DIGESTS

    source.add_argument(
        "--comparison", choices=tuple(DIGESTS), help="Extract a paper comparison encoder online"
    )
    if controls:
        source.add_argument("--controls", action="store_true", help="Evaluate only XYZ and RGB on CPU")
    parser.add_argument("--device", default="cuda")


def load_external(path, xyz):
    """XYZ is kept in raw vertex order even when the model changes grid or permutes rows."""
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(xyz, f["xyz"]):
            raise ValueError(f"{path}: original vertex coordinates/order differ")
        model_id = f["model_id"].item()
        feats = f["features"]
        inverse = f["inverse"]
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Expected a non-empty model_id string identifying the checkpoint")
    if (
        feats.ndim != 2
        or not all(feats.shape)
        or feats.dtype.kind != "f"
        or not np.isfinite(feats).all()
    ):
        raise ValueError("Expected finite floating features [tokens, channels]")
    if (
        inverse.shape != (len(xyz),)
        or inverse.dtype.kind not in "iu"
        or inverse.min() < 0
        or inverse.max() >= len(feats)
    ):
        raise ValueError("Expected one valid token index per original vertex")
    return model_id, feats.astype(np.float32, copy=False), inverse.astype(np.int64, copy=False)


class FeatureSource:
    def __init__(self, args):
        self.device = args.device
        self.features = args.features
        self.weights = args.weights
        self.checkpoint = file_sha256(self.weights) if self.weights else None
        self.comparison = getattr(args, "comparison", None)
        if self.comparison:
            from .comparisons import assets

            self.settings, self.checkpoint = assets(self.comparison)
        self.pointins_dataset = (
            args.dataset
            if self.comparison == "pointins" and getattr(args, "probe", None) == "retrieval"
            else None
        )
        self.model = None
        self.signature = None

    def digest(self, name):
        return self.checkpoint or file_sha256(self.features / (name + ".npz"))

    def observe(self, signature):
        if self.signature is not None and self.signature != signature:
            raise ValueError("Inconsistent model or descriptor width across scenes")
        self.signature = signature

    def extract(self, name, xyz, rgb, normals, scene_id, *, normalize_normals=True):
        if self.features is not None:
            identity, features, inverse = load_external(self.features / (name + ".npz"), xyz)
        else:
            if self.model is None:
                if self.pointins_dataset:
                    from .comparisons import pointins_retrieval

                    self.model, self.orders = pointins_retrieval(
                        self.settings, self.device, self.pointins_dataset
                    )
                    self.transform = None
                elif self.comparison:
                    from .comparisons import load

                    self.model, self.transform = load(self.comparison, self.settings, self.device)
                else:
                    self.model = load_encoder(self.weights, device=self.device, allow_custom=True)
                self.buffers = [b.clone() for b in self.model.buffers()]
            if self.comparison:
                from .comparisons import extract

                features, inverse = extract(
                    self.comparison,
                    self.model,
                    self.transform,
                    xyz,
                    rgb,
                    normals,
                    scene_id,
                    normalize_normals,
                    rng=self.orders[name] if self.pointins_dataset else None,
                )
            else:
                features, inverse = encode_scene(
                    self.model, xyz, rgb, normals, scene_id=scene_id, normalize_normals=normalize_normals
                )
            if any(
                not torch.equal(a, b) for a, b in zip(self.buffers, self.model.buffers(), strict=True)
            ):
                raise RuntimeError("Encoder buffers changed during frozen inference")
            identity = (self.comparison or "loc3d") + ":" + self.checkpoint
        self.observe([identity, features.shape[1]])
        return features, inverse
