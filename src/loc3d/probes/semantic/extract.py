"""Original-vertex Mask3D supports and independent frozen-encoder descriptors."""

from __future__ import annotations

import hashlib
from dataclasses import asdict

import numpy as np
import torch

from loc3d.evaluation.backbone_batchnorm import current_batch_without_updates
from loc3d.inference.api import litept_root
from loc3d.inference.backends import ModelRunner
from loc3d.registry import for_mode, verify
from loc3d.retrieval.encoder import load_encoder
from loc3d.runtime.config import preset
from loc3d.tasks.mask3d.config import set_seed
from loc3d.tasks.mask3d.data.scannet_gt_cache import load_cached_scannet_gt

from . import readout
from .encoder import WIDTHS, capture, gather


def load_models(encoder, mask3d):
    set_seed(42)
    spec = for_mode("instances")
    entry = asdict(spec)
    entry.update(
        checkpoint=verify(mask3d, spec),
        config=preset(spec.config),
        config_overrides={"model": {"litept_root": str(litept_root())}},
    )
    model = ModelRunner(entry).model
    frozen = load_encoder(verify(encoder, for_mode("features")), grid_size=0.05)
    return model, frozen


def pool(features, masks):
    rows = []
    for mask in masks:
        selected = features[torch.as_tensor(mask, device=features.device)]
        rows.append(torch.cat((selected.mean(0), selected.amax(0))))
    if not rows:
        return np.empty((0, 2 * sum(WIDTHS)), np.float32)
    return torch.stack(rows).cpu().numpy()


@torch.inference_mode()
def extract(name, scans, cache, model, frozen, validation):
    points, rgb, normals = [
        np.load(scans / name / (key + ".npy"), allow_pickle=False)
        for key in ("points", "colors", "normals")
    ]
    if points.shape != rgb.shape or points.shape != normals.shape or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("Use the prepared Mask3D geometry with unit-range RGB")
    instances, segments, classes = load_cached_scannet_gt(cache, name, expected_num_points=len(points))
    xyz = torch.as_tensor(points, dtype=torch.float32, device="cuda")
    inputs = torch.as_tensor(np.column_stack((rgb, normals)), dtype=torch.float32, device="cuda")
    seed = int.from_bytes(hashlib.sha256(f"20261015:{name}".encode()).digest()[:4], "big")
    set_seed(seed)
    with current_batch_without_updates(model.backbone):
        output = model(xyz, inputs, torch.as_tensor(segments, device="cuda"))[0]
        queries, pred, quality = readout.predictions(
            output["mask_logits"].cpu().numpy(), output["object_logits"].cpu().numpy()
        )
    del output
    gt_ids, gt, labels = readout.ground_truth(instances, classes)
    set_seed(seed)
    with current_batch_without_updates(frozen), capture(frozen) as stages:
        result = frozen(xyz, inputs)
        features = gather(stages, result.inverse_map.long())
    rows = dict(
        pred_ids=queries,
        pred_masks=np.packbits(pred, axis=1, bitorder="little"),
        pred_3d=pool(features, pred),
        quality=quality,
        xyz=points,
    )
    if validation:
        rows.update(
            gt_ids=gt_ids, gt_masks=np.packbits(gt, axis=1, bitorder="little"), gt_3d=pool(features, gt)
        )
    else:
        rows["labels"] = readout.assign(pred, gt, labels)
    return rows


def masks(row, key):
    return np.unpackbits(row[key + "_masks"], axis=1, count=len(row["xyz"]), bitorder="little").astype(
        bool
    )
