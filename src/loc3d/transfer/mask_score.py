#!/usr/bin/env python3
"""Compact, voxel-count weighted equivalent of raw-point Mask3D CA-AP records."""

from __future__ import annotations

import numpy as np
import torch


def make_records(scene, logits, object_logits, counts, ignored_counts, gt, objects, min_points=100):
    logits = torch.as_tensor(logits, dtype=torch.float32, device="cpu")
    object_logits = torch.as_tensor(object_logits, dtype=torch.float32, device="cpu")
    counts = np.asarray(counts, dtype=np.int64)
    ignored_counts = np.asarray(ignored_counts, dtype=np.int64)
    if logits.ndim != 2 or logits.shape[1] != len(counts) or object_logits.shape != (len(logits), 2):
        raise ValueError("prediction shapes")
    if gt.shape != (len(counts), len(objects)) or ignored_counts.shape != counts.shape:
        raise ValueError("target shapes")
    if not torch.isfinite(logits).all() or not torch.isfinite(object_logits).all():
        raise ValueError("nonfinite model output")
    pos = logits > 0
    weights = torch.from_numpy(counts.astype(np.float32))
    sizes = (pos.to(torch.float32) * weights).sum(1)
    quality = (torch.sigmoid(logits) * pos * weights).sum(1) / (sizes + 1e-6)
    scores = (object_logits.softmax(-1)[:, :-1].max(1).values * quality).numpy().astype(np.float64)
    masks = pos.numpy()
    qidx = np.argsort(-scores, kind="stable")[:100]
    masks = masks[qidx]
    scores = scores[qidx]
    # Integer arithmetic preserves exact original-point mask and intersection sizes.
    masks_int = masks.astype(np.int32)
    sizes_np = masks_int @ counts.astype(np.int32)
    ignored_np = masks_int @ ignored_counts.astype(np.int32)
    inter = gt.T.dot(masks_int.T)
    if inter.shape != (len(objects), len(masks)):
        raise ValueError("intersection shape")
    out_gt = [
        {
            "scene_id": str(scene),
            "gt_id": int(o["gt_id"]),
            "class_id": "object",
            "size": int(o["points"]),
            "granularity": None,
        }
        for o in objects
    ]
    predictions = []
    for pred_idx, query_index in enumerate(qidx):
        size = int(sizes_np[pred_idx])
        if size < int(min_points) or size <= 0:
            continue
        cand = []
        ious = []
        for gi, o in enumerate(objects):
            overlap = int(inter[gi, pred_idx])
            if overlap <= 0:
                continue
            union = size + int(o["points"]) - overlap
            if union <= 0:
                raise ValueError("invalid union")
            cand.append(int(o["gt_id"]))
            ious.append(float(overlap / union))
        predictions.append(
            {
                "scene_id": str(scene),
                "pred_id": pred_idx,
                "score": float(scores[pred_idx]),
                "oracle_score": max(ious, default=0.0),
                "pred_size": size,
                "query_id": int(query_index),
                "granularity": None,
                "class_id": "object",
                "candidate_gt_ids": cand,
                "candidate_ious": ious,
                "ignore_fraction": float(ignored_np[pred_idx] / size),
            }
        )
    return {
        "predictions": predictions,
        "ground_truths": out_gt,
        "num_predictions": len(predictions),
        "total_gt_instances": len(out_gt),
        "granularity": None,
        "min_valid_gt_points": int(min_points),
        "min_valid_pred_points": int(min_points),
    }
