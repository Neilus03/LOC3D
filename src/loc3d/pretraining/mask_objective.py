"""Mask3D matching/loss on independently valid, overlapping SAM2 targets."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def mask_loss(mask_logits, object_logits, targets, valid):
    q, n = mask_logits.shape
    m = len(targets)
    if (
        object_logits.shape != (q, 2)
        or targets.shape != valid.shape
        or targets.shape != (m, n)
        or targets.dtype != torch.bool
        or valid.dtype != torch.bool
        or not 0 < m <= q
    ):
        raise ValueError("Expected one valid boolean target per matched query")
    with torch.autocast(device_type=mask_logits.device.type, enabled=False):
        x, classes = mask_logits.float(), object_logits.float()
        with torch.no_grad():
            support = valid.float()
            positive = (targets & valid).float()
            negative = support - positive
            counts, pc = support.sum(1), positive.sum(1)
            if not ((pc > 0) & (counts > pc)).all():
                raise ValueError("Each proposal needs positive and negative support")
            bce = (F.softplus(-x) @ positive.T + F.softplus(x) @ negative.T) / counts[None]
            probability = x.sigmoid()
            dice = 1 - (2 * (probability @ positive.T) + 1) / (probability @ support.T + pc[None] + 1)
            cost = 2 * -classes.softmax(-1)[:, :1] + 5 * bce + 2 * dice
            cost_cpu = cost.cpu().numpy()
            if not np.isfinite(cost_cpu).all():
                raise FloatingPointError("Nonfinite Hungarian cost")
            rows, columns = linear_sum_assignment(cost_cpu)
        rows = torch.as_tensor(rows, device=x.device)
        columns = torch.as_tensor(columns, device=x.device)
        class_target = torch.ones(q, dtype=torch.long, device=x.device)
        class_target[rows] = 0
        ce = F.cross_entropy(classes, class_target, weight=classes.new_tensor([1.0, 0.1]))
        pred = x[rows]
        s, y, count = support[columns], positive[columns], counts[columns]
        bce = ((F.binary_cross_entropy_with_logits(pred, y, reduction="none") * s).sum(1) / count).mean()
        prob = pred.sigmoid() * s
        dice = (1 - (2 * (prob * y).sum(1) + 1) / (prob.sum(1) + y.sum(1) + 1)).mean()
        total = 2 * ce + 5 * bce + 2 * dice
        return total, {
            "class": float(ce.detach()),
            "bce": float(bce.detach()),
            "dice": float(dice.detach()),
            "targets": m,
        }


def pure_targets(scene, groups, point_to_voxel):
    """Known support is the originating view's union of ALL projected masks."""
    inverse = point_to_voxel.long()
    voxels = int(inverse.max()) + 1
    sizes = torch.bincount(inverse, minlength=voxels)
    frames = {f.physical_frame_id: f for f in scene.frames("sam2", "train")}
    targets, valid, identity = [], [], []
    for group in groups:
        frame = frames[group.frame_id]
        known = torch.as_tensor(
            np.unique(frame.proposal_point_indices), device=inverse.device, dtype=torch.long
        )
        known_count = torch.bincount(inverse[known], minlength=voxels)
        for index in group.selected_proposal_indices:
            member = frame.proposal_point_indices[
                frame.proposal_offsets[index] : frame.proposal_offsets[index + 1]
            ]
            member = torch.as_tensor(np.unique(member), device=inverse.device, dtype=torch.long)
            count = torch.bincount(inverse[member], minlength=voxels)
            positive = count == sizes
            negative = known_count - count == sizes
            if not positive.any() or not negative.any():
                raise ValueError(
                    f"Sampled target lost pure supervision: {scene.scene_id}/{group.frame_id}/{index}"
                )
            targets.append(positive)
            valid.append(positive | negative)
            identity.append((group.frame_id, int(index)))
    return torch.stack(targets), torch.stack(valid), identity


def prediction_loss(prediction, targets, valid):
    total, metrics = mask_loss(
        prediction["voxel_mask_logits"], prediction["object_logits"], targets, valid
    )
    for auxiliary in prediction["aux_outputs"]:
        loss, _ = mask_loss(auxiliary["voxel_mask_logits"], auxiliary["object_logits"], targets, valid)
        total = total + loss
    return total, dict(metrics, auxiliary_stages=len(prediction["aux_outputs"]))
