"""Sparse AGILE3D supervision for Tables 2 and 6. Unknown voxels never supply clicks or loss."""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from loc3d.evaluation.agile3d_decoder import click_loss_weights

from . import engine as base


def voxel_labels(point_to_voxel, vertex_indices, instance_ids, semantic_ids, num_voxels):
    """Coalesce selected annotations; a conflict makes the voxel unknown."""
    if point_to_voxel.ndim != 1 or vertex_indices.ndim != 1:
        raise ValueError("point and selected-vertex maps must be one dimensional")
    if not (len(vertex_indices) == len(instance_ids) == len(semantic_ids)):
        raise ValueError("unaligned sparse annotations")
    if len(vertex_indices) and (vertex_indices.min() < 0 or vertex_indices.max() >= len(point_to_voxel)):
        raise ValueError("annotation vertex out of bounds")
    if len(point_to_voxel) and (point_to_voxel.min() < 0 or point_to_voxel.max() >= num_voxels):
        raise ValueError("voxel inverse map out of bounds")
    selected_voxels = point_to_voxel[vertex_indices.long()]
    result = torch.full((num_voxels,), -1, dtype=torch.long, device=point_to_voxel.device)
    valid = (instance_ids >= 0) & (semantic_ids >= 0)
    for v in selected_voxels[valid].unique():
        at = valid & (selected_voxels == v)
        pairs = torch.stack((instance_ids[at], semantic_ids[at]), dim=1).unique(dim=0)
        if len(pairs) == 1:
            result[v] = pairs[0, 0]
    return result


def make_episode(observed, *, generator=None, max_objects=10):
    """Draw objects only from observed voxels; preserve unknown as -1.

    Known but unselected instances are episode background. None indicates a
    scene without an observed foreground and must not cause an optimizer step.
    """
    if observed.ndim != 1 or max_objects < 1:
        raise ValueError("invalid observation vector or maximum objects")
    instances = observed[observed > 0].unique(sorted=True)
    if not len(instances):
        return None
    count = int(torch.randint(1, min(max_objects, len(instances)) + 1, (), generator=generator))
    order = torch.randperm(len(instances), generator=generator)[:count].to(instances.device)
    selected = instances[order]
    target = torch.full_like(observed, -1)
    target[observed >= 0] = 0
    for label, identity in enumerate(selected, start=1):
        target[observed == identity] = label
    return target


def initial_clicks(target, *, generator=None):
    """Supply one observed click for each selected instance."""
    clicks = {"0": []}
    times = {"0": []}
    identities = target[target > 0].unique(sorted=True)
    for t, identity in enumerate(identities):
        candidates = torch.where(target == identity)[0]
        pick = int(torch.randint(len(candidates), (), generator=generator))
        key = str(int(identity))
        clicks[key] = [int(candidates[pick])]
        times[key] = [t]
    return clicks, times


def correction_click(target, prediction, clicks, *, generator=None):
    """Sample one observed error; already clicked points are excluded."""
    if target.shape != prediction.shape:
        raise ValueError("target and prediction shape mismatch")
    errors = (target >= 0) & (prediction != target)
    for indices in clicks.values():
        if indices:
            errors[torch.as_tensor(indices, device=target.device)] = False
    candidates = torch.where(errors)[0]
    if not len(candidates):
        return None
    pick = int(torch.randint(len(candidates), (), generator=generator))
    index = int(candidates[pick])
    return str(int(target[index])), index


def sparse_loss(outputs, target, weights, *, bce_weight=1.0, dice_weight=2.0, details=False):
    """Dense decoder predictions are scored only at observed voxels."""
    observed = target >= 0
    if not observed.any():
        raise ValueError("cannot score a scene without observations")
    truth, w = target[observed].long(), weights[observed]
    predictions = [outputs["pred_masks"]] + [v["pred_masks"] for v in outputs.get("aux_outputs", [])]
    total = predictions[0].new_zeros(())
    main_ce = main_dice = None
    for index, output in enumerate(predictions):
        logits = output[observed]
        ce = (F.cross_entropy(logits, truth, reduction="none") * w).mean()
        p = logits.softmax(dim=1)
        hot = F.one_hot(truth, num_classes=logits.shape[1]).to(p.dtype)
        numerator = 2 * p * hot
        denominator = p + hot
        dice = (
            torch.where(
                numerator > 1e-6, 1 - (numerator + 1e-6) / (denominator + 1e-6), numerator * 0
            ).mean(dim=1)
            * w
        ).mean()
        if index == 0:
            main_ce, main_dice = ce, dice
        total = total + bce_weight * ce + dice_weight * dice
    return (total, main_ce, main_dice) if details else total


class SparseDataset(Dataset):
    """Open only geometry and the fixed selected-vertex annotations."""

    def __init__(self, root, scene_ids, budget, quantize, voxel_size=0.05, file_hashes=None):
        self.root = Path(root)
        self.scene_ids = list(scene_ids)
        self.budget = int(budget)
        self.quantize = quantize
        self.voxel_size = float(voxel_size)
        self.file_hashes = file_hashes
        if self.budget not in (20, 50, 100, 200) or len(set(self.scene_ids)) != len(self.scene_ids):
            raise ValueError("invalid budget or duplicate scene IDs")
        if not self.scene_ids or self.voxel_size != 0.05:
            raise ValueError("invalid scene set or voxel size")

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, index):
        scene = self.scene_ids[index]
        if self.file_hashes is not None:
            for relative in (f"geometry/{scene}.npz", f"train_annotations/{self.budget}/{scene}.npz"):
                expected = self.file_hashes.get("data/" + relative, {}).get("sha256")
                if not expected:
                    raise ValueError("scene absent from sparse data manifest")
                with (self.root / relative).open("rb") as handle:
                    actual = hashlib.sha256(handle.read()).hexdigest()
                if actual != expected:
                    raise ValueError("sparse geometry or annotation content changed")
        with np.load(self.root / "geometry" / f"{scene}.npz", allow_pickle=False) as data:
            if set(data.files) != {"points", "colors", "normals"}:
                raise ValueError("training geometry archive has unexpected fields")
            points, colors, normals = (data[k].copy() for k in ("points", "colors", "normals"))
        n = len(points)
        if not n or any(
            x.shape != (n, 3) or not np.isfinite(x).all() for x in (points, colors, normals)
        ):
            raise ValueError("invalid geometry")
        with np.load(
            self.root / "train_annotations" / str(self.budget) / f"{scene}.npz", allow_pickle=False
        ) as data:
            if set(data.files) != {"vertex_indices", "instance_ids", "semantic_ids"}:
                raise ValueError("training annotations have unexpected fields")
            vertices, identities, semantics = (
                data[k].copy() for k in ("vertex_indices", "instance_ids", "semantic_ids")
            )
        if any(
            x.shape != (self.budget,) or x.dtype.kind not in "iu"
            for x in (vertices, identities, semantics)
        ):
            raise ValueError("invalid annotation shape or type")
        if np.any(vertices < 0) or np.any(vertices >= n):
            raise ValueError("annotation outside original vertex domain")
        if np.any((identities == -1) != (semantics == -1)) or np.any(identities < -1):
            raise ValueError("invalid annotation identities")
        # AGILE3D's geometry-only transform: axis flips and continuous yaw.
        # Normals receive the identical rotation/reflection. No labels are used.
        points -= points.min(axis=0)
        for axis in (0, 1):
            if np.random.random() > 0.5:
                points[:, axis] *= -1
                normals[:, axis] *= -1
        angle = np.random.choice([0, np.pi / 2, np.pi, 3 * np.pi / 2])
        angle += (np.random.random() * 2 * np.pi) - np.pi
        c, sn = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]], dtype=np.float32)
        points = points @ rot.T
        normals = normals @ rot.T
        coords, unique, inverse = self.quantize(
            coordinates=points, quantization_size=self.voxel_size, return_index=True, return_inverse=True
        )
        labels = voxel_labels(
            torch.from_numpy(inverse.reshape(-1)),
            torch.from_numpy(vertices),
            torch.from_numpy(identities),
            torch.from_numpy(semantics),
            len(coords),
        ).numpy()
        features = np.concatenate((colors[unique], normals[unique]), axis=1).astype(np.float32)
        # Labels in the original-vertex domain are all unknown; train code has
        # no access to dense ground truth via the unused labels_full field.
        labels_full = np.full(n, -1, dtype=np.int64)
        return (
            coords,
            points[unique],
            features,
            labels,
            labels_full,
            inverse,
            {},
            scene,
            int(np.unique(labels[labels > 0]).size),
        )


def train_batch(model, optimizer, batch, config, official, device):
    """Train on observations, with zero update for an entirely empty batch."""
    del official
    data = base.unpack_batch(batch, device)
    episodes = [make_episode(labels) for labels in data["labels"]]
    if all(target is None for target in episodes):
        return {
            "loss": 0.0,
            "loss_bce": 0.0,
            "loss_dice": 0.0,
            "grad_norm": 0.0,
            "scenes": len(episodes),
            "tokens": 0,
            "observed_scenes": 0,
            "optimizer_step": 0,
        }
    tokens, xyz = model.encode_batch(
        data["grid_coord"], data["raw_coords"], data["features"], data["point_offsets"]
    )
    if len(tokens) != len(episodes) or any(len(t) != len(y) for t, y in zip(tokens, data["labels"])):
        raise RuntimeError("encoder tokens no longer match observed voxel order")
    ends = data["point_offsets"].detach().cpu().tolist()
    starts = [0] + ends[:-1]
    for token_xyz, start, end in zip(xyz, starts, ends):
        if not torch.allclose(token_xyz, data["raw_coords"][start:end], atol=1e-5, rtol=0):
            raise RuntimeError("encoder reordered voxel coordinates; sparse labels cannot be aligned")
    all_clicks = [initial_clicks(t) if t is not None else None for t in episodes]
    model.eval()
    with torch.no_grad():
        for _ in range(random.randint(0, 19)):
            for i, target in enumerate(episodes):
                if target is None:
                    continue
                clicks, times = all_clicks[i]
                pred = model.decode(tokens[i], xyz[i], clicks, times)["pred_masks"].argmax(dim=1)
                result = correction_click(target, pred, clicks)
                if result is not None:
                    key, index = result
                    times[key].append(sum(map(len, clicks.values())))
                    clicks[key].append(index)
    model.train()
    losses, ces, dices = [], [], []
    for features, positions, target, pair in zip(tokens, xyz, episodes, all_clicks):
        if target is None:
            continue
        clicks, times = pair
        output = model.decode(features, positions, clicks, times)
        weights = click_loss_weights(
            positions,
            clicks,
            alpha=float(config["loss"]["alpha"]),
            beta=float(config["loss"]["beta"]),
            radius=float(config["loss"]["radius"]),
        )
        loss, ce, dice = sparse_loss(
            output,
            target,
            weights,
            bce_weight=float(config["loss"]["bce_weight"]),
            dice_weight=float(config["loss"]["dice_weight"]),
            details=True,
        )
        losses.append(loss)
        ces.append(ce)
        dices.append(dice)
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite sparse training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(config["optimizer"]["clip_norm"]), error_if_nonfinite=True
    )
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "loss_bce": float(torch.stack(ces).mean().detach()),
        "loss_dice": float(torch.stack(dices).mean().detach()),
        "grad_norm": float(grad),
        "scenes": len(episodes),
        "tokens": sum(len(t) for t in tokens),
        "observed_scenes": len(losses),
        "optimizer_step": 1,
    }
