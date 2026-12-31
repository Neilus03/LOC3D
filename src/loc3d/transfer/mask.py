"""Overlapping object masks, geometry-only segments and train-scene BN calibration."""

import hashlib
import json
from contextlib import contextmanager

import numpy as np
import torch
from scipy.sparse import coo_matrix
from torch.utils.data import DataLoader

from loc3d.metrics.official_instance_ap import evaluate_official_instance_ap, merge_ap_record_sets
from loc3d.tasks.mask3d.config import set_seed
from loc3d.tasks.mask3d.data.aligned_augmentation import augment_points_mask3d_scannet_rgbn6_aligned
from loc3d.tasks.mask3d.data.segment_targets import SegmentInstanceTargets
from loc3d.tasks.mask3d.factory import build_model
from loc3d.tasks.mask3d.losses.mask3d_segment_loss import Mask3DSegmentSetCriterion
from loc3d.tasks.mask3d.scheduler import build_onecycle_scheduler

from .episodes import raw_tile
from .indoor import matrix, quantize
from .io import checked_npz, require
from .mask_score import make_records


def build(config, litept, backbone, frozen, device, *, dataset):
    # Table 4 seeded the whole model once. Table 14 seeded a common decoder
    # separately so both backbones shared its initial attention weights.
    paired = dataset == "kitti360"
    if config["model"].get("backbone_name") in ("segment3d", "utonia"):
        config["initialization"]["freeze_backbone"] = frozen
        return build_model(config, device, paired_decoder=paired)[0]
    config["model"].update(litept_root=str(litept), mask_readout="dec0_3")
    config["initialization"].update(
        backbone_source="structured3d" if backbone else "scratch",
        backbone_checkpoint=str(backbone) if backbone else None,
        freeze_backbone=frozen,
    )
    return build_model(config, device, paired_decoder=paired)[0]


def tile(root, row):
    xyz, rgb, normal, labels = raw_tile(root, row)
    ids, sizes = np.unique(labels[labels > 0], return_counts=True)
    objects = [dict(gt_id=int(i), points=int(n)) for i, n in zip(ids, sizes, strict=True)]
    require(len(objects) == row["objects"] and np.all(sizes >= 100), "Invalid tile targets")
    return xyz, rgb, normal, labels, objects


class Scenes:
    """One scene per optimizer step. Slice a fixed tile permutation outdoors."""

    def __init__(self, root, rows, outdoor):
        self.root, self.rows, self.outdoor = root, rows, outdoor
        self.order = np.random.default_rng(42).permutation(len(rows))
        self.epoch = 0

    def __len__(self):
        return min(1200, len(self.rows)) if self.outdoor else len(self.rows)

    def __getitem__(self, index):
        if self.outdoor:
            index = self.order[(self.epoch * len(self) + index) % len(self.rows)]
            xyz, rgb, normal, labels, objects = tile(self.root, self.rows[index])
            masks = np.asarray([labels == obj["gt_id"] for obj in objects])
            supervised = labels >= 0
        else:
            row = self.rows[index]
            a = checked_npz(self.root / row["path"], row["sha256"])
            xyz = a["xyz"]
            rgb, normal = np.split(a["features"], 2, axis=1)
            masks = matrix(a).T.toarray() > 0
            objects = row["objects"]
            supervised = np.ones(len(xyz), dtype=bool)
        xyz, rgb, normal = augment_points_mask3d_scannet_rgbn6_aligned(
            xyz, rgb, use_colors=True, normals=normal
        )
        return xyz.astype("f"), np.column_stack((rgb, normal)).astype("f"), masks, supervised, objects


def regrid(xyz, masks, supervised, objects):
    """Union the memberships of all points in each augmented 5 cm cell."""
    grid = torch.floor(xyz / 0.05).long()
    cells, inverse = torch.unique(grid, dim=0, sorted=True, return_inverse=True)
    masks = masks.to(xyz.device, dtype=torch.int32)
    target = torch.zeros((len(objects), len(cells)), device=xyz.device, dtype=torch.int32)
    if len(objects):
        target.scatter_reduce_(1, inverse.expand(len(objects), -1), masks, reduce="amax")
    ids = torch.unique(inverse[supervised.to(xyz.device)], sorted=True)
    pooled = target[:, ids].bool()
    require(bool(pooled.any(1).all()), "Object lost in voxelization")
    return SegmentInstanceTargets(
        segment_ids=ids,
        point_to_segment=inverse,
        instance_ids=np.asarray([o["gt_id"] for o in objects], dtype=np.int64),
        instance_sizes=np.asarray([o["points"] for o in objects], dtype=np.int64),
        num_instances=len(objects),
        gt_masks=pooled,
    )


def single(batch):
    return batch[0]


def training(root, rows, model, dataset, epochs, workers):
    scenes = Scenes(root, rows, dataset == "kitti360")
    loader = DataLoader(scenes, batch_size=1, shuffle=True, num_workers=workers, collate_fn=single)
    params = model.parameter_groups(backbone_lr=1e-4, decoder_lr=1e-4)
    optimizer = torch.optim.AdamW(params, weight_decay=0.01)
    scheduler, _ = build_onecycle_scheduler(
        optimizer, max_epochs=epochs, num_batches=len(loader), gradient_accumulation_steps=1
    )
    return loader, optimizer, scheduler


def criterion(device):
    return Mask3DSegmentSetCriterion(num_classes=2, include_auxiliary=True).to(device)


def restrict_logits(prediction, ids):
    # Preserve the geometry used in attention. Apply ignores only at the loss.
    out = {**prediction, "segment_mask_logits": prediction["segment_mask_logits"].index_select(1, ids)}
    if "segment_ids" in prediction:
        out["segment_ids"] = prediction["segment_ids"].index_select(0, ids)
    if "aux_outputs" in prediction:
        out["aux_outputs"] = [restrict_logits(layer, ids) for layer in prediction["aux_outputs"]]
    return out


def train_batch(model, optimizer, batch, loss_fn, device):
    optimizer.zero_grad(set_to_none=True)
    xyz, feat, masks, supervised, objects = batch
    xyz = torch.as_tensor(xyz, device=device)
    target = regrid(xyz, torch.as_tensor(masks), torch.as_tensor(supervised), objects)
    pred = model(xyz, torch.as_tensor(feat, device=device), target.point_to_segment)[0]
    if not supervised.all():
        pred = restrict_logits(pred, target.segment_ids)
    loss = loss_fn([pred], [target])["loss_total"]
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite Mask3D loss")
    loss.backward()
    optimizer.step()
    return float(loss.detach())


@contextmanager
def evaluation_mode(model, layers=()):
    """Disable serialization shuffling for evaluation and optional BN calibration."""
    model.eval()
    orders = [(m, m.shuffle_orders) for m in model.backbone.modules() if hasattr(m, "shuffle_orders")]
    momentum = [(m, m.momentum) for m in layers]
    try:
        for m, _ in orders:
            m.shuffle_orders = False
        for m, _ in momentum:
            m.reset_running_stats()
            m.momentum = None
            m.train()
        yield
    finally:
        for m, old in momentum:
            m.momentum = old
        for m, old in orders:
            m.shuffle_orders = old
        model.eval()


@torch.no_grad()
def recalibrate(model, root, rows, device):
    """Give each unaugmented training scene equal weight. Never use validation data."""
    bn = [m for m in model.backbone.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    require(len(bn) > 0 and len(rows) > 0, "Expected tracked backbone BN and training scenes")
    with evaluation_mode(model, bn):
        for row in rows:
            data = checked_npz(root / row["path"], row["sha256"])
            model.backbone(
                torch.as_tensor(data["xyz"], device=device),
                torch.as_tensor(data["features"], device=device),
            )
    require(all(layer.num_batches_tracked.item() == len(rows) for layer in bn), "Incomplete calibration")


def targets(labels, objects, inverse, nvox):
    """Retain integer point counts for mixed foreground/background voxels."""
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse, minlength=nvox)
    ignored = np.bincount(inverse[labels < 0], minlength=nvox)
    foreground = labels > 0
    cols = np.searchsorted([o["gt_id"] for o in objects], labels[foreground])
    gt = coo_matrix(
        (np.ones(cols.size, dtype=np.int32), (inverse[foreground], cols)), shape=(nvox, len(objects))
    ).tocsr()
    if not np.array_equal(np.asarray(gt.sum(axis=0)).ravel(), [o["points"] for o in objects]):
        raise ValueError("Ground-truth membership lost during voxelization")
    return counts, ignored, gt


def scene_seed(dataset, scene):
    raw = json.dumps(
        ["mask3d_transfer_per_scene_v1", 42, dataset, scene], separators=(",", ":")
    ).encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def validation_data(root, row, dataset, device):
    if dataset == "kitti360":
        xyz, rgb, normal, labels, objects = tile(root, row)
        first, inverse = quantize(xyz, device)
        counts, ignored, gt = targets(labels, objects, inverse, len(first))
        return xyz[first], np.column_stack((rgb[first], normal[first])), counts, ignored, gt, objects
    a = checked_npz(root / row["path"], row["sha256"])
    return a["xyz"], a["features"], a["counts"], a["ignored_counts"], matrix(a), row["objects"]


def scores(records):
    # Preserve empty tiles. Their false positives affect global AP.
    summary = evaluate_official_instance_ap(merge_ap_record_sets(records))
    return dict(
        scenes=len(records),
        objects=summary["total_gt_instances"],
        metrics={k: 100 * summary[k] for k in ("AP", "AP50", "AP25")},
    )


@torch.inference_mode()
def evaluate(root, rows, model, dataset, device):
    # LitePT shuffles independently of model.training after joint training.
    with evaluation_mode(model):
        return _score_scenes(root, rows, model, dataset, device)


def _score_scenes(root, rows, model, dataset, device):
    records = []
    for row in rows:
        scene = row["scene"].split("/")[-1]
        xyz, feat, counts, ignored, gt, objects = validation_data(root, row, dataset, device)
        set_seed(scene_seed(dataset, scene))
        pred = model(
            torch.as_tensor(xyz, device=device),
            torch.as_tensor(feat, device=device),
            torch.arange(len(xyz), device=device),
        )[0]
        record = make_records(
            scene, pred["mask_logits"].cpu(), pred["object_logits"].cpu(), counts, ignored, gt, objects
        )
        records.append(record)
        del pred
        if len(records) % 100 == 0:
            print("Evaluated", len(records), len(rows), flush=True)
    return scores(records), records
