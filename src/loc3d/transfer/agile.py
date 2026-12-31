"""Single-object AGILE3D transfer. Training and evaluation never mix scenes."""

import copy
import hashlib
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader

from loc3d.tasks.agile3d import engine as base
from loc3d.tasks.agile3d.model import Agile3DModel
from loc3d.tasks.agile3d.protocol.datasets.InterMultiObj3DSegDataset import collation_fn

from .episodes import Rooms, Tiles, geometry, target_labels
from .io import checked_npz, require


def bounded_distances(coords, region, *, block=2048, match_dense=False):
    """Exact nearest-complement distances without a quadratic allocation."""
    foreground, background = coords[region == 1], coords[region == 0]
    if len(background) == 0:
        return torch.zeros(len(foreground), device=coords.device, dtype=coords.dtype)
    # Choose the cdist kernel from the full problem, including for short last blocks.
    mode = "use_mm_for_euclid_dist"
    if match_dense and max(len(foreground), len(background)) <= 25:
        mode = "donot_use_mm_for_euclid_dist"
    chunks = []
    for targets in foreground.split(block):
        best = torch.full((len(targets),), float("inf"), device=coords.device, dtype=coords.dtype)
        for sources in background.split(block):
            distances = torch.cdist(sources, targets, compute_mode=mode)
            best = torch.minimum(best, distances.min(dim=0).values)
        chunks.append(best)
    return torch.cat(chunks)


def components(outdoor=False, *, zero_shot=None):
    official = base.protocol_functions()
    # Table 12 used the original simulator on S3DIS crops and its memory-bounded
    # reduction on ScanNet++ meshes. Target training uses 2,048-point blocks.
    if zero_shot == "s3dis":
        return official
    distance = bounded_distances
    if zero_shot == "scannetpp":
        distance = partial(bounded_distances, block=4096, match_dense=True)
    original = partial(official["get_simulated_clicks"], distance_fn=distance)

    def simulate(pred, labels, xyz, count, training):
        if outdoor and count == 0 and bool(torch.all(labels == 1)):
            return {"1": [0]}, 1, {"1": [xyz[0]]}, {"1": [0]}
        return original(pred, labels, xyz, count, training=training)

    official["get_simulated_clicks"] = simulate
    return official


def build(config, litept, backbone, dataset, frozen):
    config["evaluation"]["backbone_batchnorm_policy"] = "eval"
    config["model"]["freeze_encoder"] = frozen
    config["encoder_initialization"] = (
        {"kind": "pretrained_checkpoint", "checkpoint": str(backbone)}
        if backbone
        else {"kind": "scratch", "checkpoint": None}
    )
    model = Agile3DModel(config, {"litept_root": litept})
    if dataset == "kitti360":
        # The outdoor comparison re-initializes each encoder's input projection.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model.decoder.input_adapter = torch.nn.Linear(
                model.decoder.feature_dim, model.decoder.hidden_dim
            )
    return model


def training(root, rows, model, dataset, epochs):
    outdoor = dataset == "kitti360"
    samples = Tiles(root, rows) if outdoor else Rooms(root, rows)
    loader = DataLoader(
        samples,
        batch_size=1,
        shuffle=not outdoor,
        num_workers=0,
        collate_fn=collation_fn,
        generator=torch.Generator().manual_seed(42),
    )
    groups = [dict(params=model.decoder.parameters(), lr=1e-4)]
    if not model.frozen_encoder:
        groups.append(dict(params=model.backbone.parameters(), lr=1e-5))
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[2000 if epochs == 2200 else 1000]
    )
    return loader, optimizer, scheduler


def train_batch(model, optimizer, batch, config, official, device):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    unpacked = base.unpack_batch(batch, device)
    tokens, positions = model.encode_batch(
        unpacked["grid_coord"], unpacked["raw_coords"], unpacked["features"], unpacked["point_offsets"]
    )
    labels = unpacked["labels"]
    # Keep zero as background; never sample it as another foreground instance.
    clicks = [{"0": [], "1": []} for _ in labels]
    times = [{"0": [], "1": []} for _ in labels]
    clicks, times = base.run_training_click_prefix(
        model, tokens, positions, labels, clicks, times, official
    )
    losses = []
    for t, x, y, c, ct in zip(tokens, positions, labels, clicks, times):
        output = model.decode(t, x, c, ct)
        loss, _ = base.compute_agile3d_losses(output, y, scene_xyz=x, clicks=c, **config["loss"])
        losses.append(loss)
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite interactive loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1, error_if_nonfinite=True)
    optimizer.step()
    return {
        "loss": float(loss.detach()),
        "grad_norm": float(norm),
        "optimizer_step": 1,
        "tokens": sum(len(x) for x in tokens),
    }


def episode_seed(dataset, scene, object_id):
    text = f"42:{dataset}:{scene}:{object_id}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4], "little")


def scores(rows):
    series = np.asarray([r["iou"] for r in rows])
    require(
        series.shape == (len(rows), 21)
        and len(rows) > 0
        and np.all(np.isfinite(series))
        and np.all((series >= 0) & (series <= 1)),
        "Expected IoUs for budgets 0 through 20",
    )
    metrics = {f"IoU@{k}": float(series[:, k].mean() * 100) for k in (1, 5, 10, 15, 20)}
    for threshold in (80, 90):
        hit = series >= threshold / 100
        metrics[f"NoC@{threshold}"] = float(np.where(hit.any(axis=1), hit.argmax(axis=1), 20).mean())
    return dict(
        objects=len(rows), unrepresentable=sum(r["unrepresentable"] for r in rows), metrics=metrics
    )


@torch.inference_mode()
def evaluate_case(model, full, geometry, official, device, *, encoded=None):
    target = full[geometry["unique"]]
    labels = torch.as_tensor(target, dtype=torch.long, device=device)
    labels_full = torch.as_tensor(full, dtype=torch.long, device=device)
    inverse = torch.as_tensor(geometry["inverse"], dtype=torch.long, device=device)
    if not target.any():
        return {"iou": [0.0] * 21, "clicks": [], "unrepresentable": True}, encoded
    if encoded is None:
        grid = torch.as_tensor(geometry["grid"], dtype=torch.int32, device=device)
        xyz = torch.as_tensor(geometry["xyz"], dtype=torch.float32, device=device)
        features = torch.as_tensor(geometry["features"], dtype=torch.float32, device=device)
        offsets = torch.tensor([len(grid)], dtype=torch.long, device=device)
        scenes, positions = model.encode_batch(grid, xyz, features, offsets)
        if len(scenes) != 1 or len(scenes[0]) != len(grid):
            raise ValueError("Backbone changed the representative-point ordering/count")
        encoded = (scenes[0], positions[0])
        if not torch.allclose(positions[0], xyz, atol=1e-5, rtol=0):
            raise ValueError("Backbone coordinate ordering differs from inverse mapping")
    tokens, xyz = encoded
    clicks = {"0": [], "1": []}
    times = copy.deepcopy(clicks)
    ious, trace = [], []
    for count in range(21):
        pred = (
            torch.zeros_like(labels)
            if count == 0
            else model.decode(tokens, xyz, clicks, times)["pred_masks"].argmax(dim=1).clone()
        )
        for label, indices in clicks.items():
            if indices:
                pred[torch.tensor(indices, device=device, dtype=torch.long)] = int(label)
        value, _ = official["mean_iou_scene"](pred[inverse], labels_full)
        ious.append(float(value))
        if count < 20:
            if count == 0 and bool(torch.all(labels == 1)):
                # The released dense boundary-distance routine has no complement
                # in this degenerate case. Retain the object with a disclosed rule.
                new, new_times = {"1": [0]}, {"1": [0]}
            else:
                new, _, _, new_times = official["get_simulated_clicks"](
                    pred, labels, xyz, count, training=False
                )
            if new is not None:
                clicks, times = official["extend_clicks"](clicks, times, new, new_times)
                trace.append(
                    {
                        "after_budget": count,
                        "new_indices": new,
                        "new_labels": list(new),
                        "total_clicks": sum(map(len, clicks.values())),
                    }
                )
    return {
        "iou": ious,
        "clicks": trace,
        "unrepresentable": False,
        "all_foreground_degenerate": bool(torch.all(labels == 1)),
    }, encoded


# Table 12 retained the first completed ScanNet++ episodes after the distance
# matrix stopped fitting in memory. The boundary is specific to each model.
DENSE_EPISODES = {"loc3d": 1914, "segment3d": 1882, "utonia": 0}
SCANNETPP_ORDER = "56e4248371dd64b5f150c526c8c8efb53ed1a41254361e9ea164678f482b5176"


def check_scannetpp_order(rows):
    order = "".join(f"{row['scene']} {row['object_id']}\n" for row in rows)
    require(
        hashlib.sha256(order.encode()).hexdigest() == SCANNETPP_ORDER,
        "The original distance schedule requires the Table 12 ScanNet++ episode order",
    )


def evaluate(root, rows, model, dataset, device, *, from_scannet=False, dense_episodes=0):
    model.eval()
    official = components(dataset == "kitti360", zero_shot=dataset if from_scannet else None)
    dense = None
    if dense_episodes:
        require(from_scannet and dataset == "scannetpp", "Mixed distances require ScanNet++ transfer")
        dense = base.protocol_functions()
    results = []
    previous = None
    for index, row in enumerate(rows):
        key = row["path"], row["sha256"]
        if previous != key:
            arrays = checked_npz(root / row["path"], row["sha256"])
            geom = geometry(arrays)
            previous = key
        full = target_labels(row, arrays)
        base.set_seed(episode_seed(dataset, row["scene"], row["object_id"]))
        simulator = dense if index < dense_episodes else official
        result, _ = evaluate_case(model, full, geom, simulator, device)
        results.append(dict(scene=row["scene"], object_id=row["object_id"], **result))
        if len(results) % 100 == 0:
            print("Evaluated", len(results), len(rows), flush=True)
    return scores(results), results
