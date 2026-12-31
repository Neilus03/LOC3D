"""Shared 20-way linear probe for vertices outside any mask in Table 13."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import random
import sys
import types

import numpy as np
import torch
from torch.nn import functional as F

from loc3d.inference.api import litept_root
from loc3d.registry import for_mode, verify
from loc3d.retrieval.encoder import load_encoder
from loc3d.runtime.records import save_torch, write_json
from loc3d.tasks.mask3d.config import set_seed

from .data import point_data, split
from .encoder import capture, gather
from .readout import confusion, miou


def scene_seed(scene, period):
    set_seed(int(hashlib.sha256(f"loc3d-semantic-v1:42:{period}:{scene}".encode()).hexdigest()[:8], 16))


def components(root):
    """Load the pinned LitePT transforms and Lovasz loss without importing its training stack."""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    def module(name, path):
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        return sys.modules[name]

    transforms = module("_loc3d_grid_transforms", root / "datasets/transform.py")
    package = types.ModuleType("_loc3d_semantic_losses")
    package.__path__ = [str(root / "models/losses")]
    sys.modules.setdefault(package.__name__, package)
    loss = module(package.__name__ + ".lovasz", root / "models/losses/lovasz.py")
    return transforms, loss.LovaszLoss(mode="multiclass", ignore_index=-1)


def contrast(data):
    """Avoid division by zero on constant RGB channels, as in the reference Pointcept transform."""
    if np.random.rand() < 0.2:
        rgb = data["color"]
        lo = rgb.min(0, keepdims=True)
        width = rgb.max(0, keepdims=True) - lo
        if (width > 0).any():
            gain = np.divide(255, width, out=np.ones_like(width), where=width > 0)
            blend = np.random.rand()
            rgb[:] = (1 - blend) * rgb + blend * ((rgb - lo) * gain)
    return data


def training_transforms(t):
    return [
        t.CenterShift(apply_z=True),
        t.RandomDropout(dropout_ratio=0.2, dropout_application_ratio=1.0),
        t.RandomRotate(angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
        t.RandomRotate(angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
        t.RandomRotate(angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
        t.RandomScale(scale=[0.9, 1.1]),
        t.RandomFlip(p=0.5),
        t.RandomJitter(sigma=0.005, clip=0.02),
        t.ElasticDistortion(distortion_params=[[0.2, 0.4], [0.8, 1.6]]),
        contrast,
        t.ChromaticTranslation(p=0.95, ratio=0.05),
        t.ChromaticJitter(p=0.95, std=0.05),
        t.GridSample(grid_size=0.02, hash_type="fnv", mode="train", return_grid_coord=True),
        t.SphereCrop(point_max=102400, mode="random"),
        t.CenterShift(apply_z=False),
    ]


def augment(data, transforms):
    for transform in transforms:
        data = transform(data)
    return data


def views(t):
    for scale in [None, 0.95, 1.05]:
        for angle in [0, 0.5, 1, 1.5]:
            transforms = [t.RandomRotateTargetAngle(angle=[angle], axis="z", center=[0, 0, 0], p=1)]
            if scale:
                transforms.append(t.RandomScale(scale=[scale, scale]))
            yield transforms
    yield [t.RandomFlip(p=1)]


def build(encoder):
    set_seed(42)
    model = load_encoder(verify(encoder, for_mode("features")))
    for module in model.modules():
        if hasattr(module, "shuffle_orders"):
            module.shuffle_orders = False
    head = torch.nn.Linear(1008, 20).cuda()
    return model, head


@torch.no_grad()
def features(model, scenes, mix=False):
    # Inputs have already been voxelized. Mixing joins adjacent scenes in the offset array.
    offset = torch.as_tensor(np.cumsum([len(s["coord"]) for s in scenes]), device="cuda")
    if mix:
        offset = torch.cat([offset[1:-1:2], offset[-1:]])

    def cat(key):
        return np.concatenate([s[key] for s in scenes])

    rgbn = np.column_stack([cat("color") / 255, cat("normal")])
    grid = torch.as_tensor(cat("grid_coord"), dtype=torch.int32, device="cuda")
    with capture(model) as stages:
        output = model.model(
            dict(
                coord=torch.as_tensor(cat("coord"), dtype=torch.float32, device="cuda"),
                feat=torch.as_tensor(rgbn, dtype=torch.float32, device="cuda"),
                grid_coord=grid,
                offset=offset,
            )
        )
        if not torch.equal(output.grid_coord.int(), grid):
            raise RuntimeError("Prequantized token order changed")
        return gather(stages, torch.arange(len(grid), device=grid.device))


@torch.no_grad()
def validate(model, head, root, t, period):
    grid = t.GridSample(
        grid_size=0.02, hash_type="fnv", mode="train", return_grid_coord=True, return_inverse=True
    )
    cm = np.zeros((20, 20), np.int64)
    head.eval()
    for name in split("val"):
        scene_seed(name, period)
        scene = point_data(root, "val", name)
        truth = scene["segment"].copy()
        sampled = augment(scene, [t.CenterShift(apply_z=True), grid, t.CenterShift(apply_z=False)])
        output = head(features(model, [sampled])).argmax(1).cpu().numpy()
        cm += confusion(truth, output[sampled["inverse"]])
    return miou(cm)


def update(model, head, optimizer, scheduler, scaler, lovasz, batch, mix):
    optimizer.zero_grad(set_to_none=True)
    x = features(model, batch, mix)
    y = torch.as_tensor(np.concatenate([s["segment"] for s in batch]), device="cuda", dtype=torch.long)
    with torch.autocast("cuda", dtype=torch.float16):
        logits = head(x)
        loss = F.cross_entropy(logits, y, ignore_index=-1) + lovasz(logits, y)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite point probe loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(head.parameters(), 3.0)
    before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if before <= scaler.get_scale():
        scheduler.step()
    return float(loss.detach())


def train(args):
    model, head = build(args.encoder)
    transforms, lovasz = components(litept_root())
    train_ops = training_transforms(transforms)
    order_template = split("train") * 8
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.002,
        total_steps=40000,
        pct_start=0.05,
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=1000.0,
    )
    scaler = torch.amp.GradScaler("cuda")
    folder = args.output / "pointwise"
    latest = folder / "last.pt"
    start, best, best_period = 1, -1.0, 0
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        for key, component in [
            ("head", head),
            ("optimizer", optimizer),
            ("scheduler", scheduler),
            ("scaler", scaler),
        ]:
            component.load_state_dict(state[key])
        start, best, best_period = state["period"] + 1, state["best"], state["best_period"]
    for period in range(start, 101):
        order = list(order_template)
        np.random.default_rng(42 + period).shuffle(order)
        head.train()
        for step in range(400):
            batch = []
            for i, name in enumerate(order[step * 24 : step * 24 + 24]):
                scene_seed(name, period * 100000 + step * 24 + i)
                batch.append(augment(point_data(args.points, "train", name), train_ops))
            set_seed(42 + period * 100000 + step)
            loss = update(
                model, head, optimizer, scheduler, scaler, lovasz, batch, random.random() < 0.8
            )
            if step % 20 == 0:
                print(f"period {period}/100 step {step + 1}/400 loss {loss:.4f}", flush=True)
        score = validate(model, head, args.points, transforms, period)
        if score > best:
            best, best_period = score, period
            save_torch(folder / "best.pt", dict(period=period, head=head.state_dict()))
        save_torch(
            latest,
            dict(
                period=period,
                best=best,
                best_period=best_period,
                head=head.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
            ),
        )
        write_json(
            folder / f"period_{period:03d}.json", dict(mIoU=score, best=best, best_period=best_period)
        )
    return dict(periods=100, best_period=best_period, validation_mIoU=best)


@torch.no_grad()
def vote(name, scene, model, head, t):
    """Sum softmax votes over every 2 cm cycle in each of the 13 views."""
    scene_seed(name, 10001)
    scene = t.CenterShift(apply_z=True)(scene)
    grid = t.GridSample(grid_size=0.02, hash_type="fnv", mode="test", return_grid_coord=True)
    post = t.CenterShift(apply_z=False)
    probability = np.zeros((len(scene["coord"]), 20), np.float32)
    for transforms in views(t):
        seen = np.zeros(len(probability), bool)
        for fragment in grid(augment(copy.deepcopy(scene), transforms)):
            index = fragment["index"]
            probability[index] += head(features(model, [post(fragment)])).softmax(-1).cpu().numpy()
            seen[index] = True
        if not seen.all():
            raise ValueError("A test view missed original vertices")
    return probability.argmax(1).astype(np.uint8)
