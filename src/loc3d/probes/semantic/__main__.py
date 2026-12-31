"""Reproduce Table 13 from the published ScanNet weights and licensed data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from loc3d.inference.api import litept_root
from loc3d.runtime.records import file_sha256, write_json

from . import crops, extract, pointwise, readout
from .data import load, ordered, point_data, save, split


def scene_stage(args):
    out = args.output
    stage = args.stage
    val = split("val")
    scenes = val if stage == "vote" else split("train") + val
    if args.scene:
        if args.scene not in scenes:
            raise ValueError(f"Unknown scene {args.scene} for {stage}")
        scenes = [args.scene]
    if stage == "extract":
        models = extract.load_models(args.encoder, args.mask3d)
    elif stage == "crops":
        models = crops.load_models(args.clip_weights, args.sam_weights)
    else:
        model, head = pointwise.build(args.encoder)
        t, _ = pointwise.components(litept_root())
        selected = out / "pointwise" / "best.pt"
        checkpoint = file_sha256(selected)
        head.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True)["head"])
        head.eval()
    for i, name in enumerate(scenes, 1):
        path = out / stage / (name + ".npz")
        if stage == "crops":
            geom = out / "extract" / path.name
            checkpoint = file_sha256(geom)
        if stage == "extract":
            if not path.exists():
                row = extract.extract(name, args.scans, args.cache, *models, name in val)
                save(path, **row)
        elif path.exists():
            with np.load(path, allow_pickle=False) as f:
                if f["input_sha256"].item() != checkpoint:
                    raise ValueError(f"{name}: changed input, use a new output directory")
        elif stage == "crops":
            row = load(geom)
            reader = crops.SensReader(args.raw / name / (name + ".sens"))
            result = {}
            for key, prefix in [("pred", "query")] + ([("gt", "gt")] if name in val else []):
                labels = [f"{prefix}_{j:03d}" for j in row[key + "_ids"]]
                features, counts = crops.encode(
                    name, reader, row["xyz"], extract.masks(row, key), labels, *models
                )
                result.update({key + "_clip": features, key + "_counts": counts})
            save(path, input_sha256=checkpoint, **result)
        else:
            data = point_data(args.points, "val", name)
            xyz = data["coord"].copy()
            predictions = pointwise.vote(name, data, model, head, t)
            save(path, input_sha256=checkpoint, xyz=xyz, pointwise=predictions)
        print(stage, i, len(scenes), name, flush=True)
    return dict(stage=stage, scenes=len(scenes), full_split=args.scene is None)


def descriptor(row, key, with_clip):
    geom = row[key + "_3d"]
    return np.column_stack((row[key + "_clip"], geom)) if with_clip else geom


def load_scene(out, name, with_clip):
    path = out / "extract" / (name + ".npz")
    row = load(path)
    if with_clip:
        rgb = load(out / "crops" / path.name)
        if rgb.pop("input_sha256").item() != file_sha256(path):
            raise ValueError(f"{name}: changed mask geometry")
        row.update(rgb)
    return row


def fit(args):
    matrices, targets, held = [], [], []
    for name in split("train"):
        row = load_scene(args.output, name, args.with_clip)
        y = row["labels"]
        take = y >= 0
        matrices.append(descriptor(row, "pred", args.with_clip)[take])
        targets.append(y[take])
        held.append(np.full(take.sum(), readout.holdout(name), dtype=bool))
    x, y, hold = map(np.concatenate, (matrices, targets, held))
    classifier = readout.fit(x, y, hold, args.with_clip)
    save(
        args.output / ("3d_clip.npz" if args.with_clip else "3d.npz"),
        train_scenes=len(matrices),
        **classifier,
    )
    return dict(masks=len(y), C=classifier["C"], holdout_trials=classifier["holdout_trials"].tolist())


def score(args):
    out = args.output
    names = split("val")
    if args.scene:
        if args.scene not in names:
            raise ValueError("Use a validation scene")
        names = [args.scene]
    head = load(out / ("3d_clip.npz" if args.with_clip else "3d.npz"))
    checkpoint = file_sha256(out / "pointwise" / "best.pt")
    totals = {key: np.zeros((20, 20), np.int64) for key in ("pred", "gt", "pointwise")}
    for name in names:
        row = load_scene(out, name, args.with_clip)
        point = load(out / "vote" / (name + ".npz"))
        if point["input_sha256"].item() != checkpoint:
            raise ValueError(f"{name}: pointwise model changed")
        data = point_data(args.points, "val", name)
        ordered(row["xyz"], point["xyz"])
        ordered(row["xyz"], data["coord"])
        baseline = point["pointwise"]
        totals["pointwise"] += readout.confusion(data["segment"], baseline)
        for key in ["pred", "gt"]:
            cls, confidence = readout.classify(descriptor(row, key, args.with_clip), head)
            quality = row["quality"] if key == "pred" else np.ones(len(cls))
            predictions = readout.compose(baseline, extract.masks(row, key), cls, confidence * quality)
            totals[key] += readout.confusion(data["segment"], predictions)
    result = dict(
        full_split=args.scene is None,
        scenes=len(names),
        with_clip=args.with_clip,
        train_scenes=int(head["train_scenes"]),
        masks=int(head["train_masks"]),
        mIoU={k: readout.miou(v) for k, v in totals.items()},
    )
    if not args.scene:
        write_json(
            out / ("metrics_3d_clip.json" if args.with_clip else "metrics_3d.json"),
            dict(**result, confusion={k: v.tolist() for k, v in totals.items()}),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for stage in ("point-train", "vote", "extract", "crops", "fit", "score"):
        task = sub.add_parser(stage)
        task.add_argument("--output", type=Path, required=True)
        if stage in ("vote", "extract", "crops", "score"):
            task.add_argument("--scene")
        if stage in ("point-train", "vote", "score"):
            task.add_argument(
                "--points", type=Path, required=True, help="Pointcept root containing train/ and val/"
            )
        if stage in ("point-train", "vote", "extract"):
            task.add_argument("--encoder", type=Path, required=True)
        if stage == "extract":
            task.add_argument("--scans", type=Path, required=True, help="Prepared Mask3D ScanNet inputs")
            task.add_argument("--cache", type=Path, required=True, help="Mask3D target cache")
            task.add_argument("--mask3d", type=Path, required=True)
        if stage == "crops":
            task.add_argument(
                "--raw", type=Path, required=True, help="Raw ScanNet scans/ with .sens files"
            )
            task.add_argument("--clip-weights", type=Path, required=True)
            task.add_argument("--sam-weights", type=Path, required=True)
        if stage in ("fit", "score"):
            task.add_argument("--with-clip", action="store_true")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = args.stage != "extract"
    action = {"fit": fit, "score": score, "point-train": pointwise.train}.get(args.stage, scene_stage)
    print(json.dumps(action(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
