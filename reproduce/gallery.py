"""Recreate the 5 cm point fields for Figures 1, 2, 5 and 13–16."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from loc3d.probes import comparisons
from loc3d.probes.benchmark import SEEDS
from loc3d.probes.pairs import annotation_groups
from loc3d.probes.segmentation import spherical_kmeans
from loc3d.retrieval.data import load_scene, scene_key
from loc3d.retrieval.encoder import center_points, encode_scene, load_encoder
from loc3d.retrieval.scoring import pool_features
from loc3d.transfer import kitti360
from loc3d.transfer.episodes import quantize
from scipy.optimize import linear_sum_assignment

SCENES = json.loads(Path(__file__).with_name("gallery.json").read_text())


def indoor(args, dataset):
    scene, root = args.scene, args.root
    xyz, rgb, normals, targets = load_scene(root, dataset, scene)
    if dataset == "scannet":
        keep = annotation_groups(args.raw, scene)[1]
    elif dataset == "scannetpp":
        path = root / dataset / "data" / scene / "scans" / "segments_anno.json"
        keep = {
            g["objectId"]
            for g in json.loads(path.read_text())["segGroups"]
            if g["label"].strip().lower() not in {"wall", "floor", "ceiling"}
        }
    else:
        sem = np.load(root / dataset / "Area_5" / scene / "segment.npy").ravel()
        keep = set()
        for rid, points in targets.items():
            v = sem[points]
            v = v[(v >= 0) & (v < 13)].astype(int)
            if len(v) and np.bincount(v).argmax() not in (0, 1, 2):
                keep.add(rid)
    objects = {i: p for i, p in targets.items() if i in keep and len(p)}
    key = scene_key(dataset, scene)
    if args.comparison:
        config, _ = comparisons.assets(args.comparison)
        model, transform = comparisons.load(args.comparison, config, "cuda", grid_size=0.05)
        native, point_ids = comparisons.extract(
            args.comparison, model, transform, xyz, rgb, normals, key, True
        )
    else:
        model = load_encoder(args.weights, grid_size=0.05)
        native, point_ids = encode_scene(model, xyz, rgb, normals, key)
    grid = np.floor(center_points(xyz) / 0.05).astype(np.int64)
    _, inverse, counts = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    features = pool_features(native, point_ids, inverse, counts)
    return (
        np.arange(len(xyz)),
        inverse,
        features / np.linalg.norm(features, axis=1, keepdims=True),
        objects,
    )


def street(raw, box):
    # An oriented inclusion test only. The network sees the original axis directions.
    v = kitti360.vertices(raw)
    xyz = np.column_stack([v[k] for k in "xyz"]).astype(np.float32)
    angle = np.deg2rad(box["heading"])
    c, s = np.cos(angle), np.sin(angle)
    local = (xyz[:, :2] - box["xy"]) @ np.array([[c, -s], [s, c]])
    lo, hi = box["z"]
    inside = (np.abs(local) <= np.asarray(box["size"]) / 2).all(axis=1)
    index = np.flatnonzero(inside & (xyz[:, 2] >= lo) & (xyz[:, 2] <= hi))
    v, xyz = v[index], xyz[index]
    ids = kitti360.labels(v["semantic"], v["instance"], v["confidence"])
    objects = {int(i): np.flatnonzero(ids == i) for i in np.unique(ids[ids > 0])}
    objects = {i: p for i, p in objects.items() if len(p) >= kitti360.MIN_POINTS}
    normals = kitti360.estimate_normals((xyz - xyz.mean(0, dtype=np.float64)).astype(np.float32))
    rgb = np.column_stack([v[k] for k in ("red", "green", "blue")]).astype(np.float32) / 255
    shifted = xyz - xyz.min(0)
    grid, first, inverse = quantize(shifted)
    inputs = np.column_stack((rgb[first], normals[first]))
    return index, inverse, shifted[first], inputs, grid, objects


def outdoor(args, box):
    with ZipFile(args.archive) as z:
        index, inverse, xyz, inputs, grid, objects = street(z.read(box["window"]), box)
    model = load_encoder(args.weights, grid_size=0.05)
    torch.manual_seed(42)
    output = model(
        torch.from_numpy(xyz).cuda(),
        torch.from_numpy(inputs).cuda(),
        grid_coord=torch.from_numpy(grid).cuda(),
    )
    features = torch.nn.functional.normalize(output.scene_tokens.float(), dim=1).cpu().numpy()
    return index, inverse, features, objects


def pca(features, radius=None):
    x = features.astype(np.float64)
    x -= x.mean(0)
    values, vectors = np.linalg.eigh(x.T @ x / len(x))
    basis = vectors[:, np.argsort(values)[::-1][:3]].copy()
    for column in basis.T:
        if column[np.abs(column).argmax()] < 0:
            column *= -1
    scores = x @ basis
    radius = radius or float(np.quantile(np.abs(scores), 0.99))
    return scores, np.clip(0.5 + scores / (2 * max(radius, 1e-12)), 0, 1)


def clusters(features, inverse, objects, all_cells, dataset, device):
    # ScanNet++ memberships may overlap. Keep every eligible object independently.
    foreground = np.zeros(len(inverse), bool)
    for ids in objects.values():
        foreground[ids] = True
    cells = np.arange(len(features)) if all_cells else np.unique(inverse[foreground])
    x = torch.as_tensor(features[cells], device=device)
    k = len(objects)
    fits = (spherical_kmeans(x, k, seed) for seed in SEEDS)
    labels, _, fit = max(fits, key=lambda result: result[2]["mean_cosine_to_center"])
    raw = np.full(len(inverse), -1, dtype=np.int32)
    # In Figures 1 and 5 the display hides background *after* matching.
    if all_cells:
        raw[:] = labels[inverse]
    else:
        raw[foreground] = labels[np.searchsorted(cells, inverse[foreground])]
    intersection = np.stack([np.bincount(raw[p], minlength=k) for p in objects.values()])
    union = np.array([len(p) for p in objects.values()])[:, None] + np.bincount(
        raw[raw >= 0], minlength=k
    )
    iou = intersection / np.maximum(union - intersection, 1)
    # The outdoor gallery used cluster rows. Preserve its tie-breaking for display.
    if dataset == "kitti360":
        _, mapping = linear_sum_assignment(-iou.T)
    else:
        _, assignment = linear_sum_assignment(-iou)
        mapping = np.argsort(assignment)
    matched = np.full_like(raw, -1)
    matched[foreground] = mapping[raw[foreground]]
    return dict(cluster=raw, matched=matched, object_ids=list(objects), seed=fit["seed"])


@torch.inference_mode()
def run(args):
    scene = args.scene
    spec = SCENES[scene]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    is_street = spec["dataset"] == "kitti360"
    if is_street:
        index, inverse, features, objects = outdoor(args, spec["box"])
    else:
        index, inverse, features, objects = indoor(args, spec["dataset"])
    if len(objects) != spec["k"] or not np.isfinite(features).all():
        raise ValueError("Check the input annotations, scene and features")
    scores, colors = pca(features, 0.7272914055881292 if spec["dataset"] == "scannet" else None)
    result = dict(index=index, inverse=inverse, features=features, pca=scores, pca_rgb=colors)
    if "query" in spec:
        (q,) = inverse[index == spec["query"]]
        result.update(query=q, cosine=np.clip(features @ features[q], -1, 1))
    if scene == "scene0575_01":
        ids = np.loadtxt(Path(__file__).with_name("figure2.csv"), delimiter=",", dtype=int).ravel()
        sample = features[ids]
        result["affinity"] = sample @ sample.T
    result.update(
        clusters(
            features,
            inverse,
            objects,
            spec.get("all_cells", False),
            spec["dataset"],
            "cpu" if is_street else "cuda",
        )
    )
    args.output.mkdir(exist_ok=True, parents=True)
    target = args.output / f"{scene}-{args.comparison or 'loc3d'}.npz"
    with target.open("xb") as f:
        np.savez(f, **result)
    print(target, len(index), "points", len(features), "cells", len(objects), "objects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path)
    source.add_argument("--comparison", choices=("utonia", "concerto", "segment3d"))
    parser.add_argument("--root", type=Path, help="Prepared retrieval data")
    parser.add_argument("--raw", type=Path, help="ScanNet directory with scans/ and label TSV")
    parser.add_argument("--archive", type=Path, help="Static KITTI-360 semantics ZIP")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = SCENES[args.scene]["dataset"]
    if dataset == "kitti360":
        if args.archive is None or args.comparison:
            parser.error("Use --archive and --weights for KITTI-360")
    elif args.root is None or (dataset == "scannet" and args.raw is None):
        parser.error("Supply --root for indoor scenes and --raw for ScanNet")
    run(args)


if __name__ == "__main__":
    main()
