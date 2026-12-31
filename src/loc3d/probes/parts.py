"""Table 11. Evaluate five single-click queries per eligible Articulate3D part."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from loc3d.probes.part_metrics import (
    matched_pairs,
    pair_auc,
    parent_annotations,
    point_groups,
    point_labels,
    pure_labels,
    seed,
    sparse_counts,
    weighted_ap,
)
from loc3d.probes.sources import FeatureSource, arguments
from loc3d.retrieval.data import _mesh
from loc3d.retrieval.encoder import center_points
from loc3d.retrieval.engine import _save
from loc3d.retrieval.scoring import pool_features
from loc3d.runtime.config import preset
from loc3d.runtime.records import file_sha256


def _mesh_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Uniform unit face-normal accumulation, used for this probe only."""

    vertices = np.asarray(points, dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_normals = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(face_normals, axis=1, keepdims=True)
    face_normals = face_normals / np.maximum(lengths, 1e-12)
    accum = np.zeros_like(vertices)
    for column in range(3):
        np.add.at(accum, faces[:, column], face_normals)
    lengths = np.linalg.norm(accum, axis=1, keepdims=True)
    normals = accum / np.maximum(lengths, 1e-12)
    bad = lengths[:, 0] < 1e-9
    if np.any(bad):
        normals[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return normals.astype(np.float32, copy=False)


def grids(xyz, labels):
    """Keep vertex-level annotation mass, including cells containing several parts."""
    centered = center_points(xyz)
    for step in (0.05, 0.02):
        grid = np.floor(centered / step).astype(np.int32)
        grid -= grid.min(axis=0)
        _, inv, count = np.unique(
            np.ravel_multi_index(grid.T, tuple(grid.max(0) + 1)), return_inverse=True, return_counts=True
        )
        ids, cells, mass = sparse_counts(labels, inv, len(count))
        pure = pure_labels(ids, cells, mass, count)
        yield inv, count, ids, cells, mass, pure


def anchors(name, pids, members, pyramid):
    """Share the coarse study's pure-cell anchors when possible; fill from 2 cm otherwise."""
    selected = {}
    for inv, count, ids, cells, mass, pure in pyramid:
        pure_counts = {int(pid): int(n) for pid, n in zip(*np.unique(pure, return_counts=True))}
        for pid in pids:
            if pid in selected or pure_counts.get(pid, 0) < 5:
                continue
            valid = members[pid]
            valid = valid[pure[inv[valid]] == pid]
            _, first = np.unique(inv[valid], return_index=True)
            rng = np.random.default_rng(seed(20261020, name, "part", pid, "anchors"))
            selected[pid] = sorted(rng.choice(valid[first], 5, replace=False).tolist())
    return (inv, count, ids, cells, mass), selected, {p for p in pids if pure_counts.get(p, 0) >= 10}


def cell_means(values, inv, count):
    return np.column_stack([np.bincount(inv, weights=v) / count for v in values.T]).astype(np.float32)


@torch.inference_mode()
def evaluate(name, xyz, rgb, annotations, native=None, device="cpu"):
    """RGB is in [0,1]. Features are extracted before seeing any annotation."""
    parts, _ = parent_annotations(annotations)
    labels, parents = point_labels(annotations, parts, len(xyz))
    members = point_groups(labels)
    objects = point_groups(parents)
    siblings = defaultdict(list)
    for part in parts:
        pid = part["part_id"]
        if pid in members:
            siblings[part["parent_id"]].append(pid)
    grid, selected, eligible = anchors(name, list(members), members, grids(xyz, labels))
    inv, count, ids, cells, mass = grid
    means = {"xyz": cell_means(xyz, inv, count), "rgb": cell_means(rgb, inv, count)}
    if native is not None:
        pooled = pool_features(*native, inv, count)
        norms = np.linalg.norm(pooled, axis=1)
        if not np.isfinite(norms).all() or (norms <= 1e-8).any():
            raise ValueError("Invalid part descriptors")
        pooled /= norms[:, None]
        features = torch.as_tensor(pooled, device=device)

    def scores(method, q, indices):
        if method == "features":
            x = features[torch.as_tensor(indices, device=device, dtype=torch.long)]
            return (x @ features[q]).clamp(-1, 1).cpu().numpy()
        v = means[method]
        return -np.linalg.norm(v[indices] - v[q], axis=1)

    methods = list(means) + (["features"] if native is not None else [])
    records = []
    for oid, group in siblings.items():
        targets = [pid for pid in group if pid in eligible]
        if len(targets) < 2:
            continue
        vertices = np.concatenate([members[pid] for pid in group])
        diagonal = float(np.linalg.norm(np.ptp(xyz[objects[oid]], axis=0)))
        belongs = np.isin(ids, group)
        pool, local = np.unique(cells[belongs], return_inverse=True)
        total = np.bincount(local, weights=mass[belongs])
        for pid in targets:
            positive = np.bincount(
                local, weights=mass[belongs] * (ids[belongs] == pid), minlength=len(pool)
            )
            negative = total - positive
            others = vertices[labels[vertices] != pid]
            for vertex in selected[pid]:
                cell = int(inv[vertex])
                keep = pool != cell
                rng = np.random.default_rng(seed(20261020, name, pid, vertex, "pairs", "g02"))
                p, n, _ = matched_pairs(xyz, rgb, vertex, members[pid], others, inv, diagonal, rng)
                row = dict(part=pid, vertex=vertex, cell=cell, pairs=len(p))
                for method in methods:
                    ap = weighted_ap(scores(method, cell, pool[keep]), positive[keep], negative[keep])
                    auc = None
                    if len(p) >= 16:
                        auc = pair_auc(scores(method, cell, inv[p]), scores(method, cell, inv[n]))
                    row[method] = dict(AP=ap, AUROC=auc)
                records.append(row)
    return records


def aggregate(records, method):
    by_part = defaultdict(list)
    for row in records:
        by_part[row["part"]].append(row)
    if any(len(rows) != 5 or len({r["vertex"] for r in rows}) != 5 for rows in by_part.values()):
        raise ValueError("Missing or repeated part queries")
    output = {}
    for metric, count in [("AP", "parts"), ("AUROC", "matched_parts")]:
        means = []
        for rows in by_part.values():
            values = [r[method][metric] for r in rows if r[method][metric] is not None]
            if values:
                means.append(np.mean(values))
        output[metric] = 100 * float(np.mean(means)) if means else None
        output[count] = len(means)
    return output


def summarize(scenes, baseline=None):
    """Equal-weight scene means with paired scene resampling in split order."""
    if baseline is not None and list(scenes) != list(baseline):
        raise ValueError("Mismatched evaluation splits or scene order")
    draws = np.random.default_rng(20261020).integers(0, len(scenes), size=(10000, len(scenes)))
    output = {key: sum(s[key] for s in scenes.values()) for key in ("parts", "matched_parts")}
    for metric in ("AP", "AUROC"):
        x = np.array([s[metric] for s in scenes.values()], float)
        if baseline is not None:
            x -= np.array([s[metric] for s in baseline.values()], float)
        valid = np.isfinite(x[draws]).sum(axis=1)
        means = np.nansum(x[draws], axis=1)[valid > 0] / valid[valid > 0]
        output[metric] = float(np.nanmean(x)) if len(means) else None
        output[metric + "_interval_95"] = (
            np.percentile(means, [2.5, 97.5]).tolist() if len(means) else None
        )
    return output


def run(args):
    names = args.split.read_text().splitlines()
    if len(names) != 42 or len(set(names)) != 42 or args.scene and args.scene not in names:
        raise ValueError("Expected the 42-scene Articulate3D validation split")
    if args.scene:
        names = [args.scene]
    source = FeatureSource(args) if not args.controls else None
    stats = defaultdict(dict)
    for name in names:
        path = args.output / "scenes" / (name + ".json")
        mesh = args.data / name / "scans/mesh_aligned_0.05.ply"
        label = args.annotations / (name + "_parts.json")
        contract = dict(
            version=1,
            scene=name,
            mesh=file_sha256(mesh),
            labels=file_sha256(label),
            source=source.digest(name) if source else None,
        )
        if path.exists():
            record = json.loads(path.read_text())
            if contract != record["contract"]:
                raise ValueError(f"{name}: inputs changed, use a new output directory")
            if source:
                source.observe(record["model"])
        else:
            xyz, color, faces = _mesh(mesh)
            native = None
            if source:
                normals = _mesh_normals(xyz, faces)
                native = source.extract(name, xyz, color, normals, name, normalize_normals=False)
            annotations = json.loads(label.read_text())["data"]["annotations"]
            rows = evaluate(name, xyz, color.astype(np.float32) / 255, annotations, native, args.device)
            record = dict(contract=contract, model=source.signature if source else None, queries=rows)
            _save(path, record)
            del xyz, color, faces, native
        for method in ["xyz", "rgb"] + (["features"] if source else []):
            stats[method][name] = aggregate(record["queries"], method)
        print(name, stats["xyz"][name]["parts"], flush=True)
    metrics = {k: summarize(v) for k, v in stats.items()}
    result = dict(
        model=source.signature if source else None,
        full_split=not args.scene,
        scenes=len(names),
        metrics=metrics,
    )
    if not args.scene:
        if any((m["parts"], m["matched_parts"]) != (1445, 1434) for m in metrics.values()):
            raise ValueError("Incomplete part cohort")
        _save(args.output / "per_scene.json", stats)
        _save(args.output / "metrics.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="ScanNet++ data directory")
    p.add_argument(
        "--annotations", type=Path, required=True, help="Directory containing <scene>_parts.json"
    )
    p.add_argument("--split", type=Path, default=preset("splits/articulate3d_val.txt"))
    p.add_argument("--scene")
    p.add_argument("--output", type=Path, required=True)
    arguments(p, controls=True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    print(json.dumps(run(p.parse_args()), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
