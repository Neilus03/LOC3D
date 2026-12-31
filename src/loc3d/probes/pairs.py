"""ScanNet200 membership (Table 5) and directed within-category retrieval (Table 10)."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from loc3d.data.prepare_tasks import scannet_labels
from loc3d.evaluation.scannet200_feature_targets import CLASS_IDS, EXCLUDED_CLASS_IDS
from loc3d.retrieval.scoring import cumulative_scores, fixed_clicks


def annotation_groups(root, scene):
    """Read the same per-instance raw labels as the ScanNet point-order check."""
    root = Path(root)
    with scannet_labels(root).open(newline="") as f:
        table = list(csv.DictReader(f, delimiter="\t"))
    categories = {}
    ids = {}
    for row in table:
        raw = row["raw_category"].strip().lower()
        category = row["category"].strip().lower()
        if categories.setdefault(raw, category) != category:
            raise ValueError(f"Ambiguous ScanNet category {raw}")
        ids[row["raw_category"]] = int(row["id"])
    # The Pointcept ScanNet200 preprocessing TSV omits this raw label.
    # The ScanNet TSV used for same-category pairs maps it to "object".
    ids.pop("stick", None)
    groups = json.loads((root / "scans" / scene / (scene + ".aggregation.json")).read_text())[
        "segGroups"
    ]
    labels = {int(g["objectId"]): g["label"] for g in groups}
    allowed = set(CLASS_IDS) - set(EXCLUDED_CLASS_IDS)
    scan200 = {rid for rid, name in labels.items() if ids.get(name) in allowed}

    def category(name):
        raw = name.strip().lower()
        return categories.get(raw) or "raw:" + raw

    return {rid: category(name) for rid, name in labels.items()}, scan200


def pairs(xyz, instances, categories):
    """Find one neighbor within 50 cm per target. Use the unshifted grid only here."""
    grouped = defaultdict(list)
    for rid, vertices in instances.items():
        if len(vertices) < 6:
            continue
        grid = np.floor(xyz[vertices].astype(np.float64) / 0.02).astype(np.int64)
        centers = (np.unique(grid, axis=0).astype(np.float64) + 0.5) * 0.02
        grouped[categories[rid]].append((int(rid), cKDTree(centers)))
    neighbors = defaultdict(list)
    for group in grouped.values():
        for i, (rid, a) in enumerate(group):
            for other, b in group[i + 1 :]:
                da = b.query(a.data)[0]
                db = a.query(b.data)[0]
                gap = float((np.percentile(da, 5) + np.percentile(db, 5)) / 2)
                if gap <= 0.5:
                    neighbors[rid].append((gap, other))
                    neighbors[other].append((gap, rid))
    return [(rid, *min(candidates)) for rid, candidates in sorted(neighbors.items())]


def ap_auc(scores, labels):
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    y = labels[order]
    end = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    tp = np.cumsum(y, dtype=np.int64)[end]
    fp = (end + 1) - tp
    p = int(tp[-1])
    n = int(fp[-1])
    if p <= 0 or n <= 0:
        raise ValueError("Ranking needs both classes")
    previous = np.r_[0, tp[:-1]]
    ap = float(np.sum((tp - previous) * tp / (end + 1)) / p)
    auc = float(np.sum((fp - np.r_[0, fp[:-1]]) * (tp + np.r_[0, tp[:-1]]) * 0.5) / (p * n))
    return ap, auc


def evaluate(scene, xyz, instances, categories, features=None, inverse=None):
    """Use the same eight-trajectory full-scene batches as the retrieval benchmark."""
    neighbors = {rid: (gap, other) for rid, gap, other in pairs(xyz, instances, categories)}
    results = defaultdict(list)
    order = sorted(instances, key=lambda rid: (len(instances[rid]), rid))
    queries = [
        dict(id=rid, clicks=fixed_clicks(scene, rid, rep, instances[rid], 5))
        for rid in order
        if len(instances[rid]) >= 6
        for rep in range(3)
    ]
    for start in range(0, len(queries), 8):
        batch = queries[start : start + 8]
        if not any(q["id"] in neighbors for q in batch):
            continue
        if features is not None:
            for maxima in cumulative_scores(features, inverse, batch, 5):
                pass
            ranked = maxima.cpu().numpy()
        for i, q in enumerate(batch):
            rid = q["id"]
            if rid not in neighbors:
                continue
            other = neighbors[rid][1]
            candidates = np.sort(np.concatenate((instances[rid], instances[other])))
            clicks = np.asarray(q["clicks"])
            query = candidates[~np.isin(candidates, clicks)]
            if features is None:
                delta = xyz[query, None, :].astype(np.float64) - xyz[clicks].astype(np.float64)
                scores = -np.sqrt(np.sum(delta**2, axis=2)).min(axis=1)
            else:
                scores = ranked[i, inverse[query]]
            results[rid].append(ap_auc(scores, np.isin(query, instances[rid])))
    rows = []
    for rid, (gap, other) in neighbors.items():
        ap, auc = np.mean(results[rid], axis=0)
        rows.append(
            dict(
                scene=scene,
                target_id=rid,
                distractor_id=other,
                gap_m=gap,
                ap=float(ap),
                auroc=float(auc),
            )
        )
    return rows


def summarize(rows):
    if not rows:
        raise ValueError("No eligible directed pairs")
    keys = {(r["scene"], r["target_id"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError("Repeated target")
    return {
        "pairs": len(rows),
        "scenes": len({s for s, _ in keys}),
        "AP": 100 * float(np.mean([r["ap"] for r in rows])),
        "AUROC": 100 * float(np.mean([r["auroc"] for r in rows])),
    }


def difference(left, right):
    """Target-weighted AP difference and paired percentile interval over 5,000 scene draws."""

    def by_key(rows):
        indexed = {(r["scene"], r["target_id"], r["distractor_id"]): r["ap"] for r in rows}
        if len(indexed) != len(rows) or not rows:
            raise ValueError("Repeated or missing pairs")
        return indexed

    a, b = map(by_key, (left, right))
    if a.keys() != b.keys():
        raise ValueError("The two evaluations cover different pairs")
    groups = defaultdict(list)
    for key in sorted(a):
        groups[key[0]].append(a[key] - b[key])
    sums = np.asarray([sum(x) for x in groups.values()])
    counts = np.asarray([len(x) for x in groups.values()])
    indices = np.random.default_rng(20261121).integers(0, len(groups), size=(5000, len(groups)))
    delta = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    return {
        "AP_difference": 100 * float(sums.sum() / counts.sum()),
        "interval_95": np.percentile(100 * delta, [2.5, 97.5]).tolist(),
    }
