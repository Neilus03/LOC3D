"""Articulate3D hierarchy, ambiguous vertices and matched-pair sampling."""

import hashlib
import json
import re

import numpy as np


def seed(*items):
    return int.from_bytes(hashlib.sha256(json.dumps(items).encode()).digest()[:4], "little")


def hierarchy(label):
    match = re.search(r"(?:^|\.)(\d+\.\d+)(?=\.|_|$)", label)
    if match is None:
        return None, None
    return match.group(1), label[match.start(1) :]


def parent_annotations(annotations):
    roots = {}
    for a in annotations:
        key, suffix = hierarchy(a["label"])
        if key is not None and key == suffix:
            if key in roots:
                raise ValueError(f"Duplicate hierarchy root {key}")
            roots[key] = a["partId"]
    ids = {key: i for i, key in enumerate(sorted(roots))}
    parts, excluded = [], []
    for a in annotations:
        key, suffix = hierarchy(a["label"])
        if key not in ids:
            excluded.append(
                {
                    "part_id": int(a["partId"]),
                    "label": a["label"],
                    "reason": "no_verified_hierarchy_root",
                }
            )
            continue
        parts.append(
            {
                "part_id": int(a["partId"]),
                "parent_id": ids[key],
                "parent_key": key,
                "label": a["label"],
                "hierarchy_suffix": suffix,
                "raw_object_id": a.get("objectId"),
                "root_part_id": int(roots[key]),
            }
        )
    return parts, excluded


def point_labels(annotations, parts, n):
    labels = np.full(n, -1, dtype=np.int32)
    parents = np.full(n, -1, dtype=np.int32)
    lookup = {p["part_id"]: p for p in parts}
    for a in annotations:
        pid = int(a["partId"])
        vertices = np.unique(np.asarray(a.get("vertIndices", []), dtype=np.int64))
        if vertices.size and (vertices.min() < 0 or vertices.max() >= n):
            raise ValueError("Annotation vertex index out of range")
        if pid not in lookup:
            # An ungrouped annotation overlapping a grouped one also prevents
            # that vertex from being treated as an unambiguous part.
            previous = labels[vertices]
            labels[vertices] = np.where(previous == -1, -3, -2)
            previous = parents[vertices]
            parents[vertices] = np.where(previous == -1, -3, -2)
            continue
        oid = lookup[pid]["parent_id"]
        previous = labels[vertices]
        labels[vertices] = np.where((previous == -1) | (previous == pid), pid, -2)
        previous = parents[vertices]
        parents[vertices] = np.where((previous == -1) | (previous == oid), oid, -2)
    return labels, parents


def sparse_counts(labels, inverse, cell_count):
    valid = labels >= 0
    key, counts = np.unique(
        labels[valid].astype(np.int64) * cell_count + inverse[valid], return_counts=True
    )
    return (
        (key // cell_count).astype(np.int32),
        (key % cell_count).astype(np.int32),
        counts.astype(np.int32),
    )


def pure_labels(ids, cells, counts, cell_sizes):
    result = np.full(len(cell_sizes), -1, dtype=np.int32)
    pure = counts == cell_sizes[cells]
    result[cells[pure]] = ids[pure]
    return result


def id_ranges(ids):
    values, starts, counts = np.unique(ids, return_index=True, return_counts=True)
    return {int(i): slice(int(s), int(s + n)) for i, s, n in zip(values, starts, counts)}


def point_groups(labels):
    indices = np.flatnonzero(labels >= 0)
    indices = indices[np.argsort(labels[indices], kind="stable")]
    return {key: indices[sl] for key, sl in id_ranges(labels[indices]).items()}


def weighted_ap(scores, positive, negative):
    """Exact original-point AP with tied scores and mixed-label cells."""
    scores = np.asarray(scores)
    positive = np.asarray(positive, dtype=np.float64)
    negative = np.asarray(negative, dtype=np.float64)
    keep = positive + negative > 0
    scores, positive, negative = scores[keep], positive[keep], negative[keep]
    total = positive.sum()
    if total <= 0 or negative.sum() <= 0:
        raise ValueError("Retrieval requires nonzero positive and negative mass")
    if not np.isfinite(scores).all() or (positive < 0).any() or (negative < 0).any():
        raise ValueError("Invalid retrieval inputs")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    tp = np.cumsum(positive[order])
    mass = np.cumsum((positive + negative)[order])
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    increments = np.diff(np.r_[0.0, tp[ends]])
    return float(np.dot(increments, tp[ends] / mass[ends]) / total)


def pair_auc(positive_scores, negative_scores):
    """All positive-negative comparisons, with half credit for ties."""
    p, n = np.asarray(positive_scores), np.sort(np.asarray(negative_scores))
    if not len(p) or not len(n):
        raise ValueError("AUC requires both classes")
    below = np.searchsorted(n, p, side="left")
    at_or_below = np.searchsorted(n, p, side="right")
    return float(np.mean((below + at_or_below) / (2 * len(n))))


def matched_pairs(xyz, rgb, query, positive_ids, negative_ids, inverse, diagonal, rng):
    pc = positive_ids[inverse[positive_ids] != inverse[query]]
    nc = negative_ids[inverse[negative_ids] != inverse[query]]
    if len(pc) > 2048:
        pc = pc[rng.choice(len(pc), 2048, replace=False)]
    if len(nc) > 4096:
        nc = nc[rng.choice(len(nc), 4096, replace=False)]
    width = max(0.025, float(diagonal) / 20.0)

    def bins(indices):
        distance = np.linalg.norm(xyz[indices] - xyz[query], axis=1)
        color = np.linalg.norm(rgb[indices] - rgb[query], axis=1)
        return np.floor(distance / width).astype(np.int64) * 32 + np.floor(color / 0.1).astype(np.int64)

    pb, nb = bins(pc), bins(nc)
    positives, negatives = [], []
    for value in np.intersect1d(pb, nb):
        p, n = pc[pb == value], nc[nb == value]
        count = min(len(p), len(n))
        positives.extend(p[rng.choice(len(p), count, replace=False)].tolist())
        negatives.extend(n[rng.choice(len(n), count, replace=False)].tolist())
    p, n = np.asarray(positives, dtype=np.int64), np.asarray(negatives, dtype=np.int64)
    if len(p) > 128:
        select = rng.choice(len(p), 128, replace=False)
        p, n = p[select], n[select]
    if len(p):
        assert np.array_equal(bins(p), bins(n))
        assert (inverse[p] != inverse[query]).all() and (inverse[n] != inverse[query]).all()
    return p, n, width
