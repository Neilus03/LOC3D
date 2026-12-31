"""Positive point retrieval on original vertices, with exact-score tie groups."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.sparse import csr_matrix
import torch

ROUNDS = 20
STARTS = 3


def fixed_clicks(scene_id, rid, repeat, positives, rounds=ROUNDS):
    """Sample without replacement using shared, deterministic vertex IDs."""
    remaining = np.asarray(positives, dtype=np.int64)
    if remaining.ndim != 1 or len(remaining) < rounds or np.any(remaining[1:] <= remaining[:-1]):
        raise ValueError("Expected enough distinct, sorted positive vertex indices")
    clicks = []
    for k in range(1, rounds + 1):
        key = f"{scene_id}|{rid}|{repeat}"
        if k > 1:
            key += f"|fixed-positive|{k}"
        index = int.from_bytes(hashlib.sha256(key.encode()).digest(), "big") % len(remaining)
        clicks.append(int(remaining[index]))
        remaining = np.delete(remaining, index)
    return clicks


def query_hash(records):
    """Bind the report to each object ID, start and ordered set of clicked vertices."""
    payload = sorted([r["id"], r["start"], r["clicks"]] for r in records)
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def make_queries(scene_id, positives, n_points):
    records = []
    for rid, ids in positives.items():
        if len(ids) < ROUNDS or n_points - len(ids) < 5:
            continue
        if ids[0] < 0 or ids[-1] >= n_points:
            raise ValueError("Out-of-bounds original vertex")
        for repeat in range(STARTS):
            records.append(dict(id=int(rid), start=repeat, clicks=fixed_clicks(scene_id, rid, repeat, ids)))
    return sorted(records, key=lambda row: (len(positives[row["id"]]), row["id"], row["start"]))


def common_cells(centered):
    """Lexicographically sorted 2 cm cells on CPU, including background."""
    grid = np.floor(centered / 0.02).astype(np.int64)
    grid -= grid.min(0)
    size = tuple(grid.max(0) + 1)
    flattened = np.ravel_multi_index(grid.T, size)
    _, inverse, counts = np.unique(flattened, return_inverse=True, return_counts=True)
    return inverse, counts


def pool_features(features, native, common, counts):
    """Weight each source descriptor by the number of contributing vertices."""
    n = len(features)
    pairs, weight = np.unique(common * n + native, return_counts=True)
    rows, cols = pairs // n, pairs % n
    if len(pairs) == len(counts):
        return np.asarray(features[cols], dtype=np.float32)
    weight = weight.astype(np.float32) / counts[rows].astype(np.float32)
    matrix = csr_matrix((weight, (rows, cols)), shape=(len(counts), n))
    return np.asarray(matrix @ features, dtype=np.float32)


def unit_features(pooled, device):
    """Float32 normalization shared with the spherical clustering probe."""
    lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths <= 1e-8):
        raise ValueError("Cannot compute cosine similarities with nonfinite or zero descriptors")
    feats = torch.as_tensor(pooled / lengths, device=device, dtype=torch.float32)
    feats /= feats.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return feats


def normalize(pooled, device):
    """Reproduce the float32 preprocessing and float64 cosine scoring passes."""
    values = unit_features(pooled, device).double()
    # The float64 copy is private. Avoid a second scene-sized allocation on large scans.
    return values.div_(torch.linalg.vector_norm(values, dim=1, keepdim=True))


def grouped_ap(scores, cell_counts, positives):
    """Uninterpolated AP, equivalent to scoring each original vertex separately."""
    if scores.ndim != 2 or positives.shape != scores.shape or cell_counts.shape != scores.shape[1:]:
        raise ValueError("Incompatible score and original vertex count tensors")
    ranked, order = torch.sort(scores, dim=1, descending=True)
    counts = cell_counts.expand(scores.shape[0], -1).gather(1, order).cumsum(1)
    true = positives.gather(1, order).cumsum(1)
    end = torch.ones_like(ranked, dtype=torch.bool)
    end[:, :-1] = ranked[:, :-1] != ranked[:, 1:]
    ended_true = torch.where(end, true, 0)
    previous = torch.cat((torch.zeros_like(true[:, :1]), ended_true[:, :-1]), dim=1).cummax(1).values
    total = true[:, -1]
    if bool((total <= 0).any()) or not bool(torch.isfinite(scores).all()):
        raise ValueError("Undefined AP")
    return ((true - previous).double() * true / counts * end).sum(1) / total


def cumulative_scores(features, common, batch, rounds=ROUNDS):
    """Score every common cell, preserving the shared trajectory batch order."""
    device = features.device
    cells = common[np.array([row["clicks"][:rounds] for row in batch])]
    query_cells = torch.as_tensor(cells, device=device, dtype=torch.long)
    scores = None
    for k in range(rounds):
        cosine = (features @ features[query_cells[:, k]].T).T.contiguous()
        scores = cosine if scores is None else torch.maximum(scores, cosine)
        yield scores


def query_batches(positives, queries, batch_size):
    """Preserve the reference product shapes, including the padded point limit."""
    if batch_size < 1:
        raise ValueError("Expected a positive query batch size")
    batch = []
    width = 0
    for row in queries:
        size = len(positives[row["id"]])
        if batch and (len(batch) == batch_size or max(width, size) * (len(batch) + 1) > 1_500_000):
            yield batch
            batch = []
            width = 0
        batch.append(row)
        width = max(width, size)
    if batch:
        yield batch


def limited_batch_sizes(positives, queries, batch_size):
    """Mark only scenes whose grouping differs from earlier fixed-size batches."""
    sizes = [len(batch) for batch in query_batches(positives, queries, batch_size)]
    return sizes if any(n < batch_size for n in sizes[:-1]) else None


@torch.inference_mode()
def score_queries(features, common, counts, positives, queries, batch_size):
    """Rank the complete scene by maximum cosine over all clicks so far."""
    if len(features) != len(counts):
        raise ValueError("Invalid cell count")
    device = features.device
    totals = torch.as_tensor(counts, dtype=torch.int64, device=device)
    for batch in query_batches(positives, queries, batch_size):
        targets = np.stack([
            np.bincount(common[positives[row["id"]]], minlength=len(counts))
            for row in batch
        ])
        targets = torch.as_tensor(targets, device=device, dtype=torch.int64)
        aps = []
        for scores in cumulative_scores(features, common, batch):
            aps.append(grouped_ap(scores, totals, targets))
        for row, values in zip(batch, torch.stack(aps, dim=1).cpu().tolist(), strict=True):
            row["ap"] = values


def summarize(records):
    """Average starts within objects and weight objects equally."""
    if not records or len(records) % STARTS:
        raise ValueError("Incomplete query coverage")
    ap = np.asarray([row["ap"] for row in records], dtype=np.float64)
    if (ap.shape != (len(records), ROUNDS) or not np.isfinite(ap).all()
            or ap.min() < 0 or ap.max() > 1 + 1e-12):
        raise ValueError("Expected 20 valid AP values per start")
    reached = ap >= 0.8
    success = reached.any(axis=1)
    noc = np.where(success, reached.argmax(axis=1) + 1, ROUNDS)
    return {
        "objects": len(records) // STARTS,
        "trials": len(records),
        **{f"rAP@{k}": float(100 * ap[:, k - 1].mean()) for k in (5, 10, 20)},
        "cNoC80": float(noc.mean()),
        "Hit80": float(100 * success.mean()),
    }
