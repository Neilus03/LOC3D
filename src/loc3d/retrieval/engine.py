"""One frozen-model evaluator for the three validation splits."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from loc3d.registry import for_mode, verify
from .data import load_scene, scene_key, split
from .encoder import center_points, encode_scene, load_encoder
from .scoring import (
    STARTS, common_cells, limited_batch_sizes, make_queries, normalize, pool_features, query_hash,
    score_queries, summarize,
)

PROTOCOL = "loc3d.retrieval.v1"


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(data, stream, allow_nan=False, indent=2 if "queries" not in data else None)
        stream.write("\n")
    os.replace(stream.name, path)


def _scenes(dataset, scene):
    available = split(dataset)
    if scene is None:
        return available
    if scene not in available:
        raise ValueError(f"Not a {dataset} validation scene: {scene}")
    return {scene: available[scene]}


def _inputs(root, dataset, name, expected):
    points, colors, normals, positives = load_scene(root, dataset, name)
    key = scene_key(dataset, name)
    queries = make_queries(key, positives, len(points))
    if (len(queries) // STARTS, query_hash(queries)) != expected:
        raise ValueError(
            f"{dataset}/{name}: target IDs, counts or original point order differ from the benchmark"
        )
    digest = hashlib.sha256()
    for array in (points, colors, normals):
        digest.update(np.ascontiguousarray(array, dtype="<f4"))
    for rid, ids in sorted(positives.items()):
        digest.update(np.asarray([rid, len(ids)], dtype="<i8"))
        digest.update(np.ascontiguousarray(ids, dtype="<i8"))
    return points, colors, normals, positives, queries, digest.hexdigest()


def validate_inputs(dataset, root, *, scene=None):
    """CPU audit of a whole split or one scene without loading any weights."""
    scenes = _scenes(dataset, scene)
    points = count = 0
    for name, expected in scenes.items():
        xyz, colors, normals, _, queries, _ = _inputs(root, dataset, name, expected)
        if not (xyz.shape == colors.shape == normals.shape) or xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"{name}: unaligned arrays")
        if not all(np.isfinite(a).all() for a in (xyz, colors, normals)):
            raise ValueError(f"{name}: non-finite data")
        points += len(xyz)
        count += len(queries) // STARTS
    return dict(dataset=dataset, scenes=len(scenes), objects=count, points=points)


def _check(record, dataset, name, expected, sha):
    if (record["protocol"] != PROTOCOL or record["dataset"] != dataset
            or record["scene"] != name or record["weights_sha256"] != sha):
        raise ValueError(f"{name}: mismatched dataset, scene, checkpoint or evaluation protocol")
    rows = record["queries"]
    if len(rows) != STARTS * expected[0] or query_hash(rows) != expected[1]:
        raise ValueError(f"{name}: missing, duplicate or incorrect click sequences")
    summarize(rows)


def score(dataset, output, *, scene=None):
    """Reduce per-scene AP trajectories. Incomplete coverage never yields a full score."""
    scenes = _scenes(dataset, scene)
    output = Path(output) / dataset
    sha = for_mode("features").sha256
    records, inputs = [], {}
    elapsed = peak = 0
    for name, expected in scenes.items():
        path = output / "scenes" / f"{name}.json"
        row = json.loads(path.read_text(encoding="utf8"))
        _check(row, dataset, name, expected, sha)
        records.extend(row["queries"])
        inputs[name] = row["input_sha256"]
        elapsed += row["seconds"]
        peak = max(peak, row["peak_cuda_bytes"])
    result = dict(
        protocol=PROTOCOL, dataset=dataset, scene=scene, full_split=scene is None,
        scenes=len(scenes), weights_sha256=sha, grid_m=0.02, seconds=elapsed,
        peak_cuda_bytes=peak, input_sha256=hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        **summarize(records),
    )
    if scene is None:
        _save(output / "metrics.json", result)
    return result


def evaluate(dataset, root, weights, output, *, scene=None, device="cuda", shard=0, shards=1):
    """Extract descriptors and evaluate positive clicks, with resumable scene outputs."""
    scenes = _scenes(dataset, scene)
    if not 0 <= shard < shards <= len(scenes):
        raise ValueError("Expected 0 <= shard < shards <= number of selected scenes")
    selected = list(scenes.items())[shard::shards]
    batch_size = 8 if dataset == "scannet" else 4
    info = for_mode("features")
    verify(Path(weights), info)
    model = None
    out = Path(output) / dataset / "scenes"
    cuda = torch.device(device).type == "cuda"
    previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        for index, (name, expected) in enumerate(selected, 1):
            start = time.perf_counter()
            path = out / f"{name}.json"
            points, colors, normals, targets, queries, digest = _inputs(root, dataset, name, expected)
            sizes = limited_batch_sizes(targets, queries, batch_size)
            if path.exists():
                record = json.loads(path.read_text())
                _check(record, dataset, name, expected, info.sha256)
                if record["input_sha256"] != digest:
                    raise ValueError(f"{name}: input changed. Choose a new output directory.")
                if record.get("query_batch_sizes") != sizes:
                    raise ValueError(f"{name}: query batching changed. Choose a new output directory.")
                continue
            if model is None:
                model = load_encoder(weights, device=device)
                buffers = [v.clone() for v in model.buffers()]
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            native, inverse = encode_scene(
                model, points, colors, normals, scene_id=scene_key(dataset, name)
            )
            if any(not torch.equal(a, b) for a, b in zip(buffers, model.buffers(), strict=True)):
                raise RuntimeError("Encoder buffers changed during frozen inference")
            common, counts = common_cells(center_points(points))
            pooled = pool_features(native, inverse, common, counts)
            del native, inverse
            features = normalize(pooled, device)
            score_queries(features, common, counts, targets, queries, batch_size)
            del features, pooled
            record = dict(
                protocol=PROTOCOL, dataset=dataset, scene=name, weights_sha256=info.sha256,
                input_sha256=digest, points=len(points), cells=len(counts),
                seconds=time.perf_counter() - start, torch_version=str(torch.__version__),
                device=torch.cuda.get_device_name(device) if cuda else str(device),
                peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
                queries=queries,
            )
            if sizes:
                record["query_batch_sizes"] = sizes
            _check(record, dataset, name, expected, info.sha256)
            _save(path, record)
            print(f"{dataset} {index}/{len(selected)} {name} {record['seconds']:.2f}s", flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous
    if shards > 1:
        return dict(dataset=dataset, shard=shard, shards=shards, scenes=len(selected), full_split=False)
    return score(dataset, output, scene=scene)
