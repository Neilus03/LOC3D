"""Tables 1, 5, 6, 8 and 10. Frozen, full-scene evaluation of a custom encoder or baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from loc3d.evaluation.feature_diagnostics import match_clusters, metrics
from loc3d.probes import pairs
from loc3d.probes.segmentation import spherical_kmeans
from loc3d.probes.sources import FeatureSource, arguments
from loc3d.retrieval.data import scene_key
from loc3d.retrieval.encoder import center_points
from loc3d.retrieval.engine import _inputs, _save, _scenes
from loc3d.retrieval.scoring import (
    common_cells,
    limited_batch_sizes,
    normalize,
    pool_features,
    query_hash,
    score_queries,
    summarize,
    unit_features,
)

SEEDS = range(20261010, 20261015)


@torch.inference_mode()
def foreground(features, common, instances):
    """Oracle K. Fit once per occupied foreground cell and match on unambiguous vertices."""
    objects = []
    hits = np.zeros(len(common), np.int32)
    truth = np.full(len(common), -1, np.int32)
    for rid, ids in sorted(instances.items()):
        if len(ids) < 5 or len(common) - len(ids) < 5:
            continue
        truth[ids] = len(objects)
        hits[ids] += 1
        objects.append({"raw_id": int(rid)})
    keep = hits == 1
    cells, local = np.unique(common[keep], return_inverse=True)
    x = features[torch.as_tensor(cells, device=features.device)]
    best = None
    for seed in SEEDS:
        labels, _, record = spherical_kmeans(x, len(objects), seed, max_iter=100, tol=1e-6)
        quality = record["mean_cosine_to_center"]
        if best is None or quality > best[0]:
            best = quality, seed, labels
    quality, seed, labels = best
    aligned, _, _ = match_clusters(labels[local], truth[keep], objects)
    result = metrics(aligned, truth[keep], objects)
    return dict(
        objects=len(objects),
        fit_cells=len(cells),
        points=len(local),
        seed=seed,
        mean_cosine=quality,
        macro_iou=result["macro_iou"],
    )


def reduce_records(probe, records, full):
    if probe == "pairs":
        rows = [p for rec in records for p in rec["pairs"]]
        if not rows and not full:
            return {"pairs": 0, "scenes": 0}
        result = pairs.summarize(rows)
        if full and (result["pairs"], result["scenes"]) != (4610, 311):
            raise ValueError("Incorrect directed pair coverage")
        return result
    result = {}
    for key in records[0]["cohorts"]:
        cohorts = [rec["cohorts"][key] for rec in records]
        summary = summarize([q for cohort in cohorts for q in cohort["queries"]])
        if probe == "objective":
            summary["mIoU"] = 100 * float(np.mean([c["clustering"]["macro_iou"] for c in cohorts]))
            summary["cluster_objects"] = sum(c["clustering"]["objects"] for c in cohorts)
            if (
                full
                and summary["cluster_objects"]
                != {"scannet": 10357, "scannet200": 7966, "scannetpp": 5304, "s3dis": 2348}[key]
            ):
                raise ValueError(f"{key}: incorrect foreground cohort")
        result[key] = summary
    return result


def query_batch_size(dataset, comparison, probe="retrieval"):
    """Match the original cosine product shape, which can affect exact score ties."""
    if dataset == "scannet" or probe == "objective":
        return 8
    if comparison in {"segment3d", "unscene3d", "mosaic3d"}:
        return 1
    return 4


def run(args):
    dataset, probe = args.dataset, args.probe
    if probe == "pairs" and dataset != "scannet":
        raise ValueError("Same-category pairs require ScanNet")
    if dataset == "scannet" and probe != "retrieval" and args.raw is None:
        raise ValueError("Supply --raw with scans/ and scannetv2-labels.combined.tsv")
    scenes = _scenes(dataset, args.scene)
    source = FeatureSource(args)
    batch_size = getattr(args, "query_batch_size", None)
    if batch_size is None:
        batch_size = query_batch_size(dataset, source.comparison, probe)
    elif source.comparison or probe == "pairs" or batch_size < 1:
        raise ValueError(
            "--query-batch-size requires a positive size and --features or --weights for retrieval or objective"
        )
    out = args.output / dataset / probe
    records = []
    for name, expected in scenes.items():
        path = out / "scenes" / (name + ".json")
        xyz, rgb, normals, targets, queries, digest = _inputs(args.root, dataset, name, expected)
        contract = dict(
            version=1,
            dataset=dataset,
            probe=probe,
            scene=name,
            input_sha256=digest,
            source_sha256=source.digest(name),
        )
        # Older records always used eight queries on ScanNet and four elsewhere.
        if batch_size != query_batch_size(dataset, None):
            contract["query_batch_size"] = batch_size
        if probe != "pairs" and (sizes := limited_batch_sizes(targets, queries, batch_size)):
            contract["query_batch_sizes"] = sizes
        if source.pointins_dataset:
            contract["pointins_pooling"] = "table1-v1"
        ids = {q["id"] for q in queries}
        groups = {dataset: targets}
        if dataset == "scannet" and probe != "retrieval":
            categories, subset = pairs.annotation_groups(args.raw, name)
            groups[dataset] = {rid: targets[rid] for rid in sorted(ids)}
            groups["scannet200"] = {rid: targets[rid] for rid in sorted(ids & subset)}
            contract["labels_sha256"] = hashlib.sha256(
                json.dumps([categories, sorted(subset)], sort_keys=True).encode()
            ).hexdigest()
        if path.exists():
            record = json.loads(path.read_text())
            if record["contract"] != contract:
                raise ValueError(
                    f"{name}: changed data, model or scoring protocol, choose a new output folder"
                )
            source.observe(record["model"])
        else:
            native, inverse = source.extract(name, xyz, rgb, normals, scene_key(dataset, name))
            common, counts = common_cells(center_points(xyz))
            pooled = pool_features(native, inverse, common, counts)
            del native, inverse
            record = dict(contract=contract, model=source.signature)
            if probe == "pairs":
                f = normalize(pooled, args.device)
                record["pairs"] = pairs.evaluate(name, xyz, groups[dataset], categories, f, common)
                del f
            else:
                score_queries(
                    normalize(pooled, args.device),
                    common,
                    counts,
                    targets,
                    queries,
                    batch_size,
                )
                record["cohorts"] = {}
                if probe == "objective":
                    x = unit_features(pooled, args.device)
                for cohort, mask in groups.items():
                    values = {"queries": [q for q in queries if q["id"] in mask]}
                    if probe == "objective":
                        values["clustering"] = foreground(x, common, mask)
                    record["cohorts"][cohort] = values
                if probe == "objective":
                    del x
            del pooled
            _save(path, record)
        if probe != "pairs":
            if record["cohorts"].keys() != groups.keys():
                raise ValueError(f"{name}: missing cohort")
            for key, mask in groups.items():
                saved = record["cohorts"][key]["queries"]
                if query_hash(saved) != query_hash([q for q in queries if q["id"] in mask]):
                    raise ValueError(f"{name}: changed click identities")
        records.append(record)
        print(f"{dataset} {len(records)}/{len(scenes)} {name}", flush=True)
    full = args.scene is None
    summary = dict(
        probe=probe,
        dataset=dataset,
        model=source.signature,
        full_split=full,
        inputs=len(scenes),
        metrics=reduce_records(probe, records, full),
    )
    if full:
        if probe == "pairs":
            _save(out / "pairs.json", [row for rec in records for row in rec["pairs"]])
        _save(out / "metrics.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", choices=["retrieval", "objective", "pairs"])
    p.add_argument("--dataset", required=True, choices=["scannet", "scannetpp", "s3dis"])
    p.add_argument("--root", type=Path, required=True, help="Same input root as loc3d.retrieval")
    p.add_argument("--raw", type=Path, help="Raw ScanNet root for the ScanNet200 subset and pairs")
    p.add_argument("--scene", help="Run one validation scene without reporting a full-split score")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--query-batch-size",
        type=int,
        help="Maximum queries per cosine product for --features or --weights (automatic for --comparison)",
    )
    arguments(p)
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    print(json.dumps(run(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
