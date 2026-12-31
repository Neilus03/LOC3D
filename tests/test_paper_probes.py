"""Small fixtures for the frozen comparisons and their different scoring supports."""

import argparse
import json

import numpy as np
import pytest
import torch
from loc3d.probes import benchmark, pairs, parts
from loc3d.probes.part_metrics import pair_auc, parent_annotations, point_labels, weighted_ap
from loc3d.probes.sources import load_external
from loc3d.retrieval.scoring import make_queries, query_hash
from loc3d.runtime.config import preset


def test_external_order_and_map(tmp_path):
    path = tmp_path / "scene.npz"
    xyz = np.arange(18).reshape(6, 3)
    np.savez(path, model_id="baseline-1", xyz=xyz, features=np.eye(3), inverse=np.arange(6) // 2)
    identity, x, inv = load_external(path, xyz)
    assert identity == "baseline-1" and x.dtype == np.float32 and inv.dtype == np.int64
    with pytest.raises(ValueError, match="coordinates"):
        load_external(path, xyz[::-1])
    np.savez(path, model_id="baseline-1", xyz=xyz, features=np.eye(3), inverse=np.arange(6))
    with pytest.raises(ValueError, match="index"):
        load_external(path, xyz)


def test_foreground_excludes_ambiguous_vertices_and_background():
    ids = {10: np.arange(7), 20: np.arange(6, 13), 30: np.array([14])}
    x = torch.eye(2).repeat_interleave(8, dim=0)
    x[7] = x[8]
    record = benchmark.foreground(x, np.arange(16), ids)
    assert record["objects"] == 2 and record["points"] == record["fit_cells"] == 12
    assert record["macro_iou"] == 1 and record["seed"] == 20261010


@pytest.mark.parametrize("dataset", ["s3dis", "scannetpp"])
def test_comparison_query_batch_sizes(dataset):
    assert benchmark.query_batch_size(dataset, None, "objective") == 8
    for method in ("mosaic3d", "segment3d", "unscene3d"):
        assert benchmark.query_batch_size(dataset, method) == 1
        assert benchmark.query_batch_size("scannet", method) == 8
    for method in ("sonata", "concerto", "utonia", "pointins", None):
        assert benchmark.query_batch_size(dataset, method) == 4
        assert benchmark.query_batch_size("scannet", method) == 8


def test_objective_includes_small_target_for_clustering_only(tmp_path, monkeypatch):
    name = "room"
    folder = tmp_path / "s3dis/Area_5" / name
    folder.mkdir(parents=True)
    xyz = np.zeros((49, 3), np.float32)
    xyz[:, 0] = np.arange(49) * 0.1
    labels = np.repeat([1, 2, 3], [20, 20, 9])
    targets = {rid: np.flatnonzero(labels == rid) for rid in [1, 2, 3]}
    for k, array in dict(
        coord=xyz, color=np.ones_like(xyz), normal=np.ones_like(xyz), instance=labels
    ).items():
        np.save(folder / k, array)
    queries = make_queries("Area_5/room", targets, len(xyz))
    monkeypatch.setattr("loc3d.retrieval.data.split", lambda dataset: {name: (2, query_hash(queries))})
    monkeypatch.setattr(benchmark, "_scenes", lambda *a: {name: (2, query_hash(queries))})
    archive = tmp_path / "room.npz"
    np.savez(archive, xyz=xyz, features=np.eye(3), inverse=labels - 1, model_id="toy")
    args = argparse.Namespace(
        root=tmp_path,
        output=tmp_path / "results",
        scene=name,
        probe="objective",
        dataset="s3dis",
        features=tmp_path,
        weights=None,
        device="cpu",
        raw=None,
    )
    report = benchmark.run(args)
    assert not report["full_split"] and report == benchmark.run(args)
    row = report["metrics"]["s3dis"]
    assert row["objects"] == 2 and row["cluster_objects"] == 3
    assert row["rAP@5"] == 100 and row["mIoU"] == 100
    assert not list(args.output.rglob("metrics.json"))
    contract = json.loads(next(args.output.rglob("scenes/*.json")).read_text())["contract"]
    assert contract["query_batch_size"] == 8
    args.query_batch_size = 1
    with pytest.raises(ValueError, match="scoring protocol"):
        benchmark.run(args)
    args.query_batch_size = 0
    with pytest.raises(ValueError, match="positive size"):
        benchmark.run(args)
    args.query_batch_size = None
    np.savez(archive, xyz=xyz, features=np.eye(3), inverse=labels - 1, model_id="other")
    with pytest.raises(ValueError, match="changed"):
        benchmark.run(args)


def test_category_and_scannet200_membership(tmp_path):
    (tmp_path / "scannetv2-labels.combined.tsv").write_text(
        "id\traw_category\tcategory\n1163\tstick\tobject\n1\twall\twall\n2\tchair\tchair\n41\tceiling\tceiling\n"
    )
    folder = tmp_path / "scans/room"
    folder.mkdir(parents=True)
    groups = [
        dict(objectId=i, label=label)
        for i, label in enumerate(["stick", "wall", "ceiling", "chair", "unlisted"])
    ]
    (folder / "room.aggregation.json").write_text(json.dumps(dict(segGroups=groups)))
    categories, ids = pairs.annotation_groups(tmp_path, "room")
    assert ids == {2, 3} and categories[0] == "object" and categories[4] == "raw:unlisted"


def test_directed_nearest_tie_excludes_clicked_vertices():
    xyz = np.repeat(np.array([[0.03, 0, 0], [0.03, 0, 0], [0.03, 0, 0], [2.0, 0, 0]]), 6, axis=0)
    ids = {i: np.arange(6 * i, 6 * i + 6) for i in [2, 1, 0, 3]}
    names = dict.fromkeys(ids, "chair")
    assert pairs.pairs(xyz, ids, names) == [(0, 0.0, 1), (1, 0.0, 0), (2, 0.0, 0)]
    result = pairs.evaluate("s", xyz, ids, names, torch.ones((1, 1)), np.zeros(len(xyz), np.int64))
    assert len(result) == 3
    # With all scores tied, only 1 of 7 remaining vertices is positive.
    assert all(np.isclose(r["ap"], 1 / 7) and r["auroc"] == 0.5 for r in result)
    second = [dict(r, ap=r["ap"] - 0.1) for r in result]
    assert pairs.difference(result, second)["interval_95"] == pytest.approx([10, 10])
    with pytest.raises(ValueError, match="different pairs"):
        pairs.difference(result, second[:-1])


def test_part_annotation_ambiguity_and_purity():
    a = [
        dict(partId=7, label="door.1.2", vertIndices=[0, 1, 2]),
        dict(partId=8, label="handle.1.2.2_1", vertIndices=[2, 3]),
        dict(partId=9, label="unknown.4.1.1", vertIndices=[4]),
    ]
    selected, ignored = parent_annotations(a)
    labels, parents = point_labels(a, selected, 6)
    assert labels.tolist() == [7, 7, -2, 8, -3, -1]
    assert parents.tolist() == [0, 0, 0, 0, -3, -1] and len(ignored) == 1
    assert weighted_ap([1, 1], [3, 0], [0, 2]) == 0.6
    assert pair_auc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_part_retrieval_and_controls():
    xyz = np.zeros((40, 3), np.float32)
    xyz[:, 0] = np.arange(40) * 0.06
    a = [
        dict(partId=0, label="door.1.2", vertIndices=list(range(20))),
        dict(partId=1, label="handle.1.2.2", vertIndices=list(range(20, 40))),
    ]
    records = parts.evaluate(
        "s", xyz, np.ones_like(xyz), a, (np.eye(2, dtype=np.float32), np.arange(40) // 20)
    )
    assert len(records) == 10
    metrics = parts.aggregate(records, "features")
    assert metrics["AP"] == 100 and metrics["parts"] == 2 and metrics["matched_parts"] == 0
    assert parts.aggregate(records, "rgb")["AP"] == pytest.approx(100 * 19 / 39)
    assert len(set(preset("splits/articulate3d_val.txt").read_text().split())) == 42
    assert parts.summarize({"s": metrics})["AUROC"] is None
    with pytest.raises(ValueError, match="part queries"):
        parts.aggregate(records[:-1], "features")


def test_original_scene_extractor_still_validates_arrays():
    from loc3d.probes.features import extract_native_features

    with pytest.raises(ValueError, match="ordered points"):
        extract_native_features({}, np.ones((2, 3)), np.ones((2, 3)), np.ones((3, 3)), device="cpu")
