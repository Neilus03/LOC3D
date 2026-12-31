"""The rounded paper references cover every quantitative row. Smoke reports are excluded."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paper", ROOT / "reproduce/paper.py")
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)


def retrieval(dataset):
    card = json.loads((ROOT / "reproduce/references.json").read_text())["models"]["loc3d-encoder-e150"]
    return dict(dataset=dataset, grid_m=0.02, full_split=True, **card["metrics"][dataset])


def downstream(mask=False, points=20, percent=None):
    val = (paper.SPLITS / "scannet_val.txt").read_text().split()
    if mask:
        return dict(
            state_unchanged=True,
            epoch=600,
            data_identity=dict(scenes=val),
            normalization_policy="eval",
            metrics=dict(raw_queries=dict(AP=0.372, AP50=0.611, AP25=0.83)),
        )
    order = (paper.SPLITS / "scannet_limited_seed42.txt").read_text().split()
    train = dict(scenes=val + order[: percent * 12]) if percent else dict(sparse=dict(budget=points))
    return dict(
        state_unchanged=True,
        epoch=1100,
        evaluation_data=dict(scenes=val),
        training_data=train,
        multi_object={"IoU@5": 0.695, "IoU@10": 0.746, "backbone_batchnorm_policy": "eval"},
    )


def test_paper_inventory():
    rows = paper.references()
    assert len(rows) == 152 and sum(map(len, rows.values())) == 467
    assert {int(r.split("/")[0]) for r in rows} == set(range(1, 15)) - {7, 9}
    for dataset in paper.COVERAGE:
        report = retrieval(dataset)
        for metric, diff in paper.compare(f"1/{dataset}/loc3d", [report]).items():
            assert abs(diff["delta"]) < (0.005 if metric == "cNoC80" else 0.05)
    with pytest.raises(ValueError):
        paper.compare("8/mask", [dict(retrieval("scannet"), trials=3)])
    with pytest.raises(ValueError):
        paper.compare("8/mask", [dict(retrieval("scannet"), Hit80=float("nan"))])


def test_objective_reports():
    values = {
        "objects": 7966,
        "trials": 23898,
        "cluster_objects": 7966,
        "rAP@5": 75.49,
        "rAP@10": 81.42,
        "rAP@20": 85.92,
        "mIoU": 35.677,
    }
    report = dict(
        probe="objective", dataset="scannet", full_split=True, inputs=312, metrics={"scannet200": values}
    )
    assert paper.compare("5/scannet200/contrastive", [report])["mIoU"]["delta"] == pytest.approx(-0.023)
    values["cluster_objects"] += 1
    with pytest.raises(ValueError):
        paper.compare("5/scannet200/contrastive", [report])


def test_annotation_budget_and_aggregate():
    dense = [downstream(percent=k) for k in (1, 5, 10, 20)]
    sparse = [downstream(points=k) for k in (20, 50, 100, 200)]
    with pytest.raises(ValueError):
        paper.compare("2/loc3d/frozen/20pts", [sparse[1]])
    assert paper.compare("2/loc3d/frozen/1pct", dense[:1])["IoU@5"]["delta"] == pytest.approx(0.0)
    reports = [retrieval(d) for d in paper.COVERAGE] + [downstream(True)] + dense + sparse
    assert paper.compare("6/projection", reports)["agile3d"]["value"] == pytest.approx(69.5)
    reports[-1] = reports[-2]
    with pytest.raises(ValueError):
        paper.compare("6/projection", reports)
    with pytest.raises(ValueError):
        paper.compare("3/loc3d/joint", [downstream(True)])


def test_transfer_reports():
    recipe = dict(dataset="kitti360", task="mask3d", mode="frozen", epochs=600, smoke=False)
    report = dict(
        recipe=recipe, scenes=3617, objects=4248, metrics=dict(AP=43.7834, AP50=56.09, AP25=64.16)
    )
    assert paper.compare("14/loc3d/mask3d", [report])["AP"]["delta"] == pytest.approx(0.0034)
    for override in ({"smoke": True}, {"dataset": "scannetpp"}, {"mode": "joint"}, {"epochs": 2}):
        with pytest.raises(ValueError):
            paper.compare("14/loc3d/mask3d", [dict(report, recipe=dict(recipe, **override))])
    recipe.update(dataset="s3dis", task="agile3d", epochs=0, source="scannet")
    report.update(
        objects=2330,
        metrics={"IoU@5": 76.5, "IoU@10": 84.3, "IoU@15": 86.7, "NoC@80": 6.7, "NoC@90": 11.9},
    )
    assert paper.compare("12/s3dis/loc3d", [report])["NoC@90"]["delta"] == 0
    with pytest.raises(ValueError):
        paper.compare("4/s3dis/loc3d/frozen/agile3d", [report])


def test_frozen_probes():
    parts = dict(AP=64.1, AUROC=59.4, parts=1445, matched_parts=1434)
    report = dict(scenes=42, full_split=True, metrics=dict(xyz=parts))
    assert paper.compare("11/xyz", [report])["AP"]["delta"] == 0
    report.update(metrics=dict(pairs=4610, scenes=311, AP=92.84, AUROC=91.4))
    assert paper.compare("10/loc3d", [report])["AP"]["delta"] == pytest.approx(0.04)
    report.update(
        with_clip=False, scenes=312, train_scenes=1201, masks=13480, mIoU=dict(gt=61.2, pred=53.3)
    )
    assert paper.compare("13/3d", [report])["gt"]["delta"] == 0
    with pytest.raises(ValueError):
        paper.compare("13/3d_clip", [report])


def test_ward_splits_share_one_surface_tree_and_keep_larger_child_color():
    import numpy as np

    spec = importlib.util.spec_from_file_location("figure9", ROOT / "reproduce/figure9.py")
    figure9 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figure9)
    # Two disconnected mesh components. A token has two original vertices, one outside the object.
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]])
    inverse = np.array([0, 1, 2, 3, 4, 5, 0, 5, 5])
    faces = np.array([[0, 1, 2], [3, 4, 5], [1, 2, 6], [3, 5, 7]])
    result = figure9.hierarchy(np.eye(6), inverse, xyz, faces, np.array([0, 1, 2, 3, 4, 5, 7, 8]))
    assert result["merges"].shape == (5, 3)
    assert len(result["vertex_to_leaf"]) == 8
    for level in [2, 3, 4, 6]:
        assert np.array_equal(np.unique(result[f"k{level}"]), np.arange(level))
    for parent, child in [(2, 3), (3, 4), (4, 6)]:
        a, b = result[f"k{parent}"], result[f"k{child}"]
        for label in range(child):
            assert len(np.unique(a[b == label])) == 1
            if label < parent:
                assert np.all(a[b == label] == label)
    with pytest.raises(ValueError, match="cuts"):
        figure9.hierarchy(np.eye(6), inverse, xyz, faces, np.array([0, 1]))


def test_gallery_panels_and_overlap():
    import numpy as np

    spec = importlib.util.spec_from_file_location("gallery", ROOT / "reproduce/gallery.py")
    gallery = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gallery)
    assert len(gallery.SCENES) == 22
    assert len({s["box"]["window"] for s in gallery.SCENES.values() if "box" in s}) == 5
    selected = np.loadtxt(ROOT / "reproduce/figure2.csv", delimiter=",", dtype=int)
    assert selected.shape == (6, 28) and len(np.unique(selected)) == 168
    # A vertex shared between two masks is a single input with two GT memberships.
    x = np.eye(3, dtype="f")
    inverse = np.array([0, 0, 0, 1, 1, 1, 2])
    objects = {7: np.array([0, 1, 2]), 10: np.array([2, 3, 4, 5])}
    for dataset in ("scannetpp", "kitti360"):
        result = gallery.clusters(x, inverse, objects, False, dataset, "cpu")
        assert result["matched"].tolist() == [0, 0, 0, 1, 1, 1, -1]
        assert result["object_ids"] == [7, 10]
    full = gallery.clusters(x, inverse, objects, True, "scannet", "cpu")
    assert full["cluster"][-1] >= 0 and full["matched"][-1] == -1
    scores, colors = gallery.pca(x)
    np.testing.assert_allclose(scores.mean(0), 0, atol=1e-6)
    assert np.all((colors >= 0) & (colors <= 1))
