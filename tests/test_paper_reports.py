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
    with pytest.raises(ValueError, match="click simulator"):
        paper.compare("12/s3dis/loc3d", [report])
    recipe["click_distance"] = "dense"
    assert paper.compare("12/s3dis/loc3d", [report])["NoC@90"]["delta"] == 0
    with pytest.raises(ValueError):
        paper.compare("4/s3dis/loc3d/frozen/agile3d", [report])
    recipe["dataset"] = "scannetpp"
    report["objects"] = 2661
    with pytest.raises(ValueError, match="blocked_4096"):
        paper.compare("12/scannetpp/loc3d", [report])
    recipe["click_distance"] = "blocked_4096"
    assert paper.compare("12/scannetpp/loc3d", [report])["NoC@90"]["value"] == 11.9
    with pytest.raises(ValueError, match="model"):
        paper.compare("12/scannetpp/segment3d", [report])
    recipe.update(click_distance="dense_then_blocked_4096", dense_episodes=1914)
    assert paper.compare("12/scannetpp/loc3d", [report])["NoC@90"]["value"] == 11.9
    recipe["comparison"] = "segment3d"
    with pytest.raises(ValueError, match="episode count"):
        paper.compare("12/scannetpp/segment3d", [report])
    recipe["dense_episodes"] = 1882
    assert paper.compare("12/scannetpp/segment3d", [report])["NoC@90"]["value"] == 11.9
    recipe["comparison"] = "utonia"
    with pytest.raises(ValueError, match="episode count"):
        paper.compare("12/scannetpp/utonia", [report])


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


def test_mask_display_rules_are_separate_from_average_precision():
    import numpy as np
    import torch

    spec = importlib.util.spec_from_file_location("instances", ROOT / "reproduce/instances.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    logits = torch.full((4, 200), -1.0)
    logits[0, :150] = 2
    logits[1, 50:] = 1
    logits[1, 99] = 5
    logits[2] = logits[0]
    logits[3, :99] = 10
    obj = torch.tensor([[3.0, -3.0]]).repeat(4, 1)
    pred = {"mask_logits": logits, "object_logits": obj}
    # The first two masks have IoU exactly 0.5. Drop the duplicate and the tiny mask.
    early = demo.display(pred, 6)
    assert early["query_indices"].tolist() == [0, 1]
    assert early["instance"].tolist() == [1] * 150 + [2] * 50
    # Query 1 has a lower overall score but wins the overlap at vertex 99.
    logits[1, 50:] = 1.8
    logits[1, 99] = 5
    gallery = demo.display(pred, 11)
    assert gallery["query_indices"].tolist() == [0, 1]
    assert np.flatnonzero(gallery["instance"] != early["instance"]).tolist() == [99]
    logits.fill_(-1)
    assert not demo.display(pred, 11)["instance"].any()
    assert not demo.display(pred, 6)["query_indices"].size


def test_figure10_resets_queries_and_lifts_clicks_to_all_vertices():
    import numpy as np
    import torch

    spec = importlib.util.spec_from_file_location("figure10", ROOT / "reproduce/figure10.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    events = []

    class Decoder:
        max_click_events = 20

        def __call__(self, features, xyz, *, clicks, click_times):
            events.append((clicks, click_times))
            return {"pred_masks": torch.tensor([[2, 1], [1, 2], [2, 1]])}

    masks = replay.decode(Decoder(), None, None, np.array([0, 0, 1, 1, 2]), [(1, -2), (4,)])
    assert masks.tolist() == [[True, True, False, False, False], [False, False, True, True, True]]
    assert events[0] == ({0: [1], 1: [0]}, {0: [1], 1: [0]})
    assert events[1] == ({0: [], 1: [2]}, {0: [], 1: [0]})


def test_figure12_interactive_and_automatic_outputs(tmp_path):
    import numpy as np
    import torch

    spec = importlib.util.spec_from_file_location("figure12", ROOT / "reproduce/figure12.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    xyz = np.repeat([[1, 2, 3], [2, 3, 4], [3, 4, 5]], 100, axis=0).astype("f")
    data = dict(coord=xyz, color=np.zeros_like(xyz, dtype="u1"), normal=np.zeros_like(xyz))
    target = (xyz[:, 0] == 1).astype("i8")
    path = tmp_path / "points.npz"
    np.savez(path, **data, label=target)
    row = dict(path=path.name, sha256=demo.sha(path), scene="test", object_id="0")

    class Interactive:
        def encode_batch(self, grid, xyz, features, offsets):
            return [features], [xyz]

        def decode(self, tokens, xyz, clicks, times):
            return {"pred_masks": torch.tensor([[0, 1], [1, 0], [1, 0]])}

    fields = demo.interactive(Interactive(), tmp_path, row, "cpu")
    assert fields["first_click"] == 0
    assert np.array_equal(fields["masks"], np.stack([target, target]))
    assert fields["iou"].tolist() == [1, 1]

    class Automatic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Identity()

        def forward(self, xyz, features, ids):
            return [{
                "object_logits": torch.tensor([[4, -4], [4, -4], [-4, 4]]),
                "mask_logits": torch.tensor([[1, 1, -2], [-2, 4, -2], [-2, -2, 1]]),
            }]

    np.savez(path, **data, instance=np.repeat([12, 18, 0], 100))
    tile = dict(folder=".", scene="test", objects=2, sha256=demo.sha(path))
    fields = demo.automatic(Automatic(), tmp_path, tile, "cpu")
    assert fields["query_indices"].tolist() == [1, 0]
    assert fields["colors"].tolist() == [2, 1]
    assert np.array_equal(fields["instance"], fields["target"])
    other = demo.display(np.array([1, 0]), np.array([[False, True]]), [{"score": 0.5, "query_id": 0}])
    assert other["instance"].tolist() == [0, 2]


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
