"""Small, original point fixtures. No dataset or downloaded weights required."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from loc3d.registry import for_mode
from loc3d.retrieval import data, engine
from loc3d.retrieval.encoder import encode_scene, load_encoder, scene_inputs
from loc3d.retrieval.scoring import (
    common_cells, fixed_clicks, grouped_ap, make_queries, normalize,
    pool_features, query_hash, score_queries, summarize,
)


def test_protocol_and_coverage():
    config = Path(__file__).resolve().parents[1] / "configs/evaluation/retrieval.json"
    registry = json.loads(config.read_text())
    assert registry["protocol"] == engine.PROTOCOL
    assert registry["model"] == for_mode("features").id
    for dataset, ref in registry["reference"].items():
        scenes = data.split(dataset)
        assert len(scenes) == ref["scenes"]
        assert sum(n for n, _ in scenes.values()) == ref["objects"]
        assert ref["rAP@5"] == for_mode("features").reference[f"{dataset}_rAP@5"]
    with pytest.raises(ValueError):
        engine._scenes("scannet", "../other_scene")


def test_clicks_canonical_identity_and_constant_cohort():
    assert fixed_clicks("Area_5/office_test", 0, 2, np.arange(20)) == [
        4, 3, 0, 8, 17, 5, 1, 14, 10, 13, 19, 12, 15, 9, 7, 18, 16, 6, 11, 2
    ]
    queries = make_queries("x", {1: np.arange(20), 2: np.arange(9), 3: np.arange(28)}, 30)
    assert len(queries) == 3 and {q["id"] for q in queries} == {1}
    assert query_hash(queries) == query_hash(list(reversed(queries)))
    with pytest.raises(ValueError):
        fixed_clicks("x", 0, 0, np.zeros(20))


def test_scene0217_deduplication():
    groups = [dict(objectId=i, label="item", segments=[i % 31]) for i in range(62)]
    out = data.scannet_instances("scene0217_00", np.arange(32), groups)
    np.testing.assert_array_equal(out, np.r_[31:62, -1])
    with pytest.raises(ValueError, match="overlapping"):
        data.scannet_instances("scene0000_00", np.arange(32), groups)
    groups[-1]["label"] = "other"
    with pytest.raises(ValueError, match="Unrecognized"):
        data.scannet_instances("scene0217_00", np.arange(32), groups)


@pytest.mark.parametrize("scannetpp", [True, False])
def test_mesh_normals_and_isolated_points(scannetpp):
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 2, 2]], np.float32)
    normals = data.mesh_normals(xyz, np.array([[0, 1, 2]]), scannetpp=scannetpp)
    np.testing.assert_allclose(normals, [[0, 0, 1]] * 3 + [[0, 0, 0]])


def test_scannetpp_keeps_overlapping_instances(tmp_path, monkeypatch):
    name = next(iter(data.split("scannetpp")))
    base = tmp_path / "scannetpp" / "data" / name / "scans"
    base.mkdir(parents=True)
    (base / "segments.json").write_text(json.dumps({"segIndices": list(range(30))}))
    groups = [dict(objectId=i, segments=list(range(i, i+20))) for i in (0, 1)]
    (base / "segments_anno.json").write_text(json.dumps({"segGroups": groups}))
    monkeypatch.setattr(data, "_mesh", lambda _: (np.zeros((30, 3), np.float32),
                        np.zeros((30, 3), np.uint8), np.empty((0, 3), np.int64)))
    *_, targets = data.load_scene(tmp_path, "scannetpp", name)
    assert len(np.intersect1d(*targets.values())) == 19
    assert len(make_queries(name, targets, 30)) == 6


def test_pooling_and_cpu_voxel_order():
    points = np.array([[0, 0, 0], [-.05, .01, 0], [.01, 0, 0], [.12, 0, 0]], np.float32)
    common, counts = common_cells(points)
    np.testing.assert_array_equal(common, [1, 0, 1, 2])
    np.testing.assert_array_equal(counts, [1, 2, 1])
    native = np.array([1, 0, 0, 1])
    out = pool_features(np.eye(2, dtype=np.float32), native, common, counts)
    np.testing.assert_allclose(out, [[1, 0], [0.5, 0.5], [0, 1]])


def test_grouped_ap_ties_and_original_point_weight():
    # The top two cells tie and contain 2/5 positives. The remaining
    # positive has all eight vertices ahead of it or tied with it.
    scores = torch.tensor([[0.8, 0.8, 0.3], [0.1, 0.8, 0.1]])
    counts = torch.tensor([3, 2, 3])
    positive = torch.tensor([[0, 2, 1], [0, 2, 1]])
    result = grouped_ap(scores, counts, positive)
    np.testing.assert_allclose(result.numpy(), [(2 * 2/5 + 3/8)/3, (2 + 3/8)/3])


def test_query_scoring_includes_clicks_and_background():
    common = np.repeat(np.arange(3), [10, 10, 5])
    counts = np.bincount(common)
    features = normalize(np.array([[1, 0], [1, 0], [1, 0]], np.float32), "cpu")
    targets = {0: np.arange(20)}
    rows = make_queries("test", targets, len(common))
    score_queries(features, common, counts, targets, rows, 2)
    np.testing.assert_allclose([q["ap"] for q in rows], 0.8)
    assert summarize(rows)["Hit80"] == 100


def test_reference_batches_limit_padding_without_dropping_queries():
    from loc3d.retrieval.scoring import limited_batch_sizes, query_batches

    targets = {0: range(375000), 1: range(375001), 2: range(750001)}
    rows = [{"id": rid, "start": i} for i, rid in enumerate([0]*4 + [1]*4 + [2]*2)]
    batches = list(query_batches(targets, rows, 4))
    assert [q for batch in batches for q in batch] == rows
    assert limited_batch_sizes(targets, rows, 4) == [4, 3, 1, 1, 1]
    assert limited_batch_sizes(targets, rows[:7], 4) is None
    assert limited_batch_sizes(targets, rows, 1) is None
    with pytest.raises(ValueError, match="positive"):
        list(query_batches(targets, rows, 0))


def test_first_crossing_and_capped_failures():
    scores = [{"ap": v} for v in (
        [.8] + [.1] * 19, [.79] * 19 + [.8], [.2] * 20,
    )]
    result = summarize(scores)
    assert result["objects"] == 1
    assert result["cNoC80"] == pytest.approx(41/3)
    assert result["Hit80"] == pytest.approx(200/3)
    with pytest.raises(ValueError):
        summarize(scores[:-1])


def test_encoder_input_and_rng():
    class Example(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

        def forward(self, xyz, features):
            return SimpleNamespace(scene_tokens=torch.rand(2, 72),
                                   inverse_map=torch.tensor([0, 1, 0]), scene_xyz=xyz[:2])

    xyz = np.array([[1, 2, 3], [3, 4, 5], [1, 2, 3]], np.float32)
    rgb = np.array([[255, 128, 0]] * 3, np.uint8)
    normals = np.array([[0, 2, 0]] * 3, np.float32)
    p, x = scene_inputs(xyz, rgb, normals)
    np.testing.assert_allclose(p[0], [-1, -1, 0])
    np.testing.assert_allclose(x[0], [1, 128/255, 0, 0, 1, 0])
    with pytest.raises(ValueError):
        scene_inputs(xyz, rgb, None)
    model = Example().eval()
    state = torch.random.get_rng_state()
    a, inv = encode_scene(model, xyz, rgb, normals, "room")
    b, _ = encode_scene(model, xyz, rgb, normals, "room")
    assert torch.equal(torch.random.get_rng_state(), state)
    np.testing.assert_array_equal(inv, [0, 1, 0])
    np.testing.assert_array_equal(a, b)


def test_reject_task_checkpoint_before_native_load(tmp_path):
    from safetensors.torch import save_file

    weights = tmp_path / "example.safetensors"
    save_file({"x": torch.ones(1)}, str(weights), metadata={"task": "mask3d"})
    with pytest.raises(ValueError, match="loc3d-encoder"):
        load_encoder(weights, device="cpu")


def test_fresh_scene_resume_and_corruption(tmp_path, monkeypatch):
    name = "sample"
    targets = {0: np.arange(20)}
    xyz = np.arange(90, dtype=np.float32).reshape(30, 3)
    expected = query_hash(make_queries(name, targets, len(xyz)))
    monkeypatch.setattr(engine, "split", lambda _: {name: (1, expected)})
    monkeypatch.setattr(engine, "verify", lambda *args: None)
    monkeypatch.setattr(engine, "load_scene", lambda *args: (xyz, xyz, xyz, targets))
    monkeypatch.setattr(engine, "load_encoder", lambda *args, **kw: torch.nn.Identity())
    monkeypatch.setattr(engine, "encode_scene", lambda *args, **kwargs: (
        np.ones((len(xyz), 72), np.float32), np.arange(len(xyz))))
    result = engine.evaluate("scannet", tmp_path, "sample", tmp_path, device="cpu")
    assert result["full_split"] and result["rAP@20"] == pytest.approx(200/3)
    path = tmp_path / "scannet/scenes/sample.json"
    first = path.stat().st_mtime_ns
    assert engine.evaluate("scannet", tmp_path, "sample", tmp_path, device="cpu") == result
    assert path.stat().st_mtime_ns == first
    row = json.loads(path.read_text())
    path.write_text(json.dumps(dict(row, query_batch_sizes=[2, 1])))
    with pytest.raises(ValueError, match="query batching"):
        engine.evaluate("scannet", tmp_path, "sample", tmp_path, device="cpu")
    row["queries"][1]["clicks"][0] = 100
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="click sequences"):
        engine.score("scannet", tmp_path)


def test_custom_encoder_requires_opt_in(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from loc3d.models import litept_wrapper

    monkeypatch.setattr(litept_wrapper, "LitePTBackbone", lambda **kw: torch.nn.Linear(2, 1))
    weights = tmp_path / "trained.safetensors"
    state = {"weight": torch.ones(1, 2), "bias": torch.zeros(1)}
    save_file(state, str(weights), metadata={"format": "pt", "epoch": "5", "task": "encoder"})
    with pytest.raises(ValueError, match="loc3d-encoder"):
        load_encoder(weights, device="cpu", litept_root=tmp_path)
    model = load_encoder(weights, device="cpu", litept_root=tmp_path, allow_custom=True)
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert torch.equal(model.weight, state["weight"])


def test_normalize_preserves_input_and_float64_similarity():
    from loc3d.retrieval.scoring import unit_features

    features = np.random.default_rng(12).normal(size=(23, 1232)).astype(np.float32)
    original = features.copy()
    values = unit_features(features, "cpu").double()
    expected = values / torch.linalg.vector_norm(values, dim=1, keepdim=True)
    assert torch.equal(normalize(features, "cpu"), expected)
    assert np.array_equal(original, features)
