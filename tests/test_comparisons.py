"""Checks for the optional encoders without their external source trees or weights."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from loc3d.models.backbones import TASK_COMPARISONS, comparison_config
from loc3d.models.sparse_comparison import SparseEncoder, load_sparse, reorder, source_package
from loc3d.probes.comparisons import multiscale, pointins_inputs, seeded
from loc3d.runtime.config import load_config, preset
from loc3d.tasks.contracts import model_contract


@pytest.mark.parametrize("name", TASK_COMPARISONS)
def test_task_identity(name):
    for task in ("mask3d", "agile3d"):
        config = load_config(preset(f"tasks/{task}.yaml"), expand_env=False)
        if name == "mosaic3d" and task == "agile3d":
            with pytest.raises(ValueError):
                comparison_config(config, name)
            continue
        comparison_config(config, name)
        assert model_contract(config)["backbone"] == name
        assert model_contract(config)["direct_inputs"]
        if task == "agile3d":
            assert config["model"]["feature_dim"] == TASK_COMPARISONS[name]


def test_package_restoration(tmp_path, monkeypatch):
    sentinel = object()
    monkeypatch.setitem(sys.modules, "models", sentinel)
    (tmp_path / "models").mkdir()
    with pytest.raises(ImportError), source_package(tmp_path, "models"):
        assert sys.modules["models"] is not sentinel
        sys.modules["models.unrelated"] = object()
        raise ImportError()
    assert sys.modules["models"] is sentinel
    assert "models.unrelated" not in sys.modules


@pytest.mark.parametrize("name", ["segment3d", "unscene3d", "mosaic3d"])
def test_wrong_checkpoint_rejected_before_loading(name, tmp_path):
    wrong = tmp_path / "wrong.ckpt"
    wrong.write_bytes(b"no")
    with pytest.raises(ValueError, match="SHA-256"):
        load_sparse(name, tmp_path, wrong)


def test_bijective_grid_mapping():
    grid = torch.arange(12).reshape(4, 3).int()
    features = torch.randn((4, 96), requires_grad=True)
    perm = torch.tensor([3, 0, 2, 1])
    restored = reorder(grid, grid[perm], features[perm])
    torch.testing.assert_close(restored, features)
    restored.sum().backward()
    assert (features.grad == 1).all()
    with pytest.raises(ValueError):
        reorder(grid, grid[[0, 0, 2, 3]], features)


@pytest.mark.parametrize("frozen", [True, False])
def test_pooling_never_merges_scenes(frozen, monkeypatch):
    from loc3d.models import sparse_comparison as sparse

    monkeypatch.setattr(sparse, "load_sparse", lambda *args: torch.nn.Linear(3, 96, bias=False))
    model = SparseEncoder(
        "segment3d", dict(source_root=None, checkpoint=None), frozen=frozen, grid_size=0.05
    )
    monkeypatch.setattr(model, "encode_grid", lambda grid, rgb: model.model(rgb))
    model.train()
    assert model.training != frozen
    points = torch.tensor(
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.06, 0.0, 0.0], [0.13, 0.0, 0.0]]
    ).repeat(2, 1)
    feat = torch.stack([torch.full((6,), 0.25)] * 4 + [torch.ones(6)] * 4)
    offsets = torch.tensor([4, 8])
    result = model(points, feat, point_offsets=offsets)
    assert result.finest_offsets.tolist() == [3, 6]
    assert result.original_to_finest.tolist() == [0, 0, 1, 2, 3, 3, 4, 5]
    assert result.memory_channels == (96,) * 4
    for level in result.memory_levels:
        a, b = level.offsets.tolist()
        assert a * 2 == b
        torch.testing.assert_close(level.features[:a] * 4, level.features[a:])
    assert result.finest_features.requires_grad != frozen
    if not frozen:
        result.memory_levels[0].features.sum().backward()
        assert model.model.weight.grad.abs().sum() > 0


def test_pointins_and_exact_ptv3_mapping():
    xyz = np.asarray([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.1, 0.0, 0.0]], np.float32)
    data, inverse = pointins_inputs(xyz, np.ones((3, 6), np.float32), "cpu")
    assert inverse.tolist() == [0, 0, 1] and data["feat"].shape == (2, 9)

    class Point(dict):
        __getattr__ = dict.__getitem__

    fine = Point(feat=torch.tensor([[1.0], [2.0]]))
    coarse = Point(
        feat=torch.tensor([[3.0, 4.0]]), pooling_parent=fine, pooling_inverse=torch.tensor([0, 0])
    )
    _, feat = multiscale(coarse, (1, 2))
    assert feat.tolist() == [[1.0, 3.0, 4.0], [2.0, 3.0, 4.0]]
    coarse.pooling_inverse[1] = 1
    with pytest.raises(ValueError):
        multiscale(coarse, (1, 2))


def test_scene_seeding_restores_streams():
    import random

    random.seed(12)
    before = random.getstate(), np.random.get_state(), torch.get_rng_state()

    def sequence():
        with seeded("scene", torch.device("cpu")):
            return random.random(), np.random.rand(), torch.rand(()).item()

    assert sequence() == sequence()
    assert before[0] == random.getstate()
    assert np.array_equal(before[1][1], np.random.get_state()[1])
    assert torch.equal(before[2], torch.get_rng_state())


def test_unscene_quantizer_receives_contiguous_coordinates(monkeypatch):
    from loc3d.models import sparse_comparison

    def quantize(coordinates, return_index, return_inverse):
        assert coordinates.is_contiguous() and return_index and return_inverse
        return coordinates[[0, 2]], torch.tensor([0, 2]), torch.tensor([0, 0, 1])

    me = SimpleNamespace(utils=SimpleNamespace(sparse_quantize=quantize))
    monkeypatch.setitem(sys.modules, "MinkowskiEngine", me)
    monkeypatch.setattr(sparse_comparison, "load_sparse", lambda *args: torch.nn.Identity())
    model = SparseEncoder(
        "unscene3d", dict(source_root=None, checkpoint=None), frozen=True, grid_size=0.02
    )
    monkeypatch.setattr(model, "encode_grid", lambda grid, rgb: rgb)
    xyz = torch.tensor([[0.0, 0.01, 0.02], [0.0] * 3, [0.0] * 3]).T
    assert not xyz.is_contiguous()
    values, inverse = model.native(xyz, torch.eye(3))
    assert inverse.tolist() == [0, 0, 1]
    torch.testing.assert_close(values, torch.eye(3)[[0, 2]])


def test_pointins_retrieval_replays_original_streams(monkeypatch):
    from loc3d.probes import comparisons
    from loc3d.retrieval.data import split

    original = torch.get_rng_state()
    monkeypatch.setattr(comparisons, "load", lambda *args: (torch.rand(7), None))
    model, orders = comparisons.pointins_retrieval({}, "cpu", "scannet")
    assert torch.equal(original, torch.get_rng_state())
    generator = torch.Generator().manual_seed(20261110)
    assert torch.equal(model, torch.rand(7, generator=generator))
    scenes = list(split("scannet"))
    expected = {}
    for i, scene in enumerate(scenes):
        if i > 1:
            for _ in range(4):
                torch.randperm(4, generator=generator)
        if i == 1:
            generator.manual_seed(20261110)
            torch.rand(7, generator=generator)
        expected[scene] = [torch.randperm(4, generator=generator) for _ in range(4)]
    for scene in (scenes[-1], scenes[0], scenes[2], scenes[1], scenes[2]):
        with seeded(scene, torch.device("cpu"), **orders[scene]):
            assert all(torch.equal(torch.randperm(4), value) for value in expected[scene])
    assert torch.equal(original, torch.get_rng_state())
    for dataset, scene, seed in [
        ("s3dis", "office_25", 2418402782),
        ("scannetpp", "09c1414f1b", 2906191708),
    ]:
        _, orders = comparisons.pointins_retrieval({}, "cpu", dataset)
        assert orders[scene] == {"seed": seed}
    assert torch.equal(original, torch.get_rng_state())
