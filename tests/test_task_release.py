"""CPU checks for task recipes, public exports and initialization."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from loc3d.runtime.config import load_config
from loc3d.tasks.cli import resolved_task_config
from loc3d.tasks.weights import load_weights, read_weights


ROOT = Path(__file__).resolve().parents[1]


def test_ordered_task_partitions():
    splits = ROOT / "configs/splits"

    def scenes(task, split):
        values = (splits / f"{task}_{split}.txt").read_text().splitlines()
        assert len(values) == len(set(values))
        return values

    mask_train = scenes("scannet", "train")
    agile_train = scenes("agile3d", "train")
    val = scenes("scannet", "val")
    assert val == scenes("agile3d", "val")
    assert (len(mask_train), len(agile_train), len(val)) == (1201, 1200, 312)
    assert not set(mask_train).intersection(val)
    assert [scene for scene in mask_train if scene != "scene0380_01"] == agile_train


@pytest.mark.parametrize("task", ["mask3d", "agile3d"])
def test_full_supervision_recipe(task, monkeypatch, tmp_path):
    config_path = ROOT / "configs/tasks" / f"{task}.yaml"
    cfg = load_config(config_path, expand_env=False)
    if task == "mask3d":
        assert cfg["train"]["backbone_lr"] == cfg["train"]["decoder_lr"] == 1e-4
        assert cfg["train"]["max_epochs"] == 600
        assert cfg["model"]["voxel_size"] == 0.05
        assert cfg["eval"]["primary"] == "raw_queries"
        assert cfg["eval"]["backbone_batchnorm_policy"] == "train_no_update"
        assert cfg["initialization"]["freeze_backbone"] is False
    else:
        assert cfg["optimizer"]["encoder_learning_rate_multiplier"] == 1
        assert cfg["optimizer"]["decoder_learning_rate"] == 1e-4
        assert cfg["protocol"]["epochs"] == 1100
        assert cfg["protocol"]["voxel_size_m"] == 0.05
        assert cfg["evaluation"]["backbone_batchnorm_policy"] == "train_no_update"
        assert cfg["model"]["freeze_encoder"] is False
    for key in ("BACKBONE_CHECKPOINT", "MASK3D_DECODER", "AGILE3D_DECODER", "AGILE3D_TRAIN_LIST"):
        monkeypatch.delenv(f"LOC3D_{key}", raising=False)
    for key in ("LITEPT_ROOT", "MASK3D_SCANS", "MASK3D_GT_CACHE",
                "AGILE3D_SCANS", "AGILE3D_NORMALS", "AGILE3D_VAL_LIST"):
        monkeypatch.setenv(f"LOC3D_{key}", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    options = argparse.Namespace(config=config_path, output=tmp_path, set=[],
                                 backbone_checkpoint=None, show_config=False, protocol="mo")
    runtime = resolved_task_config(options, "evaluate")
    if task == "mask3d":
        assert runtime["initialization"]["backbone_checkpoint"] is None
        assert Path(runtime["data"]["val_split"]).is_file()
    else:
        assert runtime["encoder_initialization"]["checkpoint"] is None
        assert runtime["paths"]["train_list"] is None


def test_decoder_initialization_matches_reference():
    from loc3d.tasks.mask3d.initialization import tensor_state_sha256
    from loc3d.tasks.mask3d.model import LitePTMask3DDecoder
    from loc3d.evaluation.agile3d_decoder import Agile3DClickDecoder, state_sha256

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        mask = LitePTMask3DDecoder(eval_queries=100)
        assert tensor_state_sha256(mask.state_dict()) == "b0883e0cc91faddd6ee80987677044317e08d3039dee978aa50cf93e4c7e32db"
        torch.random.default_generator.manual_seed(20260912)
        click = Agile3DClickDecoder(feature_dim=72)
        assert state_sha256(click.state_dict()) == "8dbc462b78b9e5d1e3450b7dcff1a7d33af86f31935a1444e9cf7ecbfb4da86a"


def test_agile_click_encoding_is_the_fixed_sinusoidal_table():
    from loc3d.evaluation.agile3d_decoder import Agile3DClickDecoder

    table = Agile3DClickDecoder._make_time_encoding(200, 128)
    assert table.dtype == torch.float32 and not table.requires_grad
    # The full decoder hash above checks the exact bytes. Independently check
    # the positional formula, whose float32 rounding depends on the host.
    analytic = Agile3DClickDecoder._sinusoidal_time_encoding(200, 128)
    torch.testing.assert_close(table, analytic, atol=3.2e-5, rtol=0)


def test_safetensors_model_selection_and_validation(tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.BatchNorm1d(3))
    file = tmp_path / "model.safetensors"
    save_file(model.state_dict(), str(file), metadata={"task": "agile3d", "epoch": "1100"})
    with pytest.raises(ValueError, match="Expected mask3d"):
        read_weights(file, "mask3d")
    state, metadata = read_weights(file, "agile3d")
    assert metadata["epoch"] == "1100"
    load_weights(model, state)
    key = "1.running_mean"
    for bad in (state[key].double(), state[key][:2], torch.full_like(state[key], float("nan"))):
        with pytest.raises(ValueError, match=key):
            load_weights(model, {**state, key: bad})
    state.pop(key)
    with pytest.raises(ValueError, match="keys differ"):
        load_weights(model, state)


def test_agile_epoch_convention_and_resume(tmp_path):
    from loc3d.tasks.agile3d.trainer import load_checkpoint

    path = tmp_path / "tasks.safetensors"
    save_file({"weight": torch.ones(1)}, str(path), metadata={"task": "agile3d", "epoch": "1100"})
    assert load_checkpoint(path, {})["epoch"] == 1099
    with pytest.raises(ValueError, match="Resume"):
        load_checkpoint(path, {}, resume=True)


def test_encoder_export_accepts_plain_weights(tmp_path):
    from loc3d.tasks.agile3d.engine import load_frozen_backbone
    from loc3d.tasks.mask3d.initialization import load_litept_backbone_checkpoint

    class TinyBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Linear(2, 3)

    model = torch.nn.Module()
    model.backbone = TinyBackbone()
    source = TinyBackbone()
    file = tmp_path / "backbone.safetensors"
    save_file(source.state_dict(), str(file))
    for load in (lambda: load_frozen_backbone(model.backbone, file),
                 lambda: load_litept_backbone_checkpoint(model, file)):
        model.backbone.model.reset_parameters()
        load()
        for key, expected in source.state_dict().items():
            assert torch.equal(model.backbone.state_dict()[key], expected)


@pytest.mark.parametrize("binary", [False, True], ids=["ascii", "binary"])
def test_prepare_geometry_matches_both_normal_policies(tmp_path, binary):
    import numpy as np

    pytest.importorskip("plyfile")
    from loc3d.data.prepare_tasks import mesh_arrays

    # An intentionally small triangle makes the epsilon in Pointcept visible.
    path = tmp_path / "example_vh_clean_2.ply"
    path.write_text(
        "ply\nformat ascii 1.0\nelement vertex 3\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
        "0 0 0 255 0 0\n0.001 0 0 0 255 0\n0 0.001 0 0 0 255\n3 0 1 2\n"
    )
    if binary:
        from plyfile import PlyData

        ply = PlyData.read(path)
        ply.text = False
        ply.write(path)
    xyz, rgb, mask, _ = mesh_arrays(tmp_path, "example", "mask3d")
    coords, _, agile, _ = mesh_arrays(tmp_path, "example", "agile3d")
    np.testing.assert_array_equal(xyz, coords)
    np.testing.assert_array_equal(rgb, np.eye(3))
    np.testing.assert_array_equal(mask, np.tile([0, 0, 1], (3, 1)))
    np.testing.assert_allclose(agile[:, 2], 5e-7 / (5e-7 + 1e-8), atol=1e-7)
    assert mask.dtype == agile.dtype == np.float32


def test_object_replay_preserves_the_benchmark_index(tmp_path, monkeypatch):
    import importlib
    from types import SimpleNamespace
    from loc3d.evaluation.granularity_single_object import evaluate_single

    module = importlib.import_module("loc3d.tasks.agile3d.protocol.datasets.InterSingleObj3DSegDataset")

    class Data:
        dataset_list = [("scene0651_02", "8")] * 10357

        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return len(self.dataset_list)

        def __getitem__(self, idx):
            assert idx == 8579
            return self.dataset_list[idx]

    class Model(torch.nn.Module):
        def encode_batch(self, *args):
            return [None], [None]

        def decode(self, *args):
            return {"pred_masks": torch.tensor([[0., 1.], [1., 0.]])}

    seeds = []
    labels = torch.tensor([1, 0])
    base = SimpleNamespace(
        state_sha256=lambda state: "fixed", sha256_file=lambda file: "fixed",
        _sparse_quantize=None, _batched_coordinates=None, QUANTIZATION_BACKEND="numpy",
        set_seed=seeds.append, unpack_batch=lambda *args: {
            "grid_coord": None, "raw_coords": None, "features": None, "point_offsets": None,
            "labels": [labels], "labels_full": [labels], "inverse_maps": [[0, 1]],
        },
    )
    official = {
        "mean_iou_scene": lambda pred, target: (float(torch.equal(pred, target)), None),
        "get_simulated_clicks": lambda *args, **kwargs: (None, None, None, None),
    }
    monkeypatch.setattr(module, "InterSingleObj3DSegDataset", Data)
    monkeypatch.setattr(module, "collation_fn", lambda x: x)
    monkeypatch.setattr(module, "ME", None)
    classes = tmp_path / "classes.txt"
    classes.write_text("chair\n" * 10357)
    paths = dict.fromkeys(("scan_folder", "normal_root", "agile3d_root"), tmp_path)
    result = evaluate_single(
        Model(), {"runtime": {"num_workers": 0}, "seed": 42}, paths, official, base, "cpu",
        object_list=tmp_path / "ids.npy", object_classes=classes, output=tmp_path / "out",
        object_index=8579, identity={},
    )
    assert seeds == [42 + 20_000_033 + 8579]
    assert result["full_benchmark"] is False
    assert result["metrics"]["IoU@5"] == 1.0
    lines = Path(result["result_file"]).read_text().splitlines()
    assert len(lines) == 21
    assert all(line.startswith("8579 0651_02 8 ") for line in lines)
