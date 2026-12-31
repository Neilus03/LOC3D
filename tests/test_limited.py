"""Paper subset order, sparse annotation boundary and training invariants."""

import json

import numpy as np
import pytest
import torch
from loc3d.runtime.config import load_config, preset
from loc3d.tasks.agile3d import engine, limited, sparse


def test_fixed_subsets_nested_and_sorted(tmp_path):
    scenes = preset("splits/agile3d_train.txt").read_text().split()
    train = tmp_path / "map.json"
    train.write_text(json.dumps({f"{s}_obj_2": {} for s in scenes}))
    root = tmp_path / "limited"
    limited.dense_subsets(train, root)
    previous = set()
    for pct in limited.PERCENTAGES:
        mapping = json.loads((root / f"train_{pct}pct.json").read_text())
        assert len(mapping) == 12 * pct and list(mapping) == sorted(mapping)
        assert previous < set(mapping)
        previous = set(mapping)
    assert "scene0380_01" not in scenes
    assert "scene0380_01" in preset("splits/scannet_train.txt").read_text().split()
    cfg = load_config(preset("tasks/agile3d_sparse.yaml"), expand_env=False)
    assert cfg["paths"]["train_list"] is None
    assert cfg["protocol"]["batch_size"] == 5 and cfg["sparse"]["points"] == 20


def test_allocations_are_checked_before_loading(tmp_path):
    archive = tmp_path / "points.zip"
    archive.write_bytes(b"not the pinned ZIP")
    with pytest.raises(ValueError, match="original ScanNet"):
        limited.point_lists(archive, [])


def test_only_selected_annotations_enter_training():
    ids = np.asarray([3, 1, 1, 0, 2])
    groups = [
        {"segments": [1], "label": "desk", "objectId": 67},
        {"segments": [4], "label": "chair", "objectId": 12},
        {"segments": [2], "label": "floor", "objectId": 43},
    ]
    data = limited.select_annotations(
        ids, 5, [1, 2, 3, 4, 0], groups, {"chair": 5, "desk": 14, "floor": 2}
    )
    assert data["vertex_indices"].tolist() == ids.tolist()
    assert data["instance_ids"].tolist() == [1, 0, 0, 2, -1]
    assert data["semantic_ids"].tolist() == [5, 2, 2, 14, -1]
    labels = sparse.voxel_labels(
        torch.tensor([0, 0, 1, 2, 3]),
        *(torch.from_numpy(data[k]) for k in ("vertex_indices", "instance_ids", "semantic_ids")),
        4,
    )
    assert labels.tolist() == [-1, -1, 1, -1]


def test_unknowns_never_contribute_to_clicks_loss_or_gradients():
    obs = torch.tensor([7, -1, 7, -1, 0, -1])
    target = sparse.make_episode(obs)
    assert target.tolist() == [1, -1, 1, -1, 0, -1]
    clicks, times = sparse.initial_clicks(target)
    assert times == {"0": [], "1": [0]} and clicks["1"][0] in (0, 2)
    assert sparse.correction_click(target, target.clamp_min(0), clicks) is None
    logits = torch.randn(6, 2, requires_grad=True)
    loss = sparse.sparse_loss({"pred_masks": logits}, target, torch.ones(6))
    loss.backward()
    assert not logits.grad[obs < 0].any() and logits.grad[obs >= 0].abs().sum() > 0
    assert sparse.make_episode(torch.tensor([-1, 0, -1])) is None


def test_empty_batch_does_not_update(monkeypatch):
    monkeypatch.setattr(sparse.base, "unpack_batch", lambda *args: {"labels": [torch.tensor([-1, 0])]})
    result = sparse.train_batch(None, None, None, None, None, "cpu")
    assert result["optimizer_step"] == 0 and result["observed_scenes"] == 0


def test_sparse_loader_uses_interactive_collation(tmp_path, monkeypatch):
    from loc3d.tasks.agile3d.protocol.datasets.InterMultiObj3DSegDataset import collation_fn

    (tmp_path / "manifest.json").write_text(json.dumps({"scenes": ["scene"], "files": {}}))
    monkeypatch.setattr(engine, "make_dataset", lambda *a: ([1], None))
    cfg = load_config(preset("tasks/agile3d_sparse.yaml"), expand_env=False)
    train, _ = engine.make_loaders(cfg, {"sparse_root": tmp_path}, {}, smoke=True)
    assert train.collate_fn is collation_fn and isinstance(train.dataset, sparse.SparseDataset)


def test_sparse_geometry_retains_original_precision(tmp_path):
    pytest.importorskip("plyfile")
    train = preset("splits/scannet_train.txt").read_text().split()
    assert len(limited.SPARSE_FLOAT64) == 15 and limited.SPARSE_FLOAT64 < set(train)
    for scene, dtype in (("scene0016_00", np.float32), ("scene0016_01", np.float64)):
        raw = tmp_path / "scans" / scene
        raw.mkdir(parents=True)
        (raw / f"{scene}_vh_clean_2.ply").write_text(
            "ply\nformat ascii 1.0\nelement vertex 3\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
            "0 0 0 7 0 0\n1 0 0 0 8 0\n0 1 0 0 0 9\n3 0 1 2\n"
        )
        (raw / f"{scene}_vh_clean_2.0.010000.segs.json").write_text('{"segIndices":[1,1,1]}')
        (raw / f"{scene}.aggregation.json").write_text('{"segGroups":[]}')
        limited.one_scene(tmp_path, tmp_path, scene, {}, {})
        with np.load(tmp_path / "geometry" / f"{scene}.npz") as data:
            assert data["points"].dtype == data["colors"].dtype == dtype
            assert data["colors"][0, 0] == dtype(7 / 255)
            assert data["normals"].dtype == np.float32
    (tmp_path / "manifest.json").write_text(json.dumps({"scenes": sorted(train)}))
    with pytest.raises(ValueError, match="precision"):
        limited.sparse_identity({"sparse_root": tmp_path}, 20)
