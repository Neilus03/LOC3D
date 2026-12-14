"""Offline contracts that exercise the same API as the wheel and local viewer."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import loc3d
from loc3d import registry
from loc3d.cli import main
from loc3d.runtime.config import load_config, preset


def test_release_catalog_and_presets():
    records = loc3d.catalog()
    assert list(records) == ["loc3d-encoder-e150", "loc3d-mask3d-scannet-e600",
                             "loc3d-agile3d-scannet-e1100"]
    for mode, entry in zip(("features", "instances", "interactive"), records.values()):
        assert loc3d.for_mode(mode) == entry
        assert len(bytes.fromhex(entry.sha256)) == 32
        assert entry.filename == entry.id + ".safetensors"
        base = f"https://github.com/Neilus03/LOC3D/releases/download/v{loc3d.__version__}"
        assert entry.url == f"{base}/{entry.filename}"
        config = load_config(preset(entry.config), expand_env=False)
        if mode == "features":
            assert entry.tensors == 302 and entry.grid_m == .02
        else:
            assert config["task"] == entry.task
            key = "eval" if mode == "instances" else "evaluation"
            assert config[key]["backbone_batchnorm_policy"] == entry.normalization == "train_no_update"
    with pytest.raises(FileNotFoundError):
        preset("../__init__.py")
    with pytest.raises(ValueError, match="Unknown model"):
        loc3d.download("arbitrary-path")


def test_atomic_cache_offline_and_corruption(tmp_path, monkeypatch):
    body = b"verified bytes"
    source = tmp_path / "mirror"
    cache = tmp_path / "cache"
    spec = replace(loc3d.for_mode("features"), sha256=hashlib.sha256(body).hexdigest(), bytes=len(body))
    monkeypatch.setenv("LOC3D_WEIGHTS_DIR", str(cache))
    monkeypatch.delenv("LOC3D_OFFLINE", raising=False)
    monkeypatch.setattr(registry, "catalog", lambda: {spec.id: spec})
    with pytest.raises(FileNotFoundError):
        loc3d.download(spec.id, offline=True)
    for invalid in (b"a", len(body) * b"x", 100 * b"x"):
        source.write_bytes(invalid)
        with pytest.raises(ValueError):
            loc3d.download(spec.id, source=source.as_uri())
        assert list(cache.iterdir()) == []
    source.write_bytes(body)
    dest = loc3d.download(spec.id, source=str(source))
    assert dest.read_bytes() == body
    source.unlink()
    assert loc3d.download(spec.id, offline=True) == dest
    dest.write_bytes(body[::-1])
    with pytest.raises(ValueError, match="SHA-256"):
        loc3d.download(spec.id)


def test_geometry_clicks_and_native_mapping(tmp_path):
    scene, clicks = loc3d.room(), loc3d.room_clicks()
    assert len(scene.points) == 86069
    assert all(0 <= c["point_index"] < len(scene.points) for c in clicks)
    np.testing.assert_allclose(np.linalg.norm(scene.normals, axis=1), 1, atol=1e-6)
    features = np.eye(4, 72, dtype="f4")
    inverse = np.array([2, 1, 2, 3, 0])
    np.testing.assert_array_equal(loc3d.cosine(features, inverse, 2), [1, 0, 1, 0, 0])
    assert loc3d.project(features)[inverse].shape == (5, 3)
    with pytest.raises(ValueError, match="outside"):
        loc3d.cosine(features, inverse, -1)
    path = tmp_path / "example.npz"
    values = dict(tokens=features, inverse=inverse, provenance={"model": "example"})
    loc3d.save_result(path, values, scene, clicks)
    with np.load(path, allow_pickle=False) as data:
        assert json.loads(str(data["metadata"]))["clicks"] == clicks
    with pytest.raises(FileExistsError):
        loc3d.save_result(path, values, scene, clicks)


def test_reject_wrong_channel_count_or_missing_normals():
    from loc3d.inference.scene import Scene
    with pytest.raises(ValueError, match="colors"):
        Scene(np.ones((5, 3)), np.ones((5, 4)))
    scene = Scene(np.ones((5, 3)), np.ones((5, 3)))
    with pytest.raises(ValueError, match="normals"):
        loc3d.Session(scene, "features")


def test_invalid_task_and_missing_weight_fail_before_cuda(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LOC3D_WEIGHTS_DIR", str(tmp_path))
    monkeypatch.setenv("LOC3D_OFFLINE", "1")
    monkeypatch.delenv("LOC3D_DEBUG", raising=False)
    assert main(["download", "loc3d-encoder-e150"]) == 1
    assert "Offline" in capsys.readouterr().err
    assert main(["evaluate", "--model", "loc3d-mask3d-scannet-e600",
                 "--dataset", "s3dis"]) == 1
    assert "ScanNet" in capsys.readouterr().err


def test_local_viewer_state_and_export(monkeypatch):
    from loc3d.inference import viewer

    class Fixture:
        def __init__(self, scene, mode):
            self.model = loc3d.for_mode(mode)
            self.scene = scene

        def predict(self, clicks, threshold):
            return {"provenance": {}, "labels": np.ones(len(self.scene.points), dtype=np.int32),
                    "scores": np.array([.9])}

    monkeypatch.setattr(viewer, "Session", Fixture)
    example = viewer.Viewer(loc3d.room(), "interactive")
    response = example.predict({"mode": "interactive", "example": True})
    assert len(response["labels"]) == len(example.ids)
    assert len(response["markers"]) == 3
    assert response["clicks"] == loc3d.room_clicks()
    assert example.export().startswith(b"PK")
    example.change(loc3d.room())
    with pytest.raises(ValueError, match="before exporting"):
        example.export()


@pytest.mark.parametrize("mode", ["features", "instances", "interactive"])
@pytest.mark.skipif(__import__("os").getenv("LOC3D_TEST_WEIGHTS") != "1", reason="requires GPU and weights")
def test_released_model_forward(mode):
    scene = loc3d.room()
    session = loc3d.Session(scene, mode)
    result = session.predict([] if mode == "instances" else loc3d.room_clicks(), threshold=.25)
    assert result["provenance"]["model_id"] == loc3d.for_mode(mode).id
    if mode == "features":
        assert result["tokens"].shape[1] == 72
        assert len(result["inverse"]) == len(scene.points)
        assert np.isfinite(result["tokens"]).all()
        assert result["similarity"][loc3d.room_clicks()[-1]["point_index"]] == pytest.approx(1, abs=1e-5)
    else:
        assert len(result["labels"]) == len(scene.points)
        assert np.isfinite(result["scores"]).all()
        if mode == "interactive":
            for c in loc3d.room_clicks():
                assert result["labels"][c["point_index"]] == int(c["positive"])


def test_probe_accepts_inference_output(tmp_path):
    path = tmp_path / 'features.npz'
    values = dict(tokens=np.eye(2, dtype='f4'), inverse=np.array([1, 0, 0, 1]), provenance={})
    loc3d.save_result(path, values, loc3d.room(), [])
    output = tmp_path / 'labels.npz'
    main(["probe", "--method", "cosine", "--queries", "1,3", "--features", str(path),
          "--device", "cpu", "--output", str(output)])
    with np.load(output, allow_pickle=False) as data:
        assert data['labels'].tolist() == [1, 0, 0, 1]
