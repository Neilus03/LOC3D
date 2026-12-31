"""Deterministic artificial windows with instances, empty scenes, ignored fragments and split traps."""

import io
import sys
from zipfile import ZipFile, ZipInfo

import numpy as np
import pytest
from plyfile import PlyData, PlyElement


def create(path):
    prefix = "data_3d_semantics/train/2013_05_28_drive_"
    rng = np.random.default_rng(217)
    dtype = [(k, "f4") for k in "xyz"] + [(k, "u1") for k in ("red", "green", "blue")]
    dtype += [("semantic", "i4"), ("instance", "i4"), ("visible", "u1"), ("confidence", "f4")]
    lists = {"train": [], "val": []}
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with ZipFile(temp, "w") as out:
        for i, (split, drive) in enumerate(
            [("train", "0002"), ("train", "0003"), ("train", "0000"), ("val", "0000"), ("val", "0002")]
        ):
            key = f"{prefix}{drive}_sync/static/{100 * i:010d}_{100 * i + 90:010d}.ply"
            lists[split].append(key)
            points = np.zeros(12288, dtype=dtype)
            coords = rng.uniform([-5.0, -5.0, 0.0], [5.0, 5.0, 0.05], (len(points), 3))
            points["semantic"], points["instance"] = 7, 7000
            if i != 3:
                for j, (x, y, n, obj) in enumerate(
                    [(-1, -2, 2400, 26000), (2, 1, 1800, 17005), (1, -1, 21, 33007)]
                ):
                    sl = slice(3000 * j, 3000 * j + n)
                    coords[sl] = rng.normal([x, y, 1], [0.5, 0.5, 0.4], size=(n, 3))
                    points["semantic"][sl], points["instance"][sl] = obj // 1000, obj
            for j, field in enumerate("xyz"):
                points[field] = coords[:, j] + [200.0, -107.0, 3.0][j]
            for field in ["red", "green", "blue"]:
                points[field] = rng.integers(1, 255, len(points))
            points["visible"] = 1
            points["confidence"] = 1
            points["confidence"][-10:] = 0
            data = io.BytesIO()
            PlyData([PlyElement.describe(points, "vertex")], text=False, byte_order="<").write(data)
            out.writestr(ZipInfo(key), data.getvalue())
        for split, files in lists.items():
            out.writestr(ZipInfo(prefix + split + ".txt"), "\n".join(files) + "\n")
    if path.exists():
        if path.read_bytes() != temp.read_bytes():
            raise RuntimeError(f"Refusing to replace existing {path}")
        temp.unlink()
    else:
        temp.replace(path)


from loc3d.transfer import kitti360 as k
from loc3d.transfer.io import read


def test_static_split_and_ignored_fragments(tmp_path):
    archive = tmp_path / "test.zip"
    create(archive)
    root = tmp_path / "tiles"
    assert k.build(archive, root, skip_crops=True, synthetic=True) == (2, 2, 1, 2)
    assert [r["drive"] for r in read(root / "train.json")] == ["0002", "0003"]
    assert [r["drive"] for r in read(root / "val.json")] == ["0000", "0002"]
    with np.load(root / read(root / "train.json")[0]["folder"] / "points.npz") as tile:
        assert set(tile["instance"]) == {-1, 0, 26000, 17005}
        assert (tile["instance"] < 0).sum() == 31
    name = read(root / "recipe.json")["windows"]["val"][-1]
    with ZipFile(archive) as z:
        assert [key for key, idx in k.candidates(k.vertices(z.read(name)))] == [17005, 26000]


def test_conflicting_id_and_zero_suffix():
    assert k.labels(
        np.array([17, 26, 7, 26, 33, 26]),
        np.array([17000, 17, 7000, 17000, 0, 26022]),
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
    ).tolist() == [17000, 26017, 0, -1, -1, -1]


def test_crops_explain_optional_dependency_before_reading_data(tmp_path, monkeypatch):
    from loc3d.transfer import indoor

    monkeypatch.setitem(sys.modules, "open3d", None)
    dest = tmp_path / "prepared"
    with pytest.raises(ImportError, match="environment/data.txt"):
        k.build(tmp_path / "test.zip", dest)
    with pytest.raises(ImportError, match="environment/data.txt"):
        indoor.prepare("s3dis", tmp_path, dest, agile_root=tmp_path)
    assert not dest.exists()
