"""Record image memberships and hashes for the label-free geometry pass."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from loc3d.cli.prepare_structured3d_raw import Structured3DArchiveAdapter, _select_all_complete_valid_pose_frames
from loc3d.runtime.records import write_json
from loc3d.training.contracts import sha256_file


def _array_record(path: Path, *, relative_to: Path):
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    return {
        "path": str(path.relative_to(relative_to)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
    }


def geometry_reference(scene_root, reader):
    scene_root = Path(scene_root)
    scene = scene_root.name
    manifest_path = scene_root / "source_manifest.json"
    if manifest_path.exists():
        value = json.loads(manifest_path.read_text())
        if value.get("schema_version") != "loc3d_structured3d_geometry/v1":
            raise ValueError("Existing directory is not a geometry-only reference")
        for record in value["artifacts"].values():
            if sha256_file(scene_root / record["path"]) != record["sha256"]:
                raise ValueError("Geometry reference changed")
        return value
    points = np.load(scene_root / "points.npy", allow_pickle=False)
    np.save(scene_root / "crop_indices.npy", np.arange(len(points), dtype=np.int64))
    adapter = Structured3DArchiveAdapter(scene_id=scene, reader=reader)
    frames, invalid, train, heldout = _select_all_complete_valid_pose_frames(adapter)
    value = {
        "schema_version": "loc3d_structured3d_geometry/v1", "scene_id": scene,
        "dataset": "structured3d", "crop": {"mode": "full_scene", "num_points": len(points)},
        "frames": {"physical": [frame.frame_id for frame in frames], "train": train, "heldout": heldout,
                   "invalid_pose_candidates": invalid, "selection_mode": "all_complete_valid_pose"},
        "artifacts": {key: _array_record(scene_root / (key + ".npy"), relative_to=scene_root)
                      for key in ("points", "colors", "normals", "crop_indices")},
        "labels": None, "geometry_policy": "RGBD_2cm_first_representative_v1",
        "normal_policy": "depth_backprojection_cross_product_first_voxel_representative_v1",
    }
    write_json(manifest_path, value)
    return value
