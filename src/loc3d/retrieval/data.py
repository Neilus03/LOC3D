"""Dataset-specific inputs for whole-scene point retrieval."""
from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def split(dataset):
    """Ordered validation scenes and reference checks on the 20-click cohort."""
    rows = json.loads(files(__package__).joinpath("scenes.json").read_text(encoding="utf8"))
    if dataset not in rows:
        raise ValueError(f"Choose a retrieval dataset from {list(rows)}")
    return {name: (count, digest) for name, count, digest in rows[dataset]}


def scene_key(dataset, scene):
    return f"Area_5/{scene}" if dataset == "s3dis" else scene


def _mesh(path):
    from plyfile import PlyData

    mesh = PlyData.read(str(path), known_list_len={"face": {"vertex_indices": 3}})
    v = mesh["vertex"]
    keys = ("red", "green", "blue") if "red" in v.data.dtype.names else ("R", "G", "B")
    xyz = np.column_stack([v[k] for k in ("x", "y", "z")]).astype(np.float32)
    colors = np.column_stack([v[k] for k in keys])
    return xyz, colors, mesh["face"]["vertex_indices"]


def mesh_normals(xyz, faces, *, scannetpp):
    """Area-weighted face normals in the summation order of each dataset."""
    result = np.zeros_like(xyz, dtype=np.float32)
    for start in range(0, len(faces), 131072):
        idx = np.asarray(faces[start:start + 131072])
        if idx.dtype == object:
            idx = np.stack(idx)
        if idx.ndim != 2 or idx.shape[1] != 3 or np.any(idx < 0) or np.any(idx >= len(xyz)):
            raise ValueError("Invalid mesh triangle indices")
        a, b, c = idx.T
        normals = np.cross(xyz[b] - xyz[a], xyz[c] - xyz[a])
        if scannetpp:
            for corner in idx.T:
                np.add.at(result, corner, normals)
        else:
            # Match ScanNet's per-triangle normalization, weighting and
            # vertex accumulation, including float32 rounding at each step.
            length = np.sqrt(np.sum(normals**2, axis=1, keepdims=True)) + 1e-8
            normals = (normals / length) * (length * 0.5)
            np.add.at(result, idx.reshape(-1), np.repeat(normals, 3, axis=0))
    lengths = np.linalg.norm(result, axis=1, keepdims=True)
    if scannetpp:
        valid = lengths[:, 0] > 1e-8
        result[valid] /= lengths[valid]
        result[~valid] = 0
        return result
    return result / (lengths + 1e-8)


def scannet_instances(scene, segments, groups):
    """Reconstruct zero-based objectId labels, keeping all annotated categories."""
    if scene == "scene0217_00" and len(groups) == 62:
        # The release contains two identical copies of each of 31 groups.
        # Verify both copies before retaining IDs 31..61 as in preprocessing.
        for i in range(31):
            first, last = groups[i], groups[i + 31]
            if (first["objectId"] != i or last["objectId"] != i + 31
                    or first["label"] != last["label"]
                    or sorted(first["segments"]) != sorted(last["segments"])):
                raise ValueError("Unrecognized repeated ScanNet annotation")
        groups = groups[31:]
    segments = np.asarray(segments, np.int64)
    if segments.ndim != 1 or not len(segments) or segments.min() < 0:
        raise ValueError("Invalid original ScanNet segments")
    lookup = np.full(int(segments.max()) + 1, -1, np.int64)
    used = set()
    for group in groups:
        rid = int(group["objectId"])
        ids = np.asarray(group["segments"], np.int64)
        if (rid < 0 or rid in used or len(ids) != len(np.unique(ids))
                or np.any(ids < 0) or np.any(ids >= len(lookup)) or np.any(lookup[ids] >= 0)):
            raise ValueError(f"{scene}: invalid or overlapping ScanNet groups")
        used.add(rid)
        lookup[ids] = rid
    return lookup[segments]


def prepare_scannet(source, root, scene):
    """Create one Pointcept-style validation folder from original ScanNet-v2 files."""
    if scene not in split("scannet"):
        raise ValueError("Unknown validation scene")
    source = Path(source) / scene
    target = Path(root) / "scannet" / "val" / scene
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    xyz, colors, faces = _mesh(source / f"{scene}_vh_clean_2.ply")
    norm = mesh_normals(xyz, faces, scannetpp=False)
    segments = json.loads((source / f"{scene}_vh_clean_2.0.010000.segs.json").read_text())
    groups = json.loads((source / f"{scene}.aggregation.json").read_text())
    labels = scannet_instances(scene, segments["segIndices"], groups["segGroups"])
    if len(labels) != len(xyz):
        raise ValueError("ScanNet mesh and segment counts differ")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as staging:
        for key, values in dict(coord=xyz, color=colors, normal=norm, instance=labels).items():
            np.save(Path(staging) / key, values, allow_pickle=False)
        Path(staging).rename(target)


def _scannetpp(folder):
    xyz, colors, faces = _mesh(folder / "mesh_aligned_0.05.ply")
    normal = mesh_normals(xyz, faces, scannetpp=True)
    segments = json.loads((folder / "segments.json").read_text())["segIndices"]
    if not np.array_equal(segments, np.arange(len(xyz))):
        raise ValueError("Expected one segment per vertex in the ScanNet++ 0.05 mesh")
    groups = json.loads((folder / "segments_anno.json").read_text())["segGroups"]
    # Masks may overlap. Conversion into a single ID per vertex loses targets.
    positives = {}
    for group in groups:
        rid = int(group["objectId"])
        ids = np.unique(np.asarray(group["segments"], dtype=np.int64))
        if rid in positives or np.any(ids < 0) or np.any(ids >= len(xyz)):
            raise ValueError(f"Invalid ScanNet++ instance {rid}")
        positives[rid] = ids
    return xyz, colors, normal, positives


def load_scene(root, dataset, scene):
    """Read original point order and return XYZ, RGB, normals and the target indices."""
    if scene not in split(dataset):
        raise ValueError(f"Unknown {dataset} validation scene {scene}")
    base = Path(root) / dataset
    if dataset == "scannetpp":
        return _scannetpp(base / "data" / scene / "scans")
    folder = base / ("Area_5" if dataset == "s3dis" else "val") / scene
    xyz, rgb, normals, labels = (
        np.load(folder / f"{key}.npy", allow_pickle=False)
        for key in ("coord", "color", "normal", "instance")
    )
    labels = labels.reshape(-1)
    if len(xyz) != len(labels) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Instance IDs must be row-aligned integers")
    positives = {int(rid): np.flatnonzero(labels == rid) for rid in np.unique(labels) if rid >= 0}
    return xyz, rgb, normals, positives
