"""Build LOC3D RGB and surface normal inputs from Structured3D depth frames."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .reader import Structured3DReader, focal_lengths


CAMERA_AXIS_CONVERSION = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.float32)
GEOMETRY_VERSION = "loc3d_structured3d_depth_geometry/v1"


def _unit_vectors(values: np.ndarray) -> np.ndarray:
    flat = values.astype(np.float32, copy=False).reshape(-1, 3)
    lengths = np.linalg.norm(flat, axis=1)
    normals = flat / np.maximum(lengths[:, None], 1e-12)
    normals[~np.isfinite(normals).all(axis=1) | (lengths < 1e-9)] = (0, 0, 1)
    return normals.reshape(values.shape)


def depth_normals(world: np.ndarray) -> np.ndarray:
    """Cross the down and right differences, preserving the reference sign."""
    padded = np.pad(world, ((0, 1), (0, 1), (0, 0)), mode="symmetric")
    down = world - padded[1:, :-1]
    right = world - padded[:-1, 1:]
    return _unit_vectors(np.cross(down, right))


def _frame_geometry(rotation, translation, fov, depth, rgb):
    h, w = depth.shape
    if rgb.shape != (h, w, 3):
        raise ValueError("Structured3D RGB and depth sizes differ")
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth.astype(np.float32) / 1000.0
    fx, fy = focal_lengths(h, w, fov)
    x = (u - w / 2.0) * z / fx
    y = (v - h / 2.0) * z / fy
    camera = np.stack([x, y, z], axis=-1) @ CAMERA_AXIS_CONVERSION
    valid = (depth > 0) & (depth < 65535)
    # Normals use adjacent depth samples before filtering, including the
    # recorded fallback at the last row and column. The compact matmul keeps
    # the original fused-point order even at float32 voxel boundaries.
    world = (camera @ rotation.T) + translation
    points = (camera[valid] @ rotation.T) + translation
    return points, rgb[valid], depth_normals(world)[valid], world[valid]


def _representatives(points):
    grid = np.floor(points / 0.02).astype(np.int64)
    return np.unique(grid, axis=0, return_index=True)[1]


def _aligned_normals(points, normals, normal_points, indices):
    if np.array_equal(points, normal_points):
        return _unit_vectors(normals[indices])
    # Different float32 matmul kernels can move points across a voxel face.
    # Reconstruct the normal grid separately and retain point row alignment.
    selected = _representatives(normal_points)
    down = normal_points[selected]
    down_normals = _unit_vectors(normals[selected])
    if len(selected) == len(indices) and np.allclose(down, points[indices], rtol=0, atol=1e-5):
        return down_normals
    from scipy.spatial import cKDTree
    distances, nearest = cKDTree(down).query(points[indices], k=1, distance_upper_bound=0.05, workers=1)
    if not np.isfinite(distances).all():
        raise ValueError("Could not align Structured3D normals within 5 cm")
    return down_normals[nearest]


def prepare_structured3d_scene(scene_id: str, output_root: Path, reader: Structured3DReader):
    """Fuse one scene in archive order and retain the first sample per 2 cm voxel."""
    folder = output_root / scene_id
    marker = folder / ".prepared_geometry_only"
    if folder.exists():
        if (marker.is_file() and marker.read_text().strip() == GEOMETRY_VERSION
                and all((folder / f"{key}.npy").is_file() for key in ("points", "colors", "normals"))):
            return
        raise FileExistsError(f"Use a fresh geometry directory for {scene_id}: {folder}")

    root = f"Structured3D/{scene_id}/2D_rendering"
    frames = []
    for room in reader.listdir(root):
        views = f"{root}/{room}/perspective/full"
        for frame in reader.listdir(views):
            view = f"{views}/{frame}"
            if not all(f"{view}/{key}" in reader.names_mapper
                       for key in ("camera_pose.txt", "depth.png", "rgb_rawlight.png")):
                continue
            rotation, translation, fov = reader.read_camera(f"{view}/camera_pose.txt")
            if fov is None:
                continue
            depth = reader.read_depth(f"{view}/depth.png")
            rgb = reader.read_color(f"{view}/rgb_rawlight.png")
            if depth is None or depth.ndim != 2:
                raise ValueError(f"Invalid depth image in {view}")
            frames.append(_frame_geometry(rotation, translation, fov, depth, rgb))
    if not frames or not any(len(f[0]) for f in frames):
        raise RuntimeError(f"No valid Structured3D depth frames for {scene_id}")

    points, colors, normals, normal_points = (np.concatenate(parts) for parts in zip(*frames))
    frame_count = len(frames)
    del frames
    indices = _representatives(points)
    aligned = _aligned_normals(points, normals, normal_points, indices)
    folder.mkdir(parents=True)
    np.save(folder / "points.npy", points[indices])
    np.save(folder / "colors.npy", colors[indices].astype(np.float32) / 255.0)
    np.save(folder / "normals.npy", aligned)
    marker.write_text(GEOMETRY_VERSION + "\n")
    print(f"{scene_id} saved {len(indices)} points from {frame_count} frames", flush=True)
