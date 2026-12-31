"""Single-object training episodes. Keep all memberships in colliding voxels."""

import hashlib
from functools import lru_cache

import numpy as np

from .indoor import matrix
from .io import checked_npz, require

SEED = 42
GRID = 0.05
MAX_VOXELS = 32768


def quantize(xyz):
    grid = np.floor(xyz / np.full(3, GRID, dtype=np.float64)).astype(np.int32)
    unique, first, inverse = np.unique(grid, axis=0, return_index=True, return_inverse=True)
    return unique, first, inverse.reshape(-1)


def raw_tile(root, row):
    a = checked_npz(root / row["folder"] / "points.npz", row["sha256"])
    return a["coord"], a["color"].astype("f") / 255.0, a["normal"], a["instance"]


def augment(scene, xyz, feat, mask, rng, limit, *, indoor):
    if len(xyz) > limit:
        center = xyz[rng.choice(np.flatnonzero(mask))]
        dist = np.square(xyz - center).sum(axis=1)
        selected = np.argpartition(dist, limit - 1)[:limit]
        selected.sort()
        xyz, feat, mask = xyz[selected], feat[selected], mask[selected]
    xyz = xyz - xyz.min(axis=0)
    feat = feat.copy()
    for axis in (0, 1):
        if rng.random() > 0.5:
            xyz[:, axis] *= -1
            feat[:, axis + 3] *= -1
    quarter = rng.choice([0, np.pi / 2, np.pi, 3 * np.pi / 2]) if indoor else 0
    angle = quarter + rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    xyz = xyz @ rot.T
    feat[:, 3:] = feat[:, 3:] @ rot.T
    grid, first, inverse = quantize(xyz)
    target = np.zeros(len(grid), dtype=np.int64)
    np.maximum.at(target, inverse, mask)
    require(target.any(), f"Lost foreground in {scene}")
    return (grid, xyz[first], feat[first], target, mask, inverse, {"0": [], "1": []}, scene, 1)


def item_seed(scene, epoch):
    return int.from_bytes(hashlib.sha256(f"42/{scene}/{epoch}".encode()).digest()[:8], "little")


class Rooms:
    """Cycle each scene's eligible objects with a deterministic initial offset."""

    def __init__(self, root, rows):
        self.root = root
        self.rows = sorted((r for r in rows if r["objects"]), key=lambda r: r["scene"])
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        scene = row["scene"]
        rng = np.random.default_rng(item_seed(scene, self.epoch))
        a = checked_npz(self.root / row["path"], row["sha256"])
        gt = matrix(a).tocsc()
        col = (self.epoch + item_seed(scene, -1)) % gt.shape[1]
        mask = np.zeros(len(a["xyz"]), dtype=np.int64)
        mask[gt.indices[gt.indptr[col] : gt.indptr[col + 1]]] = 1
        return augment(scene, a["xyz"], a["features"], mask, rng, MAX_VOXELS, indoor=True)


class Tiles:
    """Stream shuffled tile cycles across nominal epochs, cycling each tile's objects."""

    def __init__(self, root, rows, steps=240, max_voxels=MAX_VOXELS):
        self.root = root
        self.rows = rows
        self.steps = steps
        self.max_voxels = max_voxels
        self.epoch = 0

    def __len__(self):
        return self.steps

    @lru_cache(maxsize=2)
    def permutation(self, cycle):
        return np.random.default_rng([SEED, cycle]).permutation(len(self.rows))

    def location(self, index):
        cycle, slot = divmod(self.epoch * self.steps + index, len(self.rows))
        return int(self.permutation(cycle)[slot]), cycle

    @lru_cache(maxsize=64)
    def tile(self, index):
        xyz, rgb, normal, ids = raw_tile(self.root, self.rows[index])
        valid = ids >= 0
        xyz = xyz[valid]
        xyz -= xyz.min(axis=0)
        features = np.column_stack((rgb[valid], normal[valid]))
        ids = ids[valid]
        _, first, inverse = quantize(xyz)
        # Retain every occupied foreground voxel, including mixed voxels.
        return xyz[first], features[first], ids, inverse, np.unique(ids[ids > 0])

    def __getitem__(self, index):
        row_index, cycle = self.location(index)
        scene = self.rows[row_index]["scene"]
        xyz, feat, ids, source_to_grid, objects = self.tile(row_index)
        seed = int.from_bytes(hashlib.sha256(f"{SEED}/{scene}".encode()).digest()[:8], "little")
        rng = np.random.default_rng([seed, cycle])
        obj = objects[(seed + cycle) % len(objects)]
        mask = np.zeros(len(xyz), dtype=np.int64)
        mask[source_to_grid[ids == obj]] = 1
        return augment(scene, xyz, feat, mask, rng, self.max_voxels, indoor=False)


def geometry(a):
    """AGILE3D centers native PLY coordinates before conversion to float32."""
    xyz = a["coord"]
    xyz = (xyz - xyz.min(axis=0)).astype(np.float32)
    grid, first, inverse = quantize(xyz)
    return {
        "grid": grid,
        "xyz": xyz[first],
        "unique": first,
        "inverse": inverse,
        "features": np.column_stack((a["color"][first].astype("f") / 255, a["normal"][first])),
    }


def target_labels(row, a):
    if "column" not in row:
        return a["label"]
    start, end = a["offsets"][row["column"] : row["column"] + 2]
    labels = np.zeros(len(a["coord"]), dtype=np.int64)
    labels[a["indices"][start:end]] = 1
    return labels
