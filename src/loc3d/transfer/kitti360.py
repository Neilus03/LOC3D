"""Table 14. Prepare 205 training windows and all 61 official validation windows."""

import argparse
import io
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from plyfile import PlyData

from .io import check_recipe, read, require, save, sha, writer

PREFIX = "data_3d_semantics/train/2013_05_28_drive_"
FILE = re.compile(re.escape(PREFIX) + r"(\d{4})_sync/static/(\d{10}_\d{10})\.ply")
CLASSES = (17, 19, 20, 24, 26, 27, 29, 30, 32, 33, 34, 36, 37, 38, 39, 40, 41)
HOLDOUT = "0000"
MIN_POINTS = 100
MAX_RAW = 60_000
MIN_RAW = 512
MAX_WARP_CELLS = 8_000_000


def inventory(z, synthetic=False):
    names = [p for p in z.namelist() if FILE.fullmatch(p)]
    lists = []
    for split in ("train", "val"):
        lines = z.read(PREFIX + split + ".txt").decode().splitlines()
        paths = [line.strip() for line in lines if line.strip()]
        require(all(FILE.fullmatch(p) for p in paths), f"Unexpected {split} list format")
        lists.append(paths)
    train, val = lists
    require(
        Counter(names) == Counter(train + val) and len(set(names)) == len(names),
        "Every static window must be listed exactly once",
    )
    held = sorted(s for s in names if FILE.fullmatch(s)[1] == HOLDOUT)
    fit = sorted(set(train) - set(held))
    require(
        synthetic or (len(train), len(val), len(fit)) == (239, 61, 205),
        "Unexpected KITTI-360 static split sizes",
    )
    require(fit and val and set(fit).isdisjoint(val), "Empty or overlapping static splits")
    # Drive 0000 was excluded from training. Evaluation uses every official
    # validation window, including those from drives also seen in training.
    return {"train": fit, "val": sorted(val), "excluded": sorted(set(train) & set(held))}


def labels(semantic, instance, confidence, *, conflicts=None):
    """Consume packed IDs, permitting local IDs too. An ID ending in 000 can be valid."""
    semantic = np.asarray(semantic, dtype=np.int32)
    instance = np.asarray(instance, dtype=np.int32)
    eligible = np.isin(semantic, CLASSES)
    good = (confidence > 0) & np.isfinite(confidence) & (semantic >= 7) & (semantic <= 41)
    # A few points in the release have conflicting packed IDs. Do not invent
    # an object ID from the two labels or treat an ambiguous point as background.
    mismatch = (instance >= 1000) & (instance // 1000 != semantic)
    if conflicts is not None:
        pairs = Counter(zip(semantic[mismatch].tolist(), instance[mismatch].tolist()))
        conflicts.extend(
            dict(semantic=sem, packed_id=inst, points=n) for (sem, inst), n in sorted(pairs.items())
        )
    good &= ~mismatch
    result = np.where(good & ~eligible, 0, -1).astype(np.int32)
    known = eligible & good & (instance > 0)
    result[known] = semantic[known] * 1000 + instance[known] % 1000
    return result


def tiles(xyz, indices):
    """Non-overlapping XY median partitions using geometry alone."""
    if not len(indices):
        return
    if len(indices) <= MAX_RAW:
        # Mask3D allocates a dense 20 cm displacement grid. Sparse outdoor
        # outliers can make a small tile expensive even at modest point counts.
        span = np.ptp(xyz[indices], axis=0)
        cells = np.prod(np.floor(span.astype(np.float64) / 0.2) + 4)
        if len(indices) < 2 * MIN_RAW or cells <= MAX_WARP_CELLS:
            yield indices
            return
    xy = xyz[indices, :2]
    axis = np.ptp(xy, axis=0).argmax()
    mid = len(indices) // 2
    order = indices[np.argpartition(xy[:, axis], mid)]
    yield from tiles(xyz, order[:mid])
    yield from tiles(xyz, order[mid:])


def estimate_normals(xyz):
    from scipy.spatial import cKDTree

    tree = cKDTree(xyz)
    normals = np.empty_like(xyz)
    for start in range(0, len(xyz), 4096):
        x = xyz[start : start + 4096]
        patch = xyz[tree.query(x, k=30)[1]].astype(np.float64)
        patch -= patch.mean(1, keepdims=True)
        _, axes = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)
        n = axes[:, :, 0]
        n[(x * n).sum(1) > 0] *= -1
        normals[start : start + len(x)] = n
    return normals


def vertices(raw):
    """Read KITTI's binary, scalar-only PLY vertices without per-field Python loops."""
    end = re.search(rb"(?m)^end_header\r?\n", raw[:65536])
    require(end is not None, "Missing PLY header terminator")
    meta = PlyData._parse_header(io.BytesIO(raw[: end.end()]))
    vertex = meta["vertex"]
    dtype = vertex.dtype(meta.byte_order)
    require(
        not meta.text
        and not dtype.hasobject
        and len(meta.elements) == 1
        and end.end() + vertex.count * dtype.itemsize == len(raw),
        "Unexpected KITTI-360 point format",
    )
    return np.frombuffer(raw, dtype=dtype, count=vertex.count, offset=end.end())


def process(args):
    archive, dest, split, name, synthetic = args
    drive, bounds = FILE.fullmatch(name).groups()
    window = f"2013_05_28_drive_{drive}_sync__{bounds}"
    marker = dest / "windows" / (window + ".json")
    if marker.exists():
        cached = read(marker)
        if all(sha(dest / r["folder"] / "points.npz") == r["sha256"] for r in cached["rows"]):
            return cached
    with ZipFile(archive) as z:
        data = vertices(z.read(name))
    xyz = np.stack([data[k] for k in ("x", "y", "z")], axis=1).astype(np.float32)
    require(np.isfinite(xyz).all(), f"Invalid geometry {name}")
    color = np.stack([data[k] for k in ("red", "green", "blue")], axis=1).astype(np.uint8)
    conflicts = []
    label = labels(data["semantic"], data["instance"], data["confidence"], conflicts=conflicts)
    rows = []
    counts = Counter()
    for i, idx in enumerate(tiles(xyz, np.arange(len(xyz)))):
        if len(idx) < MIN_RAW:
            counts["small"] += 1
            continue
        idx.sort()
        target = label[idx]
        keys, freq = np.unique(target[target > 0], return_counts=True)
        target[np.isin(target, keys[freq < MIN_POINTS])] = -1
        objects = int((freq >= MIN_POINTS).sum())
        if not objects and (split == "train" or not (target == 0).any()):
            counts["no_supervision"] += 1
            continue
        require(objects <= 100, f"Tile exceeds 100 foreground objects {window}/{i}")
        scene = f"{window}__{i:03d}"
        folder = dest / "tiles" / scene
        folder.mkdir(parents=True, exist_ok=True)
        center = xyz[idx].mean(0, dtype=np.float64)
        coord = (xyz[idx] - center).astype(np.float32)
        normal = estimate_normals(coord)
        path = folder / "points.npz"
        tmp = folder / "saving.npz"
        np.savez(tmp, coord=coord, normal=normal, color=color[idx], instance=target)
        tmp.replace(path)
        rows.append(
            dict(
                scene=scene,
                window=window,
                drive=drive,
                synthetic=synthetic,
                folder=str(folder.relative_to(dest)),
                sha256=sha(path),
                points=len(idx),
                objects=objects,
                center=center.tolist(),
                span_m=np.ptp(coord, axis=0).tolist(),
                ignored=int((target < 0).sum()),
            )
        )
    report = dict(
        name=name,
        split=split,
        rows=rows,
        skipped=dict(counts),
        raw_points=len(data),
        conflicts=conflicts,
    )
    save(marker, report)
    return report


def crop_backend():
    """Check this optional dependency before processing all the rooms or tiles."""
    try:
        import open3d
    except ImportError as error:
        raise ImportError(
            "Preparing interactive crops requires Open3D. "
            "Install it with python -m pip install -r environment/data.txt"
        ) from error
    return open3d


def normals(x):
    o3d = crop_backend()

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(x.astype(np.float64)))
    cloud.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))
    n = np.asarray(cloud.normals, dtype=np.float32)
    mag = np.linalg.norm(n, axis=1)
    require(np.isfinite(mag).all() and mag.min() > 1.0e-8, "Invalid normals")
    n /= mag[:, None]
    proj = np.einsum("ij,ij->i", n, x - x.mean(0, dtype="d").astype("f"))
    n[(proj < 0) | ((abs(proj) <= 1e-7) & (n[:, 2] < 0))] *= -1
    # The AGILE3D reader flips its outward crop normals.
    return -n


def candidates(points):
    ids = points["instance"]
    # Sort the instance IDs and preserve raw point order within each crop.
    idx = np.flatnonzero(np.isin(ids // 1000, CLASSES))
    if not len(idx):
        return
    idx = idx[np.argsort(ids[idx], kind="stable")]
    for sel in np.split(idx, np.flatnonzero(np.diff(ids[idx])) + 1):
        if len(sel) > 50:
            yield int(ids[sel[0]]), sel


def crop(win, xyz, tree, packed, sel):
    target = xyz[sel, :2]
    center = (target.min(0).astype("d") + target.max(0).astype("d")) / 2
    indices = np.array(tree.query_ball_point(center, r=5, p=np.inf), dtype=np.int64)
    indices = np.sort(indices[(np.abs(xyz[indices, :2] - center) < 5).all(1)])
    return indices, (win["instance"][indices] == packed).astype(np.int64)


def crops(args):
    from scipy.spatial import cKDTree

    archive, dest, name = args
    drive, bounds = FILE.fullmatch(name).groups()
    # These scene and object IDs are inputs to the per-episode seed.
    scene = bounds if drive == "0000" else drive + "_" + bounds
    folder = dest / "crops" / scene
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / "manifest.json"
    if marker.is_file():
        old = read(marker)
        if all(sha(dest / row["path"]) == row["sha256"] for row in old):
            return old
    with ZipFile(archive) as z:
        win = vertices(z.read(name))
    xyz = np.column_stack([win[k] for k in "xyz"])
    color = np.column_stack([win[k] for k in ("red", "green", "blue")])
    tree = cKDTree(xyz[:, :2])
    rows = []
    for packed, sel in candidates(win):
        idx, label = crop(win, xyz, tree, packed, sel)
        if label.sum() <= 50 or label.all():
            continue
        # Reproduce the official float64 crop PLY before centering.
        path = folder / f"{len(rows)}.npz"
        np.savez(
            path, coord=xyz[idx].astype("d"), color=color[idx], normal=normals(xyz[idx]), label=label
        )
        rows.append(
            dict(
                scene=scene,
                object_id=str(len(rows)),
                instance=packed,
                path=str(path.relative_to(dest)),
                sha256=sha(path),
            )
        )
    save(marker, rows)
    return rows


def build(src, dest, workers=1, *, skip_crops=False, synthetic=False):
    if not skip_crops:
        crop_backend()
    with writer(dest):
        with ZipFile(src) as z:
            inv = inventory(z, synthetic)
        check_recipe(
            dest,
            dict(
                dataset="kitti360",
                synthetic=synthetic,
                archive_sha256=sha(src),
                code=sha(__file__),
                windows=inv,
            ),
        )
        (dest / "windows").mkdir(exist_ok=True)
        records = {"train": [], "val": []}
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            tasks = [(src, dest, split, name, synthetic) for split in records for name in inv[split]]
            for i, report in enumerate(pool.map(process, tasks), 1):
                records[report["split"]].extend(report["rows"])
                print(i, report["name"], len(report["rows"]), flush=True)
            train, val = records.values()
            counts = (
                len(train),
                len(val),
                sum(not row["objects"] for row in val),
                sum(row["objects"] for row in val),
            )
            require(
                synthetic or counts == (6453, 3617, 1551, 4248), f"Unexpected KITTI-360 tiles {counts}"
            )
            for split, rows in records.items():
                save(dest / f"{split}.json", rows)
            if not skip_crops:
                episodes = []
                for rows in pool.map(crops, [(src, dest, name) for name in inv["val"]]):
                    episodes.extend(rows)
                require(synthetic or len(episodes) == 3572, "Unexpected validation crop count")
                save(dest / "episodes.json", episodes)
    return counts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument(
        "--skip-crops", action="store_true", help="Only build Mask3D inputs and shared training tiles"
    )
    args = cli.parse_args()
    build(args.archive, args.data, args.workers, skip_crops=args.skip_crops)
