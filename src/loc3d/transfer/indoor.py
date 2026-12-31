"""Indoor supervision and single-object validation for Tables 4 and 12."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import sparse

from loc3d.retrieval.data import _mesh, mesh_normals

from .io import check_recipe, read, require, save, sha, writer
from .kitti360 import crop_backend
from .kitti360 import normals as crop_normals

CLASSES = [
    "ceiling",
    "floor",
    "wall",
    "beam",
    "column",
    "window",
    "door",
    "table",
    "chair",
    "sofa",
    "bookcase",
    "board",
    "clutter",
]
MIN_POINTS = 100


def quantize(xyz, device):
    # Match the downstream backbone: floor float32 coordinates / 0.05 first.
    # Use the identical torch CUDA operation as LitePT. CPU float division can
    # round differently at voxel boundaries and silently alter memberships.
    import torch

    grid = (
        torch.floor(torch.as_tensor(np.array(xyz, dtype=np.float32, copy=True), device=device) / 0.05)
        .to(torch.int64)
        .cpu()
        .numpy()
    )
    grid -= grid.min(axis=0)
    ext = grid.max(axis=0) + 1
    if int(ext[0]) * int(ext[1]) * int(ext[2]) >= 2**63:
        raise ValueError("grid key overflow")
    keys = (grid[:, 0] * ext[1] + grid[:, 1]) * ext[2] + grid[:, 2]
    uniq, reps, inverse = np.unique(keys, return_index=True, return_inverse=True)
    del grid, keys
    if len(uniq) == 0 or len(uniq) >= 2**31:
        raise ValueError("invalid voxel count")
    return reps.astype(np.int64), inverse.ravel().astype(np.int32)


def voxel_targets(xyz, colors, normals, targets, device):
    """Preserve overlaps and raw counts. One independent column per valid instance."""
    xyz = np.asarray(xyz, dtype=np.float32)
    colors = np.asarray(colors)
    normals = np.asarray(normals, dtype=np.float32)
    n = len(xyz)
    if xyz.shape != (n, 3) or colors.shape != (n, 3) or normals.shape != (n, 3):
        raise ValueError("shape mismatch")
    if not np.isfinite(xyz).all() or not np.isfinite(normals).all():
        raise ValueError("nonfinite features")
    if len(colors) and (colors.min() < 0 or colors.max() > 255):
        raise ValueError("invalid RGB")
    norms = np.linalg.norm(normals, axis=1)
    nonzero = norms[norms > 1e-6]
    if nonzero.size and (float(nonzero.min()) < 0.9 or float(nonzero.max()) > 1.01):
        raise ValueError("invalid normals")
    reps, inverse = quantize(xyz, device)
    v = len(reps)
    counts = np.bincount(inverse, minlength=v).astype(np.int64)
    valid_any = np.zeros(n, dtype=np.bool_)
    small_any = np.zeros(n, dtype=np.bool_)
    rows = []
    cols = []
    vals = []
    objects = []
    for item in targets:
        ids = np.asarray(item["indices"], dtype=np.int64)
        if ids.size == 0:
            continue
        if ids.min() < 0 or ids.max() >= n:
            raise ValueError("target index outside geometry")
        ids = np.unique(ids)
        desc = {
            "gt_id": int(item["gt_id"]),
            "class_name": str(item["class_name"]),
            "points": int(len(ids)),
        }
        if len(ids) < MIN_POINTS:
            small_any[ids] = True
            continue
        valid_any[ids] = True
        ii, cc = np.unique(inverse[ids], return_counts=True)
        rows.append(ii.astype(np.int32))
        cols.append(np.full(len(ii), len(objects), dtype=np.int32))
        vals.append(cc.astype(np.int32))
        objects.append(desc)
    if rows:
        gt = sparse.coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(v, len(objects)),
            dtype=np.int32,
        ).tocsr()
        gt.sum_duplicates()
    else:
        gt = sparse.csr_matrix((v, 0), dtype=np.int32)
    ignored = (~valid_any) | small_any
    ignored_counts = np.bincount(inverse[ignored], minlength=v).astype(np.int64)
    if int(counts.sum()) != n or int(ignored_counts.sum()) != int(ignored.sum()):
        raise ValueError("count mismatch")
    if objects and not np.array_equal(
        np.asarray(gt.sum(axis=0)).reshape(-1), np.asarray([o["points"] for o in objects])
    ):
        raise ValueError("GT voxel membership mismatch")
    rgb = colors[reps].astype(np.float32) / np.float32(255.0)
    feats = np.concatenate((rgb, normals[reps]), axis=1).astype(np.float32)
    arrays = dict(
        xyz=xyz[reps],
        features=feats,
        counts=counts,
        ignored_counts=ignored_counts,
        data=gt.data,
        indices=gt.indices,
        indptr=gt.indptr,
        shape=gt.shape,
    )
    return arrays, objects


def matrix(arrays):
    return sparse.csr_matrix(
        (arrays["data"], arrays["indices"], arrays["indptr"]), shape=tuple(arrays["shape"])
    )


def s3dis_scene(p):
    scene = p.name
    names = ("coord", "color", "normal", "instance", "segment")
    paths = [p / (n + ".npy") for n in names]
    a = {n: np.load(path, mmap_mode="r", allow_pickle=False) for n, path in zip(names, paths)}
    xyz = a["coord"]
    inst = np.asarray(a["instance"]).reshape(-1)
    sem = np.asarray(a["segment"]).reshape(-1)
    if len(inst) != len(xyz) or len(sem) != len(xyz):
        raise ValueError("S3DIS label alignment mismatch")
    order = np.argsort(inst, kind="stable")
    ids = inst[order]
    cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
    targets = []
    for start, end in zip(cuts[:-1], cuts[1:]):
        idx = order[start:end]
        ident = int(ids[start])
        classes = np.unique(sem[idx])
        if ident < 0:
            continue
        if len(classes) != 1:
            raise ValueError(f"{scene}: instance {ident} has mixed semantic classes {classes}")
        cls = int(classes[0])
        if cls < 0 or cls >= len(CLASSES) or cls in (0, 1, 2):
            continue
        targets.append({"gt_id": ident + 1, "class_name": CLASSES[cls], "indices": idx})
    return xyz, a["color"], a["normal"], targets


def scannetpp_scene(scan, taxonomy, mapping):
    scene = scan.parent.name
    xyz, color, faces = _mesh(scan / "mesh_aligned_0.05.ply")
    normal = mesh_normals(xyz, faces, scannetpp=True)
    segments = read(scan / "segments.json")["segIndices"]
    require(np.array_equal(segments, np.arange(len(xyz))), "Expected one segment per vertex")
    groups = read(scan / "segments_anno.json")["segGroups"]
    targets = []
    used = set()
    for group in sorted(groups, key=lambda x: int(x["objectId"])):
        label = mapping.get(group["label"], group["label"])
        if label not in taxonomy:
            continue
        obj = int(group["objectId"])
        if obj in used:
            raise ValueError(f"{scene}: duplicate mapped object {obj}")
        used.add(obj)
        inds = np.asarray(group["segments"], dtype=np.int64)
        if len(inds):
            targets.append({"gt_id": obj + 1, "class_name": label, "indices": np.unique(inds)})
    return xyz, color, normal, targets


def split_ids(root, dataset):
    if dataset == "s3dis":

        def rooms(i):
            return sorted(
                f"Area_{i}/{p.name}"
                for p in (root / f"Area_{i}").iterdir()
                if (p / "coord.npy").is_file()
            )

        train = [room for area in (1, 2, 3, 4, 6) for room in rooms(area)]
        val = rooms(5)
        expected = (204, 68)
    else:
        train, val = [
            (root / "splits" / f"nvs_sem_{split}.txt").read_text().split() for split in ("train", "val")
        ]
        expected = (856, 50)
    require(
        (len(train), len(val)) == expected and len(set(train + val)) == sum(expected),
        f"Expected disjoint {dataset} splits of sizes {expected}",
    )
    return {"train": train, "val": val}


def save_arrays(dest, name, **arrays):
    path = dest / name
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)
    return dict(path=name, sha256=sha(path))


def prepare_room(root, dest, dataset, scene, split, device, taxonomy, mapping):
    # Save one full-resolution mesh per validation scene, shared by its episodes.
    marker = dest / "rooms" / (scene + ".json")
    if marker.is_file():
        cached = read(marker)
        for asset in (cached["row"], cached.get("mesh")):
            if asset:
                require(sha(dest / asset["path"]) == asset["sha256"], f"Changed arrays for {scene}")
        return cached
    if dataset == "s3dis":
        xyz, rgb, normals, targets = s3dis_scene(root / scene)
    else:
        xyz, rgb, normals, targets = scannetpp_scene(root / "data" / scene / "scans", taxonomy, mapping)
    arrays, objects = voxel_targets(xyz, rgb, normals, targets, device)
    row = dict(scene=scene, objects=objects, **save_arrays(dest, "rooms/" + scene + ".npz", **arrays))
    record = dict(row=row, episodes=[])
    if dataset == "scannetpp" and split == "val":
        # No 100-vertex threshold for the interactive single-object benchmark.
        ids = [o["indices"] for o in targets]
        record["mesh"] = save_arrays(
            dest,
            "meshes/" + scene + ".npz",
            coord=xyz,
            color=rgb,
            normal=normals,
            indices=np.concatenate(ids) if ids else np.empty(0, dtype=np.int64),
            offsets=np.cumsum([0] + list(map(len, ids))),
        )
        record["episodes"] = [
            dict(scene=scene, object_id=str(t["gt_id"] - 1), column=i, **record["mesh"])
            for i, t in enumerate(targets)
        ]
    save(marker, record)
    return record


def s3dis_crop(ply):
    from plyfile import PlyData

    vertices = PlyData.read(ply)["vertex"]
    xyz = np.column_stack([vertices[k] for k in "xyz"])
    rgb = np.column_stack([vertices[k] for k in "RGB"])
    labels = np.asarray(vertices["label"], dtype=np.int64)
    require(np.all(np.isin(labels, [0, 1])) and labels.any(), "Expected binary crop labels")
    # Normal estimation rounded the PLY first. AGILE3D centers the original coordinates first.
    normal = crop_normals(xyz.astype(np.float32))
    return dict(coord=xyz, color=rgb, normal=normal, label=labels)


def prepare_s3dis_crops(root, dest, rooms):
    ids = np.load(root / "single/object_ids.npy", allow_pickle=False)
    require(
        ids.shape == (2330, 2) and len(set(map(tuple, ids))) == 2330,
        "Expected 2,330 distinct AGILE3D S3DIS single-object crops",
    )
    for scene, obj in ids:
        scene, obj = str(scene), str(obj)
        require("Area_5/" + scene in rooms and obj.isdigit(), "Unexpected validation crop")
        key = f"{scene}_crop_{obj}"
        ply = root / "single/crops" / scene / (key + ".ply")
        asset = save_arrays(dest, "crops/" + key + ".npz", **s3dis_crop(ply))
        yield dict(scene=scene, object_id=obj, **asset)


def prepare(dataset, root, dest, *, device="cuda", agile_root=None):
    if dataset == "s3dis" and agile_root:
        crop_backend()
    splits = split_ids(root, dataset)
    taxonomy = mapping = None
    if dataset == "scannetpp":
        meta = root / "metadata/semantic_benchmark"
        taxonomy = set((meta / "top100_instance.txt").read_text().splitlines())
        with (meta / "map_benchmark.csv").open(newline="") as f:
            mapping = {row["class"]: row["instance_map_to"] or row["class"] for row in csv.DictReader(f)}
    with writer(dest):
        check_recipe(
            dest,
            dict(
                dataset=dataset,
                source=str(root.resolve()),
                code=sha(__file__),
                device=device,
                splits=splits,
            ),
        )
        episodes = []
        for split, scenes in splits.items():
            rows = []
            for scene in scenes:
                rec = prepare_room(root, dest, dataset, scene, split, device, taxonomy, mapping)
                rows.append(rec["row"])
                episodes.extend(rec["episodes"])
                print(split, scene, len(rows), len(scenes), flush=True)
            if split == "val":
                require(
                    sum(len(r["objects"]) for r in rows) == {"s3dis": 1860, "scannetpp": 2614}[dataset],
                    "Unexpected number of validation instances",
                )
            save(dest / (split + ".json"), rows)
        if dataset == "s3dis" and agile_root:
            episodes = list(prepare_s3dis_crops(agile_root, dest, splits["val"]))
        if episodes or dataset == "scannetpp":
            require(
                len(episodes) == {"s3dis": 2330, "scannetpp": 2661}[dataset], "Unexpected episode count"
            )
            save(dest / "episodes.json", episodes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", choices=("s3dis", "scannetpp"), required=True)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--agile-root", type=Path, help="AGILE3D S3DIS folder containing single/")
    cli.add_argument(
        "--device", choices=("cuda", "cpu"), default="cuda", help="CPU is for diagnostic runs only"
    )
    args = cli.parse_args()
    prepare(args.dataset, args.source, args.data, device=args.device, agile_root=args.agile_root)
