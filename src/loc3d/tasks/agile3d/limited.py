"""Fixed ScanNet scene subsets and official limited point allocations (Tables 2, 6, 12)."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from loc3d.data.prepare_tasks import mesh_arrays, scannet_labels
from loc3d.runtime.config import preset
from loc3d.runtime.records import file_sha256, write_json
from loc3d.transfer.io import check_recipe, require, writer

BUDGETS = (20, 50, 100, 200)
PERCENTAGES = (1, 5, 10, 20)
POINTS_SHA256 = "c265f249c446155d32e751576288f599caed46ee11a32ecaccd51e037d14cbd6"
THING_NYU40 = frozenset((3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39))
VALID_NYU40 = THING_NYU40 | {1, 2}

# These original sparse training packs use float64 for XYZ and RGB. The
# loader rotates before voxelization, so rounding earlier can change cells.
SPARSE_FLOAT64 = frozenset(
    (
        "scene0016_01",
        "scene0016_02",
        "scene0017_00",
        "scene0017_01",
        "scene0027_02",
        "scene0028_00",
        "scene0029_00",
        "scene0029_01",
        "scene0029_02",
        "scene0160_02",
        "scene0160_03",
        "scene0160_04",
        "scene0259_01",
        "scene0260_00",
        "scene0260_01",
    )
)


def select_annotations(indices, vertex_count, segment_ids, groups, label_map):
    """Preparation-only boundary: export labels at EXACT official vertices.

    Do not build dense masks, count hidden instances, or derive extents. Only
    groups intersecting the selected segment IDs contribute to this result.
    Local identities are assigned by first occurrence in official index order.
    """
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValueError("Official indices must be a one-dimensional integer array")
    indices = indices.astype(np.int64)
    # The official files contain duplicate indices (including 59 points200 scenes).
    # Preserve them exactly. The voxel policy coalesces identical observations.
    if np.any(indices < 0) or np.any(indices >= vertex_count):
        raise ValueError("Out-of-range official vertex index")
    if len(segment_ids) != vertex_count:
        raise ValueError("Segment/mesh vertex alignment changed")
    selected_segments = np.asarray(segment_ids, dtype=np.int64)[indices]
    permitted_segments = set(selected_segments.tolist())
    lookup = {}
    for group in groups:
        intersection = permitted_segments.intersection(group["segments"])
        if not intersection:
            continue
        semantic = int(label_map.get(group["label"], 0))
        identity = int(group["objectId"])
        for segment in intersection:
            value = (identity, semantic)
            if segment in lookup and lookup[segment] != value:
                raise ValueError("Contradictory annotation for a permitted vertex")
            lookup[segment] = value
    instance = np.full(len(indices), -1, dtype=np.int64)
    semantic = np.full(len(indices), -1, dtype=np.int64)
    local_ids = {}
    for i, segment in enumerate(selected_segments):
        pair = lookup.get(int(segment))
        if pair is None or pair[1] not in VALID_NYU40:
            continue
        identity, sem = pair
        semantic[i] = sem
        if sem in THING_NYU40:
            if identity not in local_ids:
                local_ids[identity] = len(local_ids) + 1
            instance[i] = local_ids[identity]
        else:
            instance[i] = 0
    return dict(vertex_indices=indices, instance_ids=instance, semantic_ids=semantic)


def dense_subsets(train_list, output):
    entries = json.loads(train_list.read_text())
    by_scene = {k.partition("_obj_")[0]: (k, v) for k, v in entries.items()}
    expected = preset("splits/agile3d_train.txt").read_text().split()
    require(
        len(entries) == len(by_scene) == 1200 and set(by_scene) == set(expected),
        "Expected the 1,200 AGILE3D training scenes",
    )
    order = preset("splits/scannet_limited_seed42.txt").read_text().split()
    require(
        len(order) == len(set(order)) == 240 and set(order) <= set(by_scene), "Invalid limited split"
    )
    with writer(output):
        check_recipe(output, dict(mapping=file_sha256(train_list), order=order))
        for percent in PERCENTAGES:
            # The original training mappings were serialized with sorted keys.
            subset = dict(by_scene[name] for name in sorted(order[: 12 * percent]))
            write_json(output / f"train_{percent}pct.json", subset)


def point_lists(archive, scenes):
    raw = archive.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == POINTS_SHA256, "Expected the original ScanNet points.zip")
    with ZipFile(io.BytesIO(raw)) as z:
        result = {}
        for budget in BUDGETS:
            # Legacy NumPy pickles. Only the byte-verified official archive above is accepted.
            indices = torch.load(
                io.BytesIO(z.read(f"points/points{budget}")), map_location="cpu", weights_only=False
            )
            require(
                set(indices) == set(scenes)
                and all(len(entries) == budget for entries in indices.values()),
                f"Invalid official points{budget} allocation",
            )
            result[budget] = indices
    return result


def one_scene(raw, output, scene, label_map, allocations):
    folder = raw / "scans" / scene
    # Sparse supervision used the same RGBN6 mesh features as the Mask3D packs.
    dtype = np.float64 if scene in SPARSE_FLOAT64 else np.float32
    xyz, rgb, normals, _ = mesh_arrays(folder, scene, "mask3d", geometry_dtype=dtype)
    segments = json.loads((folder / f"{scene}_vh_clean_2.0.010000.segs.json").read_text())["segIndices"]
    groups = json.loads((folder / f"{scene}.aggregation.json").read_text())["segGroups"]
    files = {}

    def store(relative, **arrays):
        dest = output / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.savez(dest, **arrays)
        files["data/" + relative] = {"sha256": file_sha256(dest)}

    store(f"geometry/{scene}.npz", points=xyz, colors=rgb, normals=normals)
    for budget, allocation in allocations.items():
        selected = select_annotations(allocation[scene], len(xyz), segments, groups, label_map)
        store(f"train_annotations/{budget}/{scene}.npz", **selected)
    return files


def sparse_points(raw, archive, output):
    scenes = sorted(preset("splits/scannet_train.txt").read_text().split())
    require(len(scenes) == len(set(scenes)) == 1201, "Expected 1,201 official training scenes")
    allocations = point_lists(archive, scenes)
    labels = scannet_labels(raw)
    with labels.open(newline="") as f:
        label_map = {
            row["raw_category"]: int(row["nyu40id"]) for row in csv.DictReader(f, delimiter="\t")
        }
    with writer(output):
        check_recipe(
            output,
            dict(
                source=str(raw.resolve()),
                labels=file_sha256(labels),
                points=POINTS_SHA256,
                code=file_sha256(__file__),
            ),
        )
        files = {}
        for index, scene in enumerate(scenes, 1):
            files.update(one_scene(raw, output, scene, label_map, allocations))
            if index % 25 == 0:
                print("Prepared", index, len(scenes), flush=True)
        write_json(
            output / "manifest.json",
            dict(scenes=scenes, files=files, float64_scenes=sorted(SPARSE_FLOAT64)),
        )


def sparse_identity(paths, budget):
    """Hash the manifest and verify exactly the files the training loader will open."""
    root = paths["sparse_root"]
    manifest = json.loads((root / "manifest.json").read_text())
    scenes = sorted(preset("splits/scannet_train.txt").read_text().split())
    require(budget in BUDGETS and manifest["scenes"] == scenes, "Wrong ScanNet LA split or budget")
    require(
        manifest.get("float64_scenes") == sorted(SPARSE_FLOAT64),
        "Sparse geometry precision changed. Regenerate the inputs in a new directory.",
    )
    for scene in scenes:
        for rel in (f"geometry/{scene}.npz", f"train_annotations/{budget}/{scene}.npz"):
            require(
                manifest["files"]["data/" + rel]["sha256"] == file_sha256(root / rel),
                f"Changed sparse data file {rel}",
            )
    return dict(budget=budget, manifest=file_sha256(root / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    dense = commands.add_parser("dense")
    dense.add_argument("--train-list", type=Path, required=True)
    dense.add_argument("--output", type=Path, required=True)
    sparse = commands.add_parser("sparse")
    sparse.add_argument(
        "--raw",
        type=Path,
        required=True,
        help="ScanNet root containing scans/ and scannetv2-labels.combined.tsv",
    )
    sparse.add_argument("--points", type=Path, required=True)
    sparse.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "dense":
        dense_subsets(args.train_list, args.output)
    else:
        sparse_points(args.raw, args.points, args.output)
