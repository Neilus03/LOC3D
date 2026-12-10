#!/usr/bin/env python3
"""Pack native 3D scenes for the LOC3D page: measured points, frozen LOC3D descriptors and readouts.

Every scan is written once, with all of its experiments (teaser, gallery, point queries, parts,
neighboring chairs, Mask3D, AGILE3D) as layers on the same display points. Inputs are read-only and
hash-checked. Masks are only applied after their vertex order is verified against the scan.

Output per scan (``<out>/<scan>/``):
  manifest.json            provenance, layer descriptions, cameras, clicks, fidelity of reduced features
  geometry/positions.u16   display XYZ, quantized over the manifest bounds  (benchmark scans: private)
  geometry/rgb.u8          display RGB                                      (benchmark scans: private)
  vertices.u32             original vertex index of every display point (licensed-copy loading)
  cells.u32                native feature cell of every display point
  features.i8              reduced frozen LOC3D descriptors per cell (int8, per-dimension scale)
  pca.u8                   feature-PCA colors per cell (the scene's documented PCA protocol)
  kmeans.u16               spherical k-means cluster per display point (0 = excluded background)
  query-<i>.u8             saved queries: full 72-D cosine per cell, clamped to [0, 1]
  mask3d.u8 / agile3d.u8 / parts.u8 / neighbor.u8   experiment layers where they exist
"""
import argparse
import colorsys
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_scene import WORK, aligned_clusters, check, digest, read, verified  # noqa: E402

ARM = "litept_sam2_selected_proposal_100k_e0150"
CHECKPOINT = "bd11b9c19e21b4c220bd23bff0402fb73ad9a86197ef4ee5c3e4ee81229a447c"
CACHE = WORK / "loc3d_kmeans_fullval_2cm_5cm_20261030_v1"
SCAN = WORK / "delimit3d_feature_clustering_scannet200_20261022_v1/inputs"
VIS = WORK / "loc3d_visual_reset_20261107"
CROSS = WORK / "loc3d_100_scene_gallery_20261118_v1"
VIDEO = WORK / "loc3d_fig8to10_films_085_20261123/scannet"
PARTS = WORK / "interactive_full_labels_20261123_v1"
NEW = WORK / "loc3d_native_web_20261209"
ZERO = WORK / "loc3d_mask3d_zero_shot_s3dis_scannetpp_20261103_v1"
AGILE_DIR = Path("/cluster/scratch/nedela/loc3d-web-ft-clicks-y1s9htbo/cpu/agile3d")
REPLICA = WORK / "loc3d_vino_replica_20261110"
SITE = Path(os.environ.get("LOC3D_SITE", Path(__file__).resolve().parents[1]))
DIMS = 32
MAX_POINTS = 240_000
# Scans shown with every vertex; splats keep the size of the MAX_POINTS display, so the surface reads denser.
DENSE = {"scene0616_00"}
GRAY = (150, 154, 160)

GALLERY = ["scene0187_01", "scene0217_00", "scene0355_00", "scene0549_01", "scene0575_01"]
MASK_ROOMS = ["scene0329_01", "scene0552_00"]
AGILE_ROOMS = ["scene0651_02", "scene0704_00", "scene0488_01", "scene0549_00"]
PART_ROOMS = ["scene0378_00", "scene0278_00", "scene0316_00"]
CROSS_ROOMS = {"scannetpp": ["21d970d8de", "09c1414f1b", "13c3e046d7", "5ee7c22ba0", "fb5a96b1a2"],
               "s3dis": ["lobby_1", "office_4", "office_25", "office_36", "office_41"]}
NAMES = {
    "scene0616_00": "Living room (teaser)", "scene0187_01": "Armchairs", "scene0217_00": "Dining chairs",
    "scene0355_00": "Adjacent chairs", "scene0549_01": "Table and chairs", "scene0575_01": "Neighboring chairs",
    "scene0552_00": "Adjacent tables and chairs", "scene0329_01": "Facing sofas", "scene0651_02": "Chair",
    "scene0704_00": "Table", "scene0488_01": "Kitchen cabinets", "scene0549_00": "Sofa",
    "scene0378_00": "Office chair", "scene0278_00": "Molded chairs", "scene0316_00": "Pedestal table",
    "21d970d8de": "Tiered seating", "09c1414f1b": "Open office", "13c3e046d7": "Meeting room", "5ee7c22ba0": "Copy room",
    "fb5a96b1a2": "Studio", "lobby_1": "Lobby", "office_4": "Office 4", "office_25": "Office 25",
    "office_36": "Office 36", "office_41": "Office 41", "frl_apartment_1": "Replica apartment",
}
LICENSES = {
    "ScanNet": dict(terms="ScanNet Terms of Use", url="https://kaldir.vc.in.tum.de/scannet/ScanNet_TOS.pdf", public=False,
                    restriction="Clause 4: access only for research associates and colleagues who first agree to the terms.",
                    route="Written permission from the ScanNet team (scannet@googlegroups.com), or load your own licensed copy."),
    "ScanNet++": dict(terms="ScanNet++ Terms of Use", url="https://kaldir.vc.in.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf",
                      public=False, restriction="Clause 4: sharing other than with signed associates is strictly prohibited (GDPR clause 5).",
                      route="Written permission from the ScanNet++ team (contact page of the ScanNet++ website), or load your own licensed copy."),
    "S3DIS": dict(terms="S3DIS / Stanford 2D-3D-S data sharing terms", url="http://buildingparser.stanford.edu/dataset.html", public=False,
                  restriction="“I will not redistribute the dataset in any way and in any format.”",
                  route="Written permission from the dataset authors (iarmeni@ethz.ch)."),
    "Replica": dict(terms="Replica Dataset Research Terms", url="https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE",
                    public=True, restriction="Clause 1 permits publishing for non-commercial research or education.", route=None),
}


def sha(path):
    return digest(Path(path))


PLY_TYPES = {"float": "<f4", "float32": "<f4", "double": "<f8", "uchar": "u1", "uint8": "u1", "char": "i1", "int8": "i1",
             "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2", "int": "<i4", "int32": "<i4",
             "uint": "<u4", "uint32": "<u4"}


def ply_vertices(path):
    """Vertex block of a binary little-endian PLY whose first element is the vertex list (as the browser reads it)."""
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        check("format binary_little_endian 1.0" in header, f"{path} is not a binary little-endian PLY")
        elements = [line.split() for line in header if line.startswith("element")]
        check(elements[0][1] == "vertex", "The PLY does not start with its vertices")
        props, current = [], None
        for line in header:
            part = line.split()
            if part[0] == "element":
                current = part[1]
            elif part[0] == "property" and current == "vertex":
                check(part[1] != "list", "List property in the vertex element")
                props.append((part[-1], PLY_TYPES[part[1]]))
        return np.fromfile(f, dtype=np.dtype(props), count=int(elements[0][2])), [p[0] for p in props]


def official_file(scan, dataset, xyz, rgb):
    """Locate the official distribution file whose vertices equal this scan (licensed-copy loading)."""
    path = {"ScanNet": WORK / "chorus_poc/scans" / scan / f"{scan}_vh_clean_2.ply",
            "ScanNet++": WORK / "scannetpp_data/data" / scan / "scans/mesh_aligned_0.05.ply"}.get(dataset)
    if path is None or not path.is_file():
        return None
    vertices, names = ply_vertices(path)
    same_xyz = np.array_equal(np.column_stack([vertices[k] for k in "xyz"]).astype("<f4"), xyz.astype("<f4"))
    colour = [k for k in ("red", "green", "blue") if k in names]
    same_rgb = len(colour) == 3 and np.array_equal(np.column_stack([vertices[k] for k in colour]), rgb)
    return dict(file=path.name, relative_path={"ScanNet": f"scans/{scan}/{path.name}", "ScanNet++": f"data/{scan}/scans/{path.name}"}[dataset],
                vertices=int(len(vertices)), properties=names, xyz_equal=bool(same_xyz), rgb_equal=bool(same_rgb), sha256=sha(path))


def golden(n, phase=.565):
    """Distinct, stable hues for cluster indices 0..n-1 (as in the archived renders)."""
    return np.rint(255 * np.asarray([colorsys.hsv_to_rgb((phase + i * .61803398875) % 1, .72, .92)
                                     for i in range(n)])).astype(np.uint8).reshape(-1, 3)


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def pca_colors(features, radius=None):
    """Centered top-3 PCA, deterministic signs, symmetric 99th-percentile radius (export_orbits protocol)."""
    feat = features.astype("f8")
    feat -= feat.mean(axis=0)
    _, basis = np.linalg.eigh(feat.T @ feat)
    basis = basis[:, -3:][:, ::-1]
    basis *= np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(3)])
    scores = feat @ basis
    radius = radius or np.quantile(np.abs(scores), .99)
    return np.rint(255 * np.clip(.5 + scores / (2 * radius), 0, 1)).astype(np.uint8)


def per_cell(values, cell, count):
    """Per-cell value from a per-vertex array that is constant within cells; None if it is not."""
    out = np.zeros((count,) + values.shape[1:], values.dtype)
    out[cell] = values
    return out if np.array_equal(out[cell], values) else None


def kmeans_check(feats, fg_cells, labels):
    """The stored assignment must be a fixed point of spherical k-means on these descriptors."""
    values = feats[fg_cells]
    ids = np.unique(labels)
    centers = unit(np.vstack([values[labels == c].sum(0) for c in ids]))
    nearest = ids[np.argmax(values @ centers.T, axis=1)]
    return float(np.mean(nearest == labels))


# ---------------------------------------------------------------- scene sources

def scannet_base(scene):
    meta = read(CACHE / "data" / scene / ARM / "COMPLETE.json")
    check(meta["checkpoint_sha256"] == CHECKPOINT and meta["strict_load"], "Unexpected ScanNet feature identity")
    with np.load(verified(SCAN / scene / "scene.npz", meta["scene_input_sha256"])) as x:
        xyz, rgb, labels = x["xyz"], x["rgb255"], x["labels"]
    with np.load(verified(meta["mapping"], meta["mapping_sha256"])) as m:
        cell = m[meta.get("mapping_key", "original_vertex_to_cell")].astype(np.int64)
    feats = unit(np.load(verified(meta["features"], meta["features_sha256"])))
    check(len(cell) == len(xyz) and cell.max() == len(feats) - 1, "ScanNet mapping does not cover the features")
    fit = read(CACHE / "results" / scene / ARM / "scannet200_fg_native2.json")
    check(fit["foreground_only"] and fit["feature_sha256"] == meta["features_sha256"] and fit["feature_grid_m"] == .02,
          "Unexpected ScanNet foreground fit")
    foreground = labels >= 0
    cells, membership = np.unique(cell[foreground], return_inverse=True)
    with np.load(verified(fit["state"], fit["state_sha256"])) as m:
        cluster = m["restart_cell_clusters"][int(m["selected_restart"])]
        to_gt = m["cluster_to_gt"]
    k = int(fit["K"])
    check(len(cells) == fit["fit_cells"] and len(np.unique(labels[foreground])) == k == len(to_gt), "Unexpected ScanNet K")
    kmeans = np.zeros(len(xyz), np.uint16)
    kmeans[foreground] = to_gt[cluster[membership]] + 1
    agreement = kmeans_check(feats, cells, cluster)
    objects = read(SCAN / scene / "target.json")["objects"]
    query = max(objects, key=lambda obj: obj["vertices"])["query_vertex"]
    return dict(
        dataset="ScanNet", split="ScanNet-v2 validation", xyz=xyz, rgb=np.rint(rgb).astype(np.uint8), cell=cell,
        feats=feats, grid_m=.02, truth=np.where(foreground, labels + 1, 0).astype(np.int32), kmeans=kmeans,
        palette=golden(k), k=k, names={str(o["index"] + 1): o["class_name"] for o in objects},
        kmeans_protocol="Spherical k-means on L2-normalized native 2 cm LOC3D descriptors of cells containing an annotated "
                        "ScanNet200 foreground vertex (K = annotated instances, five restarts, feature-only selection); "
                        "colors aligned to instances by Hungarian matching after fitting.",
        kmeans_source=dict(state=fit["state"], state_sha256=fit["state_sha256"], selected_seed=fit.get("selected_seed"),
                           fixed_point_agreement=agreement),
        pca=pca_colors(feats), pca_protocol="centered top-3 PCA of all native cells, 99th-percentile radius",
        queries=[dict(label="Saved query (largest object)", vertex=int(query))],
        features_source=dict(file=meta["features"], sha256=meta["features_sha256"]),
        geometry_source=str(SCAN / scene / "scene.npz"), camera=dict(yaw=135, elevation=55, zmax=float(xyz[:, 2].min() + 2.02)))


def gallery_scene(scene):
    base = scannet_base(scene)
    folder = next(VIDEO.glob("*_" + scene))
    info = read(folder / "info.json")
    record = info["models"]["loc3d"]
    check(record["features_sha256"] == base["features_source"]["sha256"], "Film record uses other features")
    with np.load(folder / "scene.npz") as x:
        check(np.array_equal(x["xyz"], base["xyz"]), "Film geometry order differs")
        film_pca = per_cell(x["pca_loc3d"], base["cell"], len(base["feats"]))
        check(film_pca is not None, "Film PCA colors vary inside a feature cell")
        base["pca"] = film_pca
        film, instance = x["cluster_loc3d"], x["instance"].astype(np.int64)
        query = int(x["query"])
    # The paper gallery fit is the film's retained-foreground spherical k-means; its clusters are its distinct colors.
    fg = ~np.all(film == 209, axis=1)
    check(np.array_equal(fg, instance >= 0) and int(fg.sum()) == info["foreground_points"], "Film foreground differs")
    palette, ids = np.unique(film[fg], axis=0, return_inverse=True)
    check(len(palette) == info["k"], "Film cluster colors do not match K")
    kmeans = np.zeros(len(film), np.uint16)
    kmeans[fg] = ids.reshape(-1) + 1
    # Clusters are fitted per cell; within a cell only retained-instance vertices carry the color (others stay gray).
    per = np.zeros(len(base["feats"]), np.int64)
    per[base["cell"][fg]] = kmeans[fg]
    check(np.array_equal(per[base["cell"][fg]], kmeans[fg]), "Film clusters vary inside a feature cell")
    fg_cells = np.unique(base["cell"][fg])
    check(len(fg_cells) == record["clustering"]["fit_cells"], "Film fit cells differ")
    names = {}
    for c in range(1, len(palette) + 1):
        values, counts = np.unique(instance[kmeans == c], return_counts=True)
        names[str(c)] = info["instance_names"].get(str(int(values[np.argmax(counts)])), "")
    base.update(kmeans=kmeans, palette=palette.astype(np.uint8), k=len(palette), names=names,
                truth=np.where(fg, instance + 1, 0).astype(np.int32),
                kmeans_protocol="Paper gallery fit: spherical k-means on L2-normalized native 2 cm LOC3D descriptors of cells with a "
                                "retained ScanNet200 instance (K = retained instances, five random initializations, highest mean "
                                "cosine); colors from the paper's Hungarian match after fitting.",
                kmeans_source=dict(state=str(folder / "scene.npz"), clustering=record["clustering"],
                                   fixed_point_agreement=kmeans_check(base["feats"], fg_cells, per[fg_cells])))
    base["pca_protocol"] = "paper gallery PCA: top-3 components of all native 2 cm cells, fixed shared paper radius"
    base["queries"] = [dict(label="Paper query (" + info["query_name"] + ")", vertex=query)]
    cam = info["paper_camera"]
    base["camera"] = dict(yaw=cam["yaw_degrees"], elevation=cam["elevation_degrees"], zmax=cam["display_clip"]["z_max_m"],
                          crop=cam["display_clip"].get("xyz_crop"))
    return base


def teaser():
    audit = read(SITE / "tools/teaser-camera.json")
    source = WORK / "loc3d_teaser_utonia_gt_background_gray_20261028_v1"
    record = next(r for r in read(source / "provenance.json")["scenes"] if r["scene"] == "scene0616_00")
    with np.load(verified(record["scene_input"], audit["raw_geometry_sha256"])) as x:
        xyz, rgb, labels, cell = x["xyz"], x["rgb255"], x["labels"], x["point_to_cell"].astype(np.int64)
    item = record["arms"][ARM]
    with np.load(verified(item["state"], audit["pca_cosine_state_sha256"])) as s:
        check(np.array_equal(cell, s["original_vertex_to_cell"]), "Teaser geometry mapping mismatch")
        pca_scores, query_cosine, query_vertex = s["pca_scores"], s["query_cosine"], int(s["query_original_vertex"])
    recomputed = read(NEW / "features/scene0616_00_loc3d_5cm.json")
    check(recomputed["verification"]["query_cosine_mean_abs"] < 1e-3 and
          recomputed["verification"]["kmeans_nearest_center_agreement"] > .999, "Recomputed teaser features failed")
    feats = unit(np.load(verified(NEW / "features/scene0616_00_loc3d_5cm.npy", recomputed["features_sha256"])))
    with np.load(verified(WORK / "loc3d_foreground_kmeans_20261107_v1" / (ARM + "_state.npz"), audit["render_archive_state_sha256"])) as fit:
        foreground = labels >= 0
        check(np.array_equal(fit["foreground_cells"], np.unique(cell[foreground])), "Teaser foreground fit mismatch")
        to_gt, assign = fit["cluster_to_gt"], fit["selected_all_cell_clusters"]
    kmeans = np.zeros(len(xyz), np.uint16)
    kmeans[foreground] = to_gt[assign[cell[foreground]]] + 1
    entries = sorted(record["palette"], key=lambda o: o["target_index"])
    raw = np.asarray([o["rgb"] for o in entries], dtype=float)
    # The archived palette is stored in [0, 1] units; the previous turntable treated it as 0-255 (black clusters).
    check(raw.max() <= 1.0 and raw.min() >= 0, "Teaser palette is not in unit range")
    palette = np.rint(raw * 255).astype(np.uint8)
    check(len(palette) == audit["K"] == len(to_gt) and len(np.unique(palette, axis=0)) == len(palette),
          "Teaser palette is not one distinct color per cluster")
    agreement = kmeans_check(feats, np.unique(cell[foreground]), assign[np.unique(cell[foreground])])
    return dict(
        dataset="ScanNet", split="ScanNet-v2 validation", xyz=xyz, rgb=np.rint(rgb).astype(np.uint8), cell=cell, feats=feats,
        grid_m=.05, truth=np.where(foreground, labels + 1, 0).astype(np.int32), kmeans=kmeans, palette=palette, k=int(audit["K"]),
        names={str(o["target_index"] + 1): o["class"] for o in entries},
        kmeans_protocol=audit["fits"] + " Display colors are the paper's Figure 1 palette.",
        kmeans_source=dict(state=str(WORK / "loc3d_foreground_kmeans_20261107_v1" / (ARM + "_state.npz")),
                           state_sha256=audit["render_archive_state_sha256"], fixed_point_agreement=agreement),
        pca=np.rint(255 * np.clip(.5 + pca_scores / (2 * audit["pca_color_radius"]), 0, 1)).astype(np.uint8),
        pca_protocol="paper Figure 1 PCA: top-3 components of all 5 cm cells, shared radius 0.727",
        queries=[dict(label="Paper query (Figure 1)", vertex=query_vertex, scores=query_cosine)],
        features_source=dict(file=str(NEW / "features/scene0616_00_loc3d_5cm.npy"), sha256=recomputed["features_sha256"],
                             note="Recomputed with the epoch-150 checkpoint after the archived 5 cm export was purged; "
                                  "verified against the archived query cosine, PCA scores and k-means centers.",
                             verification=recomputed["verification"]),
        geometry_source=record["scene_input"],
        camera=dict(yaw=float(record["camera"]["yaw_degrees"]), elevation=float(record["camera"].get("elevation_degrees", 52)),
                    zmax=float(record["camera"]["display_clip"]["z_max_m"]) if record["camera"].get("display_clip") else float(xyz[:, 2].min() + audit["height_clip_m"]),
                    crop=(record["camera"].get("display_clip") or {}).get("xyz_crop")))


def cross_scene(dataset, scene):
    name = {"scannetpp": "ScanNet++", "s3dis": "S3DIS"}[dataset]
    folder = CROSS / dataset / scene
    complete = read(folder / "COMPLETE.json")
    proof = complete["models"]["loc3d"]
    receipt = read(verified(folder / "loc3d_foreground_COMPLETE.json", proof["foreground_receipt_sha256"]))
    check(receipt["checkpoint_sha256"] == CHECKPOINT and receipt["state_before"] == receipt["state_after"] and
          receipt["status"] == "COMPLETE", "Unexpected cross-dataset LOC3D checkpoint")
    spec = read(verified(folder / "foreground_spec.json", receipt["foreground_spec_sha256"]))
    render = read(folder / "foreground/render_provenance.json")
    with np.load(verified(folder / "geometry.npz", complete["geometry_sha256"])) as z:
        xyz, rgb, cell = z["xyz"], z["rgb255"], z["point_to_cell"].astype(np.int64)
    ids = spec["object_ids"]
    objects = []
    if dataset == "s3dis":
        instance = np.load(ZERO / "inputs/s3dis/Area_5" / scene / "instance.npy").reshape(-1)
        objects = [np.flatnonzero(instance == i) for i in ids]
    else:
        groups = {o["objectId"]: o for o in read(WORK / "scannetpp_data/data" / scene / "scans/segments_anno.json")["segGroups"]}
        objects = [np.asarray(groups[i]["segments"], dtype=np.int64) for i in ids]
    foreground = np.zeros(len(xyz), bool)
    for rows in objects:
        foreground[rows] = True
    feats = unit(np.load(verified(folder / "loc3d_features.npy", receipt["feature_sha256"])))
    with np.load(verified(folder / "loc3d_foreground_clusters.npz", receipt["foreground_clusters_sha256"])) as f:
        check(np.array_equal(f["foreground_cells"], np.unique(cell[foreground])) and int(foreground.sum()) == spec["foreground_points"]
              and np.array_equal(f["object_ids"], ids), "Foreground cells differ from the verified fit")
        lookup = np.argsort(f["object_cluster"])
        cell_clusters, fg_cells = f["cell_clusters"], f["foreground_cells"]
    kmeans = np.zeros(len(xyz), np.uint16)
    kmeans[foreground] = lookup[cell_clusters[cell[foreground]]] + 1
    truth = np.zeros(len(xyz), np.int32)
    for i, rows in enumerate(objects, 1):   # overlapping objects: later ids win (display only)
        truth[rows] = i
    agreement = kmeans_check(feats, fg_cells, cell_clusters[fg_cells])
    cam = render["camera"]
    return dict(
        dataset=name, split={"scannetpp": "ScanNet++ validation", "s3dis": "S3DIS Area 5"}[dataset], xyz=xyz,
        rgb=np.rint(rgb).astype(np.uint8), cell=cell, feats=feats, grid_m=.05, truth=truth, objects=objects, kmeans=kmeans,
        palette=golden(len(ids)), k=len(ids), names={},
        kmeans_protocol="Spherical k-means on L2-normalized native 5 cm LOC3D descriptors of cells touching the annotated "
                        "non-wall/floor/ceiling objects (K = objects); colors aligned to objects by Hungarian matching after fitting.",
        kmeans_source=dict(state=str(folder / "loc3d_foreground_clusters.npz"), state_sha256=receipt["foreground_clusters_sha256"],
                           fixed_point_agreement=agreement),
        pca=pca_colors(feats), pca_protocol="centered top-3 PCA of all native 5 cm cells, 99th-percentile radius",
        queries=[dict(label="Paper query", vertex=int(render["query"]["original_vertex"]))],
        features_source=dict(file=str(folder / "loc3d_features.npy"), sha256=receipt["feature_sha256"]),
        geometry_source=str(folder / "geometry.npz"),
        camera=dict(yaw=cam["yaw_degrees"], elevation=cam["elevation_degrees"], zmax=cam["display_clip"]["z_max_m"],
                    crop=cam["display_clip"].get("xyz_crop")))


def replica():
    evidence = read(verified(REPLICA / "FEATURES_COMPLETE.json", "fcfd3331d2c2c75266a9ce1c0f854984a36dbf1a50cc5aeda19b4bd180a58683"))
    check(evidence["checkpoint_sha256"] == CHECKPOINT and evidence["grid_size_m"] == .05, "Unexpected Replica features")
    compare_dir = REPLICA / "instance_utonia_kmeans"
    with np.load(verified(REPLICA / "scene_points_2cm.npz", "7335d705e43bb183ab3d41b535a9dbf0bbf1b6f2e7d972c13ff79924c2ba70c2")) as s:
        xyz, rgb, normals, original = (s[k] for k in ("xyz", "rgb", "normals", "original_vertex_indices"))
    compare = read(verified(compare_dir / "COMMON_COMPARISON_COMPLETE.json", "9380702d3a6ce24b113ad9320ff7467112d72ebcca3ddfe83a4d9e09fa1c4ade"))
    query = compare["query_point_2cm_index"]
    feats = unit(np.load(verified(compare_dir / "loc3d_common_5cm_normalized.npy",
                                  "d33c4fc89afed08f850e79faa79796df7f1162493ad72097c01fd80311bf6729")))
    cell = np.load(verified(compare_dir / "point_to_common_cell.npy",
                            "a4d74cb2ce568b6bd16c87c13f1cc29ea89fb8076dcc9cf96ea6361c277491e7")).astype(np.int64)
    fg_dir = compare_dir / "foreground"
    receipt = read(verified(fg_dir / "large_objects/FOREGROUND_COMPARISON_COMPLETE.json",
                            "6e0de420ed71ca1ce4c2b2da7d0f3d7b3feb56a37be6d1485ca7f02407e0af48"))
    mask = np.load(verified(fg_dir / "large_objects/foreground_points.npy", receipt["foreground_mask_sha256"]))
    with np.load(verified(fg_dir / "gt_k/ground_truth_instances.npz", receipt["ground_truth_instances_sha256"])) as gt:
        instance = gt["point_instance_ids"]
    semantics = read(verified(fg_dir / "semantic_assets/habitat/info_semantic.json",
                              "9467dcdf922b8ec5d7b67fc4aa52a23b1a662d882d33e425f7bc610c2d41b88a"))
    ids = np.unique(instance[mask])
    categories = {int(obj["id"]): obj["class_name"] for obj in semantics["objects"]}
    truth = np.zeros(len(xyz), np.int32)
    truth[mask] = np.searchsorted(ids, instance[mask]) + 1
    kmeans = aligned_clusters(feats, cell, truth.astype(np.uint16))
    check(np.array_equal(kmeans > 0, truth > 0), "Replica clusters must cover the foreground only")
    fg_cells, first = np.unique(cell[truth > 0], return_index=True)
    agreement = kmeans_check(feats, fg_cells, kmeans[truth > 0][first])
    keep = ~((xyz[:, 2] > .65) & (normals[:, 2] < -.75))       # the film's ceiling cut
    return dict(
        dataset="Replica", split="Supplementary video example", xyz=xyz, rgb=np.asarray(rgb, np.uint8), cell=cell, feats=feats,
        grid_m=.05, truth=truth, kmeans=kmeans.astype(np.uint16), palette=golden(len(ids)), k=len(ids),
        names={str(i + 1): categories[int(key)] for i, key in enumerate(ids)}, eligible=keep,
        kmeans_protocol="Spherical k-means on L2-normalized native 5 cm LOC3D descriptors of cells touching the film's annotated "
                        "large-object foreground (K = instances, five k-means++ restarts); colors aligned by Hungarian matching after fitting.",
        kmeans_source=dict(fit="tools/export_scene.py aligned_clusters (deterministic seeds 0-4)", fixed_point_agreement=agreement),
        pca=pca_colors(feats), pca_protocol="centered top-3 PCA of all native 5 cm cells, 99th-percentile radius",
        queries=[dict(label="Film query (bicycle)", vertex=int(query))],
        features_source=dict(file=str(compare_dir / "loc3d_common_5cm_normalized.npy"),
                             sha256="d33c4fc89afed08f850e79faa79796df7f1162493ad72097c01fd80311bf6729"),
        geometry_source=str(REPLICA / "scene_points_2cm.npz"), camera=dict(yaw=300, elevation=54, zmax=None))


# ---------------------------------------------------------------- experiment layers

def proposal_masks(p, n):
    """Raw-query masks over the n scan vertices (stored as bool rows or bits packed along axis 1)."""
    masks = p["masks"]
    if masks.shape[1] != n:
        check(masks.dtype == np.uint8 and masks.shape[1] == (n + 7) // 8, "Unexpected Mask3D mask layout")
        masks = np.unpackbits(masks, axis=1)[:, :n]
    return masks.astype(bool)


def display_filter(masks, scores, sizes):
    """Paper display filter: score >= .25, >= 100 vertices, descending score, greedy NMS at IoU .5, at most 20 masks."""
    kept = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < .25 or sizes[i] < 100:
            continue
        if any(np.count_nonzero(masks[i] & masks[j]) / np.count_nonzero(masks[i] | masks[j]) > .5 for j in kept):
            continue
        kept.append(i)
        if len(kept) == 20:
            break
    return kept


def mask_layer(masks, scores, base, meta):
    sizes = masks.sum(1)
    kept = display_filter(masks, scores, sizes)
    label = np.zeros(masks.shape[1], np.uint8)
    for rank, i in enumerate(kept, 1):          # highest score claims overlapping vertices
        label[(label == 0) & masks[i]] = rank
    objects = base.get("objects") or [np.flatnonzero(base["truth"] == g) for g in range(1, base["truth"].max() + 1)]
    iou = np.zeros((len(kept), len(objects)))
    for r, i in enumerate(kept):
        for c, rows in enumerate(objects):
            inter = np.count_nonzero(masks[i][rows])
            iou[r, c] = inter / (sizes[i] + len(rows) - inter) if len(rows) else 0
    a, b = linear_sum_assignment(-iou) if len(kept) and len(objects) else ([], [])
    matched = {int(r): int(c) for r, c in zip(a, b) if iou[r, c] >= .1}
    # A matched mask takes the colour of the k-means cluster aligned with the same annotated object.
    extra = golden(len(objects) + len(kept), phase=.12)[len(objects):]
    def object_color(c):
        # The k-means cluster most of the object's points belong to (gallery clusters are not numbered like objects).
        ids = base["kmeans"][objects[c]]
        ids = ids[ids > 0]
        return base["palette"][int(np.bincount(ids).argmax()) - 1] if len(ids) else None
    palette = [list(GRAY)]
    for r in range(len(kept)):
        color = object_color(matched[r]) if r in matched else None
        palette.append([int(v) for v in (color if color is not None else extra[r])])
    meta.update(masks=len(kept), matched_to_annotations=len(matched), scores=[round(float(scores[i]), 4) for i in kept],
                display="score >= 0.25, >= 100 vertices, greedy NMS at IoU 0.5, at most 20 masks; the higher score claims shared vertices",
                colors="a mask matched to an annotated object (Hungarian, IoU >= 0.1) takes that object's k-means color; others get new colors")
    return label, palette, meta


def mask3d(scene, base):
    if base["dataset"] == "ScanNet":
        archive = read(SITE / "static/finetuned/instance/provenance.json")
        row = next((r for r in archive["scenes"] if r["id"] == scene), None)
        if row:
            record = row["layers"]["loc3d-600"]
            receipt_path = verified(VIS / record["complete_receipt"], record["complete_sha256"])
            receipt = read(receipt_path)
            with np.load(verified(receipt_path.parent / "scene.npz", receipt["scene_sha256"])) as g:
                check(np.array_equal(g["points"], base["xyz"]), "Mask3D vertex order differs from the scan")
            with np.load(verified(receipt_path.parent / "proposals.npz", receipt["proposals_sha256"])) as p:
                masks, scores = proposal_masks(p, len(base["xyz"])), p["scores"]
        else:
            folder = NEW / "mask3d/scannet" / scene / "loc3d/epoch_0600"
            if not (folder / "COMPLETE.json").is_file():
                return None
            receipt = read(folder / "COMPLETE.json")
            with np.load(verified(folder / "scene.npz", receipt["scene_sha256"])) as g:
                check(np.array_equal(g["points"], base["xyz"]), "Mask3D vertex order differs from the scan")
            with np.load(verified(folder / "proposals.npz", receipt["proposals_sha256"])) as p:
                masks, scores = proposal_masks(p, int(p["points"])), p["scores"]
        check(receipt["checkpoint_sha256"] == "abedc85a09d9d13f4f84637f2571446e4117c5aae193cc4e2a5b1ea4cc6199d1" and
              receipt["epoch"] == 600 and receipt["mesh_alignment"]["max_abs_xyz_error"] == 0, "Unexpected Mask3D replay")
        meta = dict(model="LOC3D + Mask3D, fine-tuned on ScanNet-v2 train (full data, 600 epochs, equal backbone/decoder LR)",
                    transfer="in-domain (ScanNet-v2 validation scene)", checkpoint="epoch_0600.pt",
                    checkpoint_sha256=receipt["checkpoint_sha256"], pretraining="LOC3D epoch 150",
                    inference="RGB + normals, 5 cm, per-scene BatchNorm statistics without update, 100 raw queries",
                    receipt=str(receipt_path if row else folder / "COMPLETE.json"), vertex_order_verified=True)
        return mask_layer(masks, scores, base, meta)
    dataset = {"S3DIS": "s3dis", "ScanNet++": "scannetpp"}[base["dataset"]]
    folder = NEW / "mask3d/zero_shot" / dataset / scene
    if not (folder / "COMPLETE.json").is_file():
        return None
    receipt = read(folder / "COMPLETE.json")
    with np.load(verified(receipt["inverse_path"], receipt["inverse_sha256"])) as z:
        inverse = z["inverse"].astype(np.int64)
    sys.path.insert(0, str(ZERO / "code"))
    import prepare_scenes as prep
    if dataset == "s3dis":
        raw = np.load(prep.S3DIS / scene / "coord.npy")
    else:
        v = prep.vertices(prep.SCANNETPP / "data" / scene / "scans/mesh_aligned_0.05.ply")
        raw = np.column_stack([v[k] for k in ("x", "y", "z")]).astype(np.float32)
    check(raw.shape == base["xyz"].shape and np.array_equal(raw.astype(np.float32), base["xyz"].astype(np.float32)),
          "Zero-shot input vertex order differs from the gallery scan")
    with np.load(verified(folder / "proposals.npz", receipt["proposals_sha256"])) as p:
        voxel = np.unpackbits(p["voxel_masks"], axis=1)[:, :int(p["voxels"])].astype(bool)
        scores = p["scores"]
    masks = voxel[:, inverse]
    meta = dict(model="LOC3D + Mask3D, fine-tuned on ScanNet-v2 train only (600 epochs)",
                transfer="zero-shot transfer to " + base["dataset"] + " (no target-data fine-tuning)",
                checkpoint=Path(receipt["model"]["checkpoint"]).name, checkpoint_sha256=receipt["model"]["checkpoint_sha256"],
                weights_equal_epoch_0600=receipt["latest_weights_equal_epoch_0600"], pretraining="LOC3D epoch 150",
                inference="RGB + normals, 5 cm representative grid, geometry-only segments, 100 raw queries",
                receipt=str(folder / "COMPLETE.json"), vertex_order_verified=True)
    return mask_layer(masks, scores, base, meta)


def agile(scene, base):
    manifest = read(SITE / "static/finetuned/interactive/manifest.json")
    case = next(c for c in manifest["examples"] if c["scene"] == scene)
    source = AGILE_DIR / f"{scene}_object{case['source']['object_id']}"
    receipt = read(source / "COMPLETE.json")
    check(receipt["benchmark_replay_matches_at_1e6"] and receipt["identity"]["checkpoint_sha256"] == manifest["checkpoint"]["sha256"]
          and digest(Path(receipt["benchmark_episode"])) == case["source"]["official_episode_sha256"], "AGILE3D replay provenance mismatch")
    bits = np.zeros(len(base["xyz"]), np.uint8)
    steps = []
    with np.load(verified(source / "episode.npz", receipt["episode_sha256"])) as episode:
        check(np.allclose(episode["points"], base["xyz"], rtol=0, atol=1e-5), "AGILE3D vertex order differs")
        for i, step in enumerate(case["steps"]):
            n = step["clicks"]
            check(receipt["frames"][n]["actual_clicks"] == n, "Unexpected AGILE3D replay step")
            bits |= episode["predictions"][n].astype(bool).astype(np.uint8) << i
            clicks = [(int(c["point_index"]), c["polarity"]) for c in receipt["frames"][n]["clicks"]]
            steps.append(dict(label=f"{n} click" + ("s" if n > 1 else ""), clicks=clicks))
    check([c["vertex"] for c in case["source"]["clicks"]] == [v for v, _ in steps[-1]["clicks"]], "Published AGILE3D clicks differ")
    final = np.flatnonzero(bits >> (len(steps) - 1) & 1)
    return bits, dict(label=case["label"], object_id=case["source"]["object_id"], steps=steps,
                      focus=[base["xyz"][final].min(0).tolist(), base["xyz"][final].max(0).tolist()],
                      model="LOC3D + AGILE3D, fine-tuned for 1,100 epochs on 1,200 ScanNet-v2 training scenes",
                      checkpoint_sha256=manifest["checkpoint"]["sha256"], simulator=manifest["protocol"]["simulator"],
                      replay=manifest["protocol"]["replay_validation"], vertex_order_verified=True)


def parts(scene, base):
    figure = read(PARTS / "paper_figure/selected/source/provenance.json")
    row = next(item for item in figure["rows"] if item["scene"] == scene)
    office = scene == "scene0378_00"
    if office:
        folder = PARTS / "native" / scene
        receipt = read(folder / "COMPLETE.json")
        meta = read(verified(folder / "metadata.json", receipt["sha256"]["metadata.json"]))
        audit = read(verified(folder / "render_audit.json", receipt["sha256"]["render_audit.json"]))
        check(digest(SCAN / scene / "scene.npz") == meta["source_geometry_sha256"], "Part geometry differs")
        mapping = verified(Path(meta["features"]["loc3d"]["file"]).parent / "point_maps.npz", meta["point_map_sha256"])
        bounds, keys = audit["bounds_m"], ["click_01", "click_03", "back_click_02"]
        sources = {m: verified(folder / (m + ".npz"), receipt["sha256"][m + ".npz"]) for m in ("segment3d", "loc3d")}
    else:
        audit = read(PARTS / "figures" / scene / "render.json")
        rows = read(WORK / "interactive_20scenes_20261118_v1/manifest.json")["scenes"]
        input_row = next(item for item in rows if item["scene"] == scene)
        bounds, keys = audit["crop_bounds_xyz"], [s["key"] for s in row["states"]]
        mapping = verified(input_row["point_maps"], audit["point_maps_sha256"])
        sources = {m: verified(audit["prediction_sources"][m]["predictions"], audit["prediction_sources"][m]["sha256"])
                   for m in ("segment3d", "loc3d")}
        meta = read(Path(audit["prediction_sources"]["loc3d"]["metadata"]))
        with np.load(verified(input_row["source_geometry"], meta["source_geometry_sha256"])) as g:
            check(np.array_equal(g["xyz"], base["xyz"]), "Part study vertex order differs from the scan")
    with np.load(mapping) as data:
        inverse, representatives = data["inverse"], data["representatives"]
    check(len(inverse) == len(base["xyz"]) and np.array_equal(inverse[representatives], np.arange(len(representatives))),
          "Invalid part study mapping")
    low, high = np.asarray(bounds)
    keep = np.all((base["xyz"] >= low) & (base["xyz"] <= high), axis=1)
    bits = np.zeros(len(base["xyz"]), np.uint8)
    states = []
    for m, (model, source) in enumerate(sources.items()):
        with np.load(source) as masks:
            for i, key in enumerate(keys):
                mask = masks[key][inverse].astype(bool)
                record = (audit["panels"] if office else audit["counts"])[model][key]
                check(mask.sum() == record.get("positive_vertices", record.get("foreground_vertices")) and
                      np.count_nonzero(mask & ~keep) == record["outside_crop"], "Part mask differs from the figure")
                bits |= mask.astype(np.uint8) << (3 * m + i)
    for i, state in enumerate(row["states"]):
        clicks = [(int(audit["marker_vertices"][str(c["token"])]["vertex"]) if office else int(representatives[c["token"]]),
                   "positive" if c["sign"] in ("positive", "+", 1) else "negative") for c in state["clicks"]]
        states.append(dict(label=state["target"], clicks=clicks))
    return bits, dict(states=states, models=["Segment3D", "LOC3D"], bits="bit 3*model + state; model 0 = Segment3D, 1 = LOC3D",
                      crop=[low.tolist(), high.tolist()], vertex_order_verified=True,
                      protocol="Supplementary Fig. 2: AGILE3D interaction heads on frozen backbones, trained on the full ScanNet training set; "
                               "both receive the same saved clicks; each new query clears earlier clicks.")


def neighbor(base):
    record = read(SITE / "static/studies/pair-fields/provenance.json")
    check(record["scene_id"] == "scene0575_01", "Unexpected neighbor pair")
    clicks = record["click_ids"]
    objects = {o["raw_instance_id"]: o["index"] for o in read(SCAN / "scene0575_01" / "target.json")["objects"]}
    target, distractor = objects[record["target_instance"]], objects[record["distractor_instance"]]
    check(all(base["truth"][c] - 1 == target for c in clicks), "Clicks are not on the target chair")
    rows = np.flatnonzero(np.isin(base["truth"] - 1, [target, distractor]))
    feats, cell = base["feats"], base["cell"]
    scores, best = [], np.full(len(feats), -1.0, np.float32)
    for c in clicks:
        best = np.maximum(best, feats @ feats[cell[c]])
        scores.append(best.copy())
    return scores, dict(clicks=[(int(c), "positive") for c in clicks], target_instance=record["target_instance"],
                        distractor_instance=record["distractor_instance"], camera=record["camera"],
                        focus=[base["xyz"][rows].min(0).tolist(), base["xyz"][rows].max(0).tolist()],
                        score="maximum native 72-D cosine to the first N positive clicks, 2 cm cells (Supplementary Fig. 1a)")


# ---------------------------------------------------------------- packing

def display_points(xyz, must, eligible=None, max_points=MAX_POINTS):
    candidates = np.flatnonzero(eligible) if eligible is not None else np.arange(len(xyz))
    if len(candidates) <= max_points:
        chosen = candidates
        size = 0.0
    else:
        pts = xyz[candidates].astype("f8") - xyz[candidates].min(0)

        def keys(size):
            v = np.floor(pts / size).astype(np.int64)
            span = v.max(0) + 1
            return v, (v[:, 0] * span[1] + v[:, 1]) * span[2] + v[:, 2]
        lo, hi = 0.002, 0.2
        for _ in range(20):
            size = (lo + hi) / 2
            lo, hi = (size, hi) if len(np.unique(keys(size)[1])) > max_points else (lo, size)
        size = hi
        voxels, key = keys(size)
        grid = pts / size
        _, inverse = np.unique(key, return_inverse=True)
        distance = np.sum((grid - voxels - .5) ** 2, axis=1)
        order = np.lexsort((distance, inverse))
        starts = np.r_[True, inverse[order[1:]] != inverse[order[:-1]]]
        chosen = candidates[order[starts]]
        # Saved clicks and queries stay exact: they replace the representative of their voxel.
        slot = {int(v): i for i, v in enumerate(inverse[order[starts]])}
        for m in must:
            at = np.searchsorted(candidates, m)
            check(at < len(candidates) and candidates[at] == m, "A saved click lies outside the displayed region")
            chosen[slot[int(inverse[at])]] = m
    chosen = np.unique(np.asarray(chosen, dtype=np.int64))
    check(np.isin(must, chosen).all(), "A saved click is missing from the display points")
    return chosen, size


def reduce(feats, used, seed=0):
    # Uncentered projection keeps cosine geometry (the second-moment basis includes the mean direction).
    moment = feats.astype("f8").T @ feats.astype("f8")
    values, vectors = np.linalg.eigh(moment)
    basis = vectors[:, ::-1][:, :DIMS]
    basis *= np.sign(basis[np.argmax(np.abs(basis), axis=0), np.arange(DIMS)])
    projected = feats[used].astype("f8") @ basis
    scale = np.maximum(np.abs(projected).max(0), 1e-12) / 127
    codes = np.rint(projected / scale).clip(-127, 127).astype(np.int8)
    # Measured fidelity on this scan: 200 random query cells, cosine over all displayed cells.
    rng = np.random.default_rng(seed)
    q = rng.choice(len(used), min(200, len(used)), replace=False)
    native = feats[used] @ feats[used][q].T
    approx = unit(codes * scale)
    approx = approx @ approx[q].T
    k = max(1, len(used) // 20)
    top = [len(np.intersect1d(np.argpartition(-native[:, j], k)[:k], np.argpartition(-approx[:, j], k)[:k])) / k
           for j in range(min(40, len(q)))]
    fidelity = dict(queries=int(len(q)), pearson=float(np.mean([np.corrcoef(native[:, j], approx[:, j])[0, 1] for j in range(len(q))])),
                    mean_abs_error_clamped=float(np.abs(np.clip(native, 0, 1) - np.clip(approx, 0, 1)).mean()),
                    top5_percent_overlap=float(np.mean(top)), second_moment_kept=float(values[::-1][:DIMS].sum() / values.sum()))
    return codes, scale, fidelity


def write(folder, name, array, dtype):
    array = np.ascontiguousarray(array, dtype=dtype)
    check(array.nbytes < 50_000_000, name + " exceeds the Pages file limit")
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    array.tofile(path)
    return dict(file=name, sha256=sha(path), bytes=int(array.nbytes))


def pack(scan, base, out, layers):
    folder = out / scan
    check(not folder.exists(), f"{folder} exists; choose a new output directory")
    xyz, cell = base["xyz"], base["cell"]
    must = [q["vertex"] for q in base["queries"]]
    for key in ("agile3d", "parts", "neighbor"):
        if key in layers:
            meta = layers[key][1]
            for step in meta.get("steps", []) + meta.get("states", []):
                must += [v for v, _ in step["clicks"]]
            must += [v for v, _ in meta.get("clicks", [])]
    must = np.asarray(sorted(set(must)), dtype=np.int64)
    disp, voxel = display_points(xyz, must, base.get("eligible"))
    spacing_disp = disp
    if scan in DENSE:
        disp, voxel = display_points(xyz, must, base.get("eligible"), max_points=len(xyz))
    index = {int(v): i for i, v in enumerate(disp)}
    used, cellmap = np.unique(cell[disp], return_inverse=True)
    codes, scale, fidelity = reduce(base["feats"], used)
    lo, hi = xyz[disp].min(0).astype("f8"), xyz[disp].max(0).astype("f8")
    from scipy.spatial import cKDTree
    sample = np.random.default_rng(1).choice(len(spacing_disp), min(20000, len(spacing_disp)), replace=False)
    spacing = float(np.median(cKDTree(xyz[spacing_disp]).query(xyz[spacing_disp][sample], k=2)[0][:, 1]))
    quant = np.rint((xyz[disp] - lo) / np.maximum(hi - lo, 1e-9) * 65535).astype(np.uint16)
    lic = LICENSES[base["dataset"]]
    files = {
        "positions": write(folder, "geometry/positions.u16", quant, "<u2"),
        "rgb": write(folder, "geometry/rgb.u8", base["rgb"][disp], "u1"),
        "vertices": write(folder, "vertices.u32", disp, "<u4"),
        "cells": write(folder, "cells.u32", cellmap, "<u4"),
        "features": write(folder, "features.i8", codes, "i1"),
        "pca": write(folder, "pca.u8", base["pca"][used], "u1"),
        "kmeans": write(folder, "kmeans.u16", base["kmeans"][disp], "<u2"),
    }
    queries = []
    for i, q in enumerate(base["queries"]):
        scores = q.get("scores")
        if scores is None:
            scores = base["feats"] @ base["feats"][cell[q["vertex"]]]
        queries.append(dict(label=q["label"], point=index[q["vertex"]], vertex=q["vertex"],
                            scores=write(folder, f"query-{i}.u8", np.rint(255 * np.clip(scores[used], 0, 1)), "u1")))
    manifest = dict(
        format="loc3d-native-1", scan=scan, name=NAMES[scan], dataset=base["dataset"], split=base["split"],
        points=int(len(disp)), original_points=int(len(xyz)), display_voxel_m=round(float(voxel), 5),
        spacing_m=round(spacing, 5),
        bounds=[lo.tolist(), hi.tolist()], files=files, cells=int(len(used)), grid_m=base["grid_m"],
        geometry=dict(public=lic["public"], license=lic, source=base["geometry_source"],
                      source_xyz_sha256=hashlib.sha256(np.ascontiguousarray(xyz, "<f4").tobytes()).hexdigest(),
                      official_file=official_file(scan, base["dataset"], xyz, base["rgb"])),
        features=dict(model="LOC3D (frozen, pretrained 150 epochs on Structured3D)", checkpoint_sha256=CHECKPOINT,
                      readout="finest decoder stage (dec0), 72-D, L2-normalized per native cell", native_dimensions=72,
                      dimensions=DIMS, encoding="int8 x per-dimension scale", scale=scale.tolist(),
                      reduction="uncentered projection onto the top 32 eigenvectors of the scan's second-moment matrix; "
                                "the browser renormalizes before cosine",
                      fidelity=fidelity, source=base["features_source"]),
        pca=dict(protocol=base["pca_protocol"]),
        kmeans=dict(k=base["k"], palette=[list(GRAY)] + base["palette"].tolist(), protocol=base["kmeans_protocol"],
                    source=base["kmeans_source"], names=base.get("names", {}),
                    background="gray: points outside the annotated foreground are excluded from the fit"),
        queries=queries, camera=base["camera"])
    if "mask3d" in layers:
        label, palette, meta = layers["mask3d"]
        manifest["mask3d"] = dict(meta, palette=palette, file=write(folder, "mask3d.u8", label[disp], "u1"))
    if "agile3d" in layers:
        bits, meta = layers["agile3d"]
        for step in meta["steps"]:
            step["clicks"] = [[index[v], p] for v, p in step["clicks"]]
        manifest["agile3d"] = dict(meta, file=write(folder, "agile3d.u8", bits[disp], "u1"))
    if "parts" in layers:
        bits, meta = layers["parts"]
        for state in meta["states"]:
            state["clicks"] = [[index[v], p] for v, p in state["clicks"]]
        manifest["parts"] = dict(meta, file=write(folder, "parts.u8", bits[disp], "u1"))
    if "neighbor" in layers:
        scores, meta = layers["neighbor"]
        meta["clicks"] = [[index[v], p] for v, p in meta["clicks"]]
        stack = np.stack([np.rint(255 * np.clip(s[used], 0, 1)) for s in scores])
        manifest["neighbor"] = dict(meta, file=write(folder, "neighbor.u8", stack, "u1"))
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{scan}: {len(disp):,} points, {len(used):,} cells, layers {sorted(layers)}, r={fidelity['pearson']:.5f}", flush=True)
    return dict(scan=scan, name=NAMES[scan], dataset=base["dataset"], points=int(len(disp)),
                layers=sorted(["rgb", "pca", "similarity", "kmeans"] + list(layers)), public=lic["public"],
                mask3d=manifest.get("mask3d", {}).get("transfer"))


def build(scan):
    if scan == "scene0616_00":
        base = teaser()
    elif scan == "frl_apartment_1":
        base = replica()
    elif scan in GALLERY:
        base = gallery_scene(scan)
    elif scan.startswith("scene"):
        base = scannet_base(scan)
    else:
        dataset = next(d for d, s in CROSS_ROOMS.items() if scan in s)
        base = cross_scene(dataset, scan)
    if scan in MASK_ROOMS:
        archive = read(SITE / "static/finetuned/instance/provenance.json")
        row = next(r for r in archive["scenes"] if r["id"] == scan)
        camera = read(verified(VIS / row["camera_source"], row["camera_sha256"]))["camera"]
        base["camera"] = dict(yaw=camera["yaw_degrees"], elevation=camera["elevation_degrees"],
                              zmax=camera["display_clip"]["z_max_m"], crop=camera["display_clip"].get("xyz_crop"))
    layers = {}
    if scan != "frl_apartment_1":
        layer = mask3d(scan, base)
        if layer:
            layers["mask3d"] = layer
    if scan in AGILE_ROOMS:
        layers["agile3d"] = agile(scan, base)
    if scan in PART_ROOMS:
        layers["parts"] = parts(scan, base)
    if scan == "scene0575_01":
        layers["neighbor"] = neighbor(base)
    return base, layers


ALL = (["scene0616_00"] + GALLERY + MASK_ROOMS + AGILE_ROOMS + PART_ROOMS +
       CROSS_ROOMS["scannetpp"] + CROSS_ROOMS["s3dis"] + ["frl_apartment_1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scan", action="append", help="Export only these scans (repeatable)")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for scan in args.scan or ALL:
        base, layers = build(scan)
        rows.append(pack(scan, base, args.output, layers))
    catalog = args.output / "catalog.json"
    previous = json.loads(catalog.read_text())["scans"] if catalog.exists() else []
    merged = {r["scan"]: r for r in previous}
    merged.update({r["scan"]: r for r in rows})
    catalog.write_text(json.dumps(dict(format="loc3d-native-1", scans=[merged[s] for s in ALL if s in merged]), indent=1) + "\n")


if __name__ == "__main__":
    main()
