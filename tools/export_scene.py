#!/usr/bin/env python3
"""Pack frozen ScanNet point-retrieval features for the LOC3D web viewer.

The CPU path reads hash-verified evaluation outputs. The GPU path reuses the
original frozen forward functions in isolated processes, one model at a time.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

WORK = Path("/cluster/work/igp_psr/nedela")
POINT = WORK / "pointins_retrieval_20261110_v1"
MASK = WORK / "loc3d_segment3d_mosaic_eval_20261107_v1"
PARENT = POINT / "parent_manifest.json"
PARENT_SHA = "aa7e6ebba7dea882ec23856ebb7cf36452915ced41f09b418b6474b9397571b3"
CACHE = WORK / "loc3d_retrieval_scannet_val_2cm_mean_max_20261104_v1/scenes"
FILM = WORK / "loc3d_paper_film_v13_visual/source/scannet_chair_assets"
FILM_AUDIT_SHA = "779e0d60941d3ffe0e67eabff0e3cf61e08012e0470d1f7a9624e9e6a991dd52"
NATIVE_GRID = 0.02
COMMON = {
    "loc3d": ("LOC3D", "litept_sam2_selected_proposal_100k_e0150", 72, "finest decoder stage (dec0)"),
    "utonia": ("Utonia-S", "utonia_small", 972, "five native encoder stages concatenated"),
    "concerto": ("Concerto-S", "concerto_small", 992, "five native encoder stages concatenated"),
    "sonata": ("Sonata-S", "sonata_small", 992, "five native encoder stages concatenated"),
}
RELEASE = {
    "pointins": ("PointINS", 1232, "five student encoder stages concatenated",
                WORK / "pointins_shared_20261110_v1/inputs/model_last_pointins_indoor_multi.pth",
                "4a06783c7d9baf5961cfd7b7bc4f35c00c9746f5b6616285b372fa3d68472d7c",
                WORK / "pointins_shared_20261110_v1/pointins_adapter.py",
                "7cf777ac6fca0d68a3aa505f371848e64ef7c8e5d985c99401d45fbaf9d669fc"),
    "unscene3d": ("UnScene3D", 96, "final Res16UNet34C backbone features",
                  MASK / "checkpoints/unscene3d/last.ckpt",
                  "8e6faf24a67804e32270dda547a6adc249ca1b1d927446e530367a113bd56e3a",
                  MASK / "unscene3d_adapter.py",
                  "3ca10f4ee293c730bb7d0b03cfaaea143dcf3c97103d6f2e9b9f2f9381206484"),
    "mosaic3d": ("Mosaic3D", 768, "released ScanNet PPT point features",
                 MASK / "checkpoints/mosaic3d/sc.ckpt",
                 "f8eb37f266f66adb02821eed2b3e2001cbc4483abb24cd2d9e3d425f57a81cc4",
                 MASK / "mosaic3d_adapter.py",
                 "539aa0ae1e8bf532509775cfe525b4ae763546fab6301a258262185f9ce538fb"),
    "segment3d": ("Segment3D", 96, "final Res16UNet34C backbone features",
                  MASK / "checkpoints/segment3d.ckpt",
                  "2affe626b3b3fa16e11f63875cffc635eb1ffb64b16c216ce2bffd6851416f64",
                  MASK / "segment3d_adapter.py",
                  "8322d27aa8124e02065d817652da3089e2f88c66fac3f3f8ee7e78eaec0b0955"),
}
MODEL_IDS = [*COMMON, *RELEASE]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verified(path, expected):
    path = Path(path)
    check(digest(path) == expected, f"SHA-256 mismatch for {path}")
    return path


def load_module(path, expected):
    spec = importlib.util.spec_from_file_location(path.stem, verified(path, expected))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def scene_inputs(scene):
    parent = read(verified(PARENT, PARENT_SHA))
    rows = {row["scene"]: row for row in parent["scenes"]}
    check(scene in rows, f"Unknown ScanNet validation scene {scene}")
    record = rows[scene]["scannet200"]
    data = {}
    for name, key in [("xyz", "coord"), ("rgb255", "color"), ("normal", "normal")]:
        meta = record["source_files"][key]
        data[name] = np.load(verified(meta["path"], meta["sha256"]), allow_pickle=False).astype(np.float32)
    xyz = data["xyz"]
    check(xyz.shape == (record["original_points"], 3), "Unexpected vertex count")
    check(all(v.shape == xyz.shape and np.isfinite(v).all() for v in data.values()), "Invalid input arrays")
    if data["rgb255"].max() <= 1.5:
        data["rgb255"] *= 255
    data["normal"] /= np.maximum(np.linalg.norm(data["normal"], axis=1, keepdims=True), 1e-8)
    lo, hi = xyz.min(0), xyz.max(0)
    data["shift"] = np.array([(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]], dtype=np.float32)
    # This field only supplies a collision count in the evaluator's diagnostics.
    data["queries"] = np.array([], dtype=np.int64)
    cells = np.floor((xyz - data["shift"]) / NATIVE_GRID).astype(np.int64)
    grid, first, inverse = np.unique(cells, axis=0, return_inverse=True, return_index=True)
    return parent, record, data, grid, first, inverse.reshape(-1)


def model_info(model_id, parent):
    if model_id in COMMON:
        name, arm, width, layer = COMMON[model_id]
        cfg = parent["arms"][arm]
        ckpt, ckpt_sha = cfg["checkpoint"], cfg["checkpoint_sha256"]
        check(cfg["feature_dim"] == width, f"Unexpected width for {model_id}")
    else:
        name, width, layer, ckpt, ckpt_sha, _, _ = RELEASE[model_id]
    return dict(id=model_id, name=name, native_dimensions=width, layer=layer,
                checkpoint_path=str(ckpt), checkpoint_sha256=ckpt_sha)


def retained(model_id, meta, scene, grid, inverse):
    folder = CACHE / scene
    receipt = read(folder / "COMPLETE.json")
    check(receipt["status"] == "COMPLETE" and receipt["scene"] == scene and
          receipt["manifest_sha256"] == PARENT_SHA, "Unexpected evaluation receipt")
    hashes = receipt["artifacts"]
    provenance = read(verified(folder / "provenance.json", hashes["provenance.json"]))
    with np.load(verified(folder / "common_mapping.npz", hashes["common_mapping.npz"])) as mapping:
        check(np.array_equal(mapping["point_to_cell"], inverse) and np.array_equal(mapping["common_grid"], grid),
              "Point order differs from the paper's evaluation")
    arm = COMMON[model_id][1]
    proof = next(m for m in provenance["models"].values() if m["arm"] == arm)
    check(proof["strict_load"] and proof["unchanged_eval_state"] and
          proof["checkpoint_sha256"] == meta["checkpoint_sha256"] and
          proof["checkpoint"] == meta["checkpoint_path"] and
          proof["feature_dim"] == meta["native_dimensions"] and
          proof["common_grid_m"] == proof["input_grid_m"] == NATIVE_GRID, "Frozen readout mismatch")
    file = arm + "_features.npy"
    check(file in hashes, f"No retained dense output for {scene}/{model_id}; use fresh mode")
    features = np.load(verified(folder / file, hashes[file]), mmap_mode="r", allow_pickle=False)
    meta.update(source="retained frozen evaluation", source_file_sha256=hashes[file],
                encoder_state_sha256=proof["encoder_state_sha256"])
    return features


def fresh(model_id, scene, workdir):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    check(torch.cuda.is_available(), "Fresh inference needs an allocated CUDA device")
    parent, _, data, grid, _, inverse = scene_inputs(scene)
    meta = model_info(model_id, parent)
    if model_id in COMMON:
        arm = COMMON[model_id][1]
        cfg = dict(parent["arms"][arm], grid_size_m=NATIVE_GRID, evaluation_grid_size_m=NATIVE_GRID)
        source_sha = parent["evaluation_sources"]["frozen_encoder.py"]
        encoder = load_module(POINT / "reference_encoder.py", source_sha)
        model, family, _ = encoder.load_model(POINT, arm, cfg)
        state_hash = encoder.tensor_state_hash
        before = state_hash(model)
        with torch.inference_mode():
            features, native_inverse, *_ = encoder.extract_features(model, family, data, cfg, scene)
            native = features.detach().cpu().numpy()
    else:
        name, _, _, checkpoint, expected, path, source_sha = RELEASE[model_id]
        sys.path[:0] = [str(MASK / "vendor/MinkowskiEngine"), str(MASK / "vendor" / name), str(path.parent)]
        if model_id == "pointins":
            torch.manual_seed(20261110)
            np.random.seed(20261110)
        adapter = load_module(path, source_sha)
        model = adapter.load_model(verified(checkpoint, expected))
        state_hash = adapter.state_hash
        before = state_hash(model)
        args = [data["xyz"], data["rgb255"]]
        if model_id == "pointins":
            args.append(data["normal"])
        with torch.inference_mode():
            native, native_inverse, *_ = adapter.extract(model, *args, NATIVE_GRID)
    check(state_hash(model) == before, "Frozen backbone changed during extraction")
    check(native.shape[1] == meta["native_dimensions"] and native_inverse.shape == inverse.shape
          and native_inverse.min() >= 0 and native_inverse.max() < len(native), "Native point mapping mismatch")
    helper = load_module(POINT / "reference_helpers.py", parent["evaluation_sources"]["suite_helpers.py"])
    pooled, _ = helper.pool_features(native, native_inverse, inverse, np.bincount(inverse, minlength=len(grid)))
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    check(np.isfinite(norms).all() and norms.min() > 1e-8, "Invalid frozen feature norms")
    # Reproduce the evaluation's float32 CPU then CUDA normalization before
    # its float64 scoring step. The web reduction starts from this same array.
    pooled /= norms
    unit = torch.from_numpy(np.ascontiguousarray(pooled)).cuda()
    unit /= unit.norm(dim=1, keepdim=True).clamp_min(1e-12)
    np.save(workdir / "fresh.npy", unit.cpu().numpy(), allow_pickle=False)
    (workdir / "fresh.json").write_text(json.dumps(dict(encoder_state_sha256=before,
        extractor_sha256=source_sha, source="fresh frozen evaluation")))


def binary(directory, name, values, dtype):
    array = np.ascontiguousarray(values, dtype=dtype)
    check(array.nbytes < 50_000_000, f"{name} exceeds the Pages asset size limit")
    array.tofile(directory / name)
    return name


def aligned_clusters(features, inverse, truth):
    """Fit on native cells touching foreground; use instance identities only for K and colour alignment."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.cluster import kmeans_plusplus
    from threadpoolctl import threadpool_limits

    foreground = truth > 0
    cells, membership = np.unique(inverse[foreground], return_inverse=True)
    values = np.asarray(features[cells], dtype=np.float32)
    k = int(truth.max())
    check(k and len(cells) >= k and len(np.unique(truth[foreground])) == k, "Invalid foreground instances")
    check(np.isfinite(values).all(), "Nonfinite foreground descriptor")
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    check(np.all(lengths > 1e-8), "Zero foreground descriptor")
    values /= lengths
    best_score = -np.inf
    with threadpool_limits(1):
        for seed in range(5):
            centres, _ = kmeans_plusplus(values, k, random_state=seed)
            prev = None
            for _ in range(100):
                dots = values @ centres.T
                group = dots.argmax(axis=1)
                if prev is not None and np.array_equal(group, prev):
                    break
                prev = group
                sums = np.vstack([values[group == c].sum(axis=0) for c in range(k)])
                norms = np.linalg.norm(sums, axis=1)
                good = norms > 1e-8
                centres[good] = sums[good] / norms[good, None]
                if not np.all(good):
                    hardest = np.argsort(dots.max(axis=1))[:np.count_nonzero(~good)]
                    centres[~good] = values[hardest]
            dots = values @ centres.T
            score = float(dots.max(axis=1).mean())
            if score > best_score:
                best_score, best = score, dots.argmax(axis=1)
    # Match after the fit, using overlap on original foreground vertices.
    hist = np.bincount((truth[foreground].astype(np.int64)-1)*k + best[membership],
                       minlength=k*k).reshape(k, k)
    union = hist.sum(axis=0)[None, :] + hist.sum(axis=1)[:, None] - hist
    obj, cluster = linear_sum_assignment(-hist / np.maximum(union, 1))
    remap = np.zeros(k, dtype=np.uint16)
    remap[cluster] = obj + 1
    result = np.zeros(len(truth), dtype=np.uint16)
    result[foreground] = remap[best[membership]]
    return result


def encode(directory, features, keep, meta, dims, labels):
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_limits

    sample = np.asarray(features[keep], dtype=np.float32)
    check(sample.shape == (len(keep), meta["native_dimensions"]) and np.isfinite(sample).all(), "Invalid feature matrix")
    check(np.allclose(np.linalg.norm(sample, axis=1), 1, atol=0.001), "Expected unit-length evaluation descriptors")
    check(min(sample.shape) >= dims, "Scene too small for requested dimensions")
    with threadpool_limits(1):
        pca = PCA(n_components=dims, svd_solver="randomized", random_state=42, whiten=False)
        reduced = pca.fit_transform(sample)
    check(np.isfinite(pca.explained_variance_ratio_).all(), "Degenerate PCA")
    lo, hi = np.percentile(reduced[:, :3], [2, 98], axis=0)
    colors = np.rint(255 * np.clip((reduced[:, :3] - lo) / np.maximum(1e-12, hi-lo), 0, 1))
    prefix = meta["id"]
    meta.update(dimensions=dims, pca_explained_variance=pca.explained_variance_ratio_.tolist(),
                features=binary(directory, prefix + ".f16", reduced, "<f2"),
                labels=binary(directory, prefix + ".u16", labels, "<u2"),
                colors=binary(directory, prefix + ".rgb8", colors, "u1"))


def foreground_spec(record, xyz):
    with np.load(verified(record["input"], record["sha256"]), allow_pickle=False) as targets:
        check(np.array_equal(xyz, targets["xyz"]), "Ground truth vertex order mismatch")
        original = targets["labels"]
    truth = np.zeros(len(original), dtype=np.uint16)
    names = {}
    for obj in record["objects"]:
        if obj["class_name"].lower() in {"wall", "floor", "ceiling"}:
            continue
        label = len(names) + 1
        idx = original == obj["index"]
        check(idx[obj["query_vertex"]], "Object query and stored target index disagree")
        check(int(idx.sum()) == obj["vertices"], "Object vertex count mismatch")
        truth[idx] = label
        names[label] = obj["class_name"]
    check(bool(names), "No annotated foreground")
    return truth, names


def display_metadata(stage, truth, inverse, vertices, names):
    return dict(cluster_method="foreground_spherical_native", background_label=0,
                foreground_cell_count=len(np.unique(inverse[truth > 0])),
                foreground_vertex_count=int(np.count_nonzero(truth)),
                display_foreground_count=int(np.count_nonzero(truth[vertices])),
                clusters=len(names), object_names=names,
                instances=binary(stage, "instances.u16", truth[vertices], "<u2"))


def film_model(audit, model_id, meta, grid, inverse, truth):
    """Read the verified native features and the film's foreground-fit cluster permutation."""
    def source(key):
        spec = audit["sources"][model_id + "_" + key]
        return verified(spec["path"], spec["sha256"])

    evidence = read(source("metadata"))
    result = read(source("archived_kmeans"))
    check(evidence["status"] == result["status"] == "COMPLETE" and evidence["strict_load"]
          and evidence["checkpoint_sha256"] == result["checkpoint_sha256"] == meta["checkpoint_sha256"]
          and evidence["physical_grid_size_m"] == result["feature_grid_m"] == NATIVE_GRID
          and evidence["arm"] == result["arm"] == COMMON[model_id][1] and result["foreground_only"]
          and result["state_sha256"] == audit["sources"][model_id + "_assignments"]["sha256"]
          and result["feature_sha256"] == evidence["features_sha256"] and result["setting"] == "fg_native2",
          "Film foreground evaluation identity mismatch")
    with np.load(source("mapping")) as mapping:
        check(np.array_equal(inverse, mapping["original_vertex_to_cell"])
              and np.array_equal(grid, mapping["common_grid"]), "Film geometry mapping mismatch")
    foreground = truth > 0
    cells, membership = np.unique(inverse[foreground], return_inverse=True)
    check(len(cells) == result["fit_cells"] and foreground.sum() == result["scored_vertices"]
          and truth.max() == result["K"], "Film foreground population mismatch")
    with np.load(source("assignments")) as fit:
        mapping = fit["cluster_to_gt"]
        check(np.array_equal(np.sort(mapping), np.arange(result["K"]))
              and fit["selected_restart"].item() == result["selected_restart"], "Invalid saved film fit")
        labels = np.zeros(len(truth), dtype=np.uint16)
        labels[foreground] = 1 + mapping[fit["restart_cell_clusters"][result["selected_restart"], membership]]
    prepared = audit["prepared"]
    with np.load(verified(FILM / prepared["name"], prepared["sha256"])) as figures:
        check(np.array_equal(labels.astype(np.int32)-1, figures[model_id + "_kmeans_label"]),
              "Point labels disagree with the film")
    features = np.load(source("features"), mmap_mode="r", allow_pickle=False)
    meta.update(source="retained native descriptors and foreground fit from the film",
                encoder_state_sha256=evidence["state"], source_file_sha256=evidence["features_sha256"],
                foreground_fit_sha256=audit["sources"][model_id + "_assignments"]["sha256"])
    return features, labels


def retain_queries(first, keep, display_grid, inverse, truth, original_queries):
    """Keep exact annotated query vertices as display voxel representatives where possible."""
    display_indices = {tuple(display_grid[cell]): i for i, cell in enumerate(keep)}
    vertices = first[keep].copy()
    queries = {}
    occupied = set()
    for vertex in original_queries:
        cell = inverse[vertex]
        index = display_indices[tuple(display_grid[cell])]
        label = int(truth[vertex])
        if label and index not in occupied and label not in queries:
            vertices[index] = vertex
            keep[index] = cell
            queries[label] = index
            occupied.add(index)
    return vertices, queries


def export(a):
    parent, record, data, grid, first, inverse = scene_inputs(a.scene)
    film = None
    if a.mode == "film":
        film = read(verified(FILM / "feature_color_audit.json", FILM_AUDIT_SHA))
        check(a.scene == film["scene"] and film["grid_cm"] == 2
              and record["sha256"] == film["sources"]["scene"]["sha256"], "Unknown film scene")
    ids = a.models or (list(film["models"]) if film else list(COMMON) if a.mode == "retained" else MODEL_IDS)
    check(not film or all(i in film["models"] for i in ids), "Unavailable film encoder")
    check(len(set(ids)) == len(ids), "Duplicate model")
    check(a.mode == "fresh" or all(m in COMMON for m in ids), "Selected model requires fresh mode")
    check(a.voxel >= NATIVE_GRID and np.isfinite(a.voxel), "Display voxel must be at least 0.02 m")
    check(16 <= a.dimensions <= 32, "Use 16–32 PCs")
    truth, names = foreground_spec(record, data["xyz"])
    # Retain a single original vertex and its evaluation-cell descriptor in each display voxel.
    centers = data["xyz"][first]
    display_grid = np.floor((centers - data["shift"]) / a.voxel).astype(np.int64)
    _, keep = np.unique(display_grid, axis=0, return_index=True)
    check(len(keep) <= 150_000, "More than 150,000 display points; increase --voxel")
    output = a.output.resolve()
    check(not output.exists(), f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".loc3d-", dir=output.parent) as temp:
        stage = Path(temp) / "scene"
        stage.mkdir()
        original_queries = [obj["query_vertex"] for obj in record["objects"]]
        if film:
            chair = film["chair_selection"]
            original_queries = [chair["clicked_mesh_vertex"], chair["other_mesh_vertex"], *original_queries]
        vertices, queries = retain_queries(first, keep, display_grid, inverse, truth, original_queries)
        manifest = dict(version=2, placeholder=False, scene_id=a.scene, dataset="ScanNet v2", split="validation",
            point_count=len(keep), original_point_count=len(data["xyz"]), source_grid_m=NATIVE_GRID,
            display_voxel_m=a.voxel, object_queries=queries, query_point=next(iter(queries.values()), None),
            **display_metadata(stage, truth, inverse, vertices, names),
            color_method="independent per-model PCA, 2nd to 98th percentile per channel",
            pca_method="centered, unwhitened PCA on displayed unit-length descriptors",
            positions=binary(stage, "positions.f32", data["xyz"][vertices], "<f4"),
            rgb=binary(stage, "original.rgb8", data["rgb255"][vertices].round(), "u1"),
            original_coord_sha256=record["source_files"]["coord"]["sha256"], parent_manifest_sha256=PARENT_SHA,
            models=[])
        if film:
            pose = read(verified(FILM / "end_pose.json", "efa21166e05ab5c893a5da650720375dcb5b3947b957de7d7aa34e8883876ff5"))
            manifest["camera"] = dict(yaw=float(np.arctan2(pose["right"][1], pose["right"][0])),
                                      pitch=float(np.deg2rad(pose["elevation_degrees"])),
                                      ceiling_m=float(data["xyz"][original_queries[0],2] + 0.95))
            manifest["film_audit_sha256"] = FILM_AUDIT_SHA
        for model_id in ids:
            meta = model_info(model_id, parent)
            print(f"Exporting {model_id} on {a.scene}", flush=True)
            with tempfile.TemporaryDirectory(prefix="loc3d-features-") as scratch:
                if film:
                    features, labels = film_model(film, model_id, meta, grid, inverse, truth)
                elif a.mode == "retained":
                    features = retained(model_id, meta, a.scene, grid, inverse)
                else:
                    tempdir = Path(scratch)
                    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "_infer",
                                    model_id, a.scene, scratch], check=True)
                    meta.update(read(tempdir / "fresh.json"))
                    features = np.load(tempdir / "fresh.npy", mmap_mode="r", allow_pickle=False)
                check(features.shape == (len(grid), meta["native_dimensions"]), "Wrong common-cell array shape")
                if not film:
                    labels = aligned_clusters(features, inverse, truth)
                encode(stage, features, keep, meta, a.dimensions, labels[vertices])
                del features
            manifest["models"].append(meta)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    print(output / "manifest.json")


def gallery_display_vertices(xyz, query_vertex, requested_voxel):
    """Sample measured vertices for display independently of the feature grid."""
    spacing = requested_voxel if requested_voxel is not None else 0.018
    check(np.isfinite(spacing) and spacing > 0, "Display voxel width must be positive")
    offset_xyz = xyz - xyz.min(axis=0)
    while True:
        coords = np.floor(offset_xyz / spacing).astype(np.int64)
        keys = np.ravel_multi_index(coords.T, coords.max(axis=0) + 1)
        unique, cells = np.unique(keys, return_inverse=True)
        if len(unique) <= 150_000:
            break
        check(requested_voxel is None, "More than 150,000 display points; increase --voxel")
        spacing = np.ceil(spacing * np.sqrt(len(unique) / 145_000) * 1000) / 1000

    # A measured sample near each voxel centre reduces clumping along surfaces.
    # Retain the exact saved click even if another vertex lies closer to its centre.
    offsets = offset_xyz / spacing - coords - 0.5
    distances = np.einsum("ij,ij->i", offsets, offsets)
    order = np.lexsort((distances, keys))
    starts = np.r_[True, keys[order[1:]] != keys[order[:-1]]]
    vertices = order[starts]
    query_point = int(cells.reshape(-1)[query_vertex])
    vertices[query_point] = query_vertex
    return vertices, float(spacing), query_point


def gallery_export(a):
    """Package the paper gallery's sealed 5 cm features and foreground-only clustering."""
    check(a.dataset and Path(a.scene).name == a.scene, "Give a gallery dataset and scene")
    check(a.models is None or a.models == ["loc3d"], "Gallery receipts cover LOC3D")
    check(16 <= a.dimensions <= 32, "Use 16–32 PCs")
    folder = WORK / "loc3d_100_scene_gallery_20261118_v1" / a.dataset / a.scene
    done = read(folder / "COMPLETE.json")
    proof = done["models"]["loc3d"]
    receipt = read(verified(folder / "loc3d_foreground_COMPLETE.json", proof["foreground_receipt_sha256"]))
    refsha = "3380d5d2bd301972e136ebf2618575008c6c7ccf69ab5cc20bb546a8bd181d5d"
    parent = read(verified(PARENT, PARENT_SHA))
    meta = model_info("loc3d", parent)
    check(done["status"] == receipt["status"] == "COMPLETE" and done["scene"] == receipt["scene"] == a.scene
          and done["dataset"] == receipt["dataset"] == a.dataset and done["manifest_sha256"] == refsha
          and done["grid_m"] == receipt["grid_m"] == 0.05 and receipt["state_before"] == receipt["state_after"]
          and receipt["checkpoint_sha256"] == meta["checkpoint_sha256"], "Gallery feature provenance mismatch")
    spec = read(verified(folder / "foreground_spec.json", receipt["foreground_spec_sha256"]))
    fgids = np.asarray(spec["object_ids"])
    check(len(fgids) == receipt["K"] == spec["K"] and "non-wall/floor/ceiling" in spec["scope"],
          "Invalid gallery foreground")
    ref = WORK / "loc3d_retrieval_s3dis_scannetpp_2cm_max_20261105_v1/input_manifest.json"
    rows = read(verified(ref, refsha))["scenes"]
    row = next(r for r in rows if r["dataset"] == a.dataset and r["scene"] == a.scene)
    with np.load(verified(folder / "geometry.npz", done["geometry_sha256"])) as values:
        xyz, rgb, inverse = values["xyz"], values["rgb255"], values["point_to_cell"]
        cell_count = len(values["common_grid"])
    check(len(xyz) == len(inverse) == len(rgb) == done["points"] and cell_count == done["cells"], "Gallery geometry mismatch")
    names = {}
    truth = np.zeros(len(xyz), dtype=np.uint16)
    if a.dataset == "s3dis":
        inputs = WORK / "loc3d_mask3d_zero_shot_s3dis_scannetpp_20261103_v1/inputs/s3dis/Area_5" / a.scene
        annotations = {}
        for kind in ("instance", "segment"):
            path = inputs / (kind + ".npy")
            annotations[kind] = np.load(verified(path, row["source_hashes"][str(path)])).reshape(-1)
        classes = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
                   "table", "chair", "sofa", "bookcase", "board", "clutter"]
        for index, raw in enumerate(fgids, 1):
            mask = annotations["instance"] == raw
            sem = annotations["segment"][mask]
            label = int(np.bincount(sem[(sem >= 0) & (sem < len(classes))]).argmax())
            check(label >= 3, "Background class in foreground")
            names[index] = classes[label]
            truth[mask] = index
    else:
        path = WORK / "scannetpp_data/data" / a.scene / "scans/segments_anno.json"
        groups = {int(g["objectId"]): g for g in read(verified(path, row["source_hashes"][str(path)]))["segGroups"]}
        for index, raw in enumerate(fgids, 1):
            group = groups[int(raw)]
            indices = np.unique(np.asarray(group["segments"], dtype=np.int64))
            truth[indices[truth[indices] == 0]] = index
            names[index] = group["label"]
    fg = truth > 0
    check(np.count_nonzero(fg) == spec["foreground_points"], "Gallery foreground vertex mismatch")
    cell_ids = np.unique(inverse)
    check(np.array_equal(cell_ids, np.arange(cell_count)), "Missing gallery cells")
    features = np.load(verified(folder / "loc3d_features.npy", receipt["feature_sha256"]), mmap_mode="r")
    check(features.shape == (cell_count, meta["native_dimensions"]), "Invalid gallery feature shape")
    with np.load(verified(folder / "loc3d_foreground_clusters.npz", receipt["foreground_clusters_sha256"])) as clusters:
        k = len(fgids)
        check(np.array_equal(clusters["object_ids"], fgids) and
              np.array_equal(clusters["foreground_cells"], np.unique(inverse[fg])) and
              np.array_equal(np.sort(clusters["object_cluster"]), np.arange(k)), "Gallery foreground fit mismatch")
        color_id = np.empty(k, dtype=np.uint16)
        color_id[clusters["object_cluster"]] = np.arange(1, k+1)
        assigned = clusters["cell_clusters"]
    render = read(folder / "foreground/render_provenance.json")
    check(render["status"] == "COMPLETE" and render["scene"] == a.scene and render["foreground_K"] == k
          and render["scene_marker_sha256"] == digest(folder / "COMPLETE.json"), "Gallery camera provenance mismatch")
    camera = render["camera"]
    basis = camera["basis_right_up_towards_camera"]
    query_vertex = render["query"]["original_vertex"]
    check(0 <= query_vertex < len(xyz), "Gallery query vertex is outside the scene")
    vertices, voxel, query_point = gallery_display_vertices(xyz, query_vertex, a.voxel)
    feature_indices = inverse[vertices]
    shown = fg[vertices]
    labels = np.zeros(len(vertices), dtype=np.uint16)
    labels[shown] = color_id[assigned[feature_indices[shown]]]
    meta.update(source="retained 5 cm gallery", source_file_sha256=receipt["feature_sha256"],
                encoder_state_sha256=receipt["state_before"])
    output = a.output.resolve()
    check(not output.exists(), f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".loc3d-", dir=output.parent) as temp:
        stage = Path(temp) / "scene"
        stage.mkdir()
        encode(stage, features, cell_ids, meta, a.dimensions, labels)
        manifest = dict(version=3, placeholder=False, scene_id=a.scene,
                        dataset="S3DIS" if a.dataset == "s3dis" else "ScanNet++",
                        split="Area 5" if a.dataset == "s3dis" else "validation",
                        point_count=len(vertices), original_point_count=len(xyz), source_grid_m=0.05,
                        display_voxel_m=voxel, **display_metadata(stage, truth, inverse, vertices, names),
                        feature_count=cell_count,
                        feature_indices=binary(stage, "feature-indices.u32", feature_indices, "<u4"),
                        positions=binary(stage, "positions.f32", xyz[vertices], "<f4"),
                        rgb=binary(stage, "original.rgb8", rgb[vertices].round(), "u1"),
                        camera=dict(yaw=float(np.arctan2(basis[1][0], basis[0][0])),
                                    pitch=float(np.arcsin(basis[2][2])),
                                    ceiling_m=camera["display_clip"]["z_max_m"]),
                        query_point=query_point,
                        foreground_fit_sha256=receipt["foreground_clusters_sha256"],
                        source_geometry_sha256=done["geometry_sha256"], parent_manifest_sha256=refsha,
                        pca_method="centered, unwhitened PCA on the original 5 cm unit-length descriptors",
                        color_method="independent per-model PCA, 2nd to 98th percentile per channel", models=[meta])
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        stage.rename(output)
    print(output / "manifest.json")


def main():
    if sys.argv[1:2] == ["_infer"]:
        fresh(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True, help="Scene ID in the selected dataset")
    p.add_argument("--output", type=Path, required=True, help="New directory to publish atomically")
    p.add_argument("--mode", choices=("fresh", "retained", "gallery", "film"), default="fresh")
    p.add_argument("--dataset", choices=("s3dis", "scannetpp"), help="Required for gallery mode")
    p.add_argument("--models", nargs="+", choices=MODEL_IDS, help="Default: every model available for this mode")
    p.add_argument("--voxel", type=float, help="Display voxel width in metres (0.035 for ScanNet; gallery starts at 0.018 and adapts to the point budget)")
    p.add_argument("--dimensions", type=int, default=24)
    args = p.parse_args()
    if args.mode == "gallery":
        gallery_export(args)
    else:
        check(args.dataset is None, "--dataset applies to gallery mode")
        args.voxel = 0.035 if args.voxel is None else args.voxel
        export(args)


if __name__ == "__main__":
    main()
