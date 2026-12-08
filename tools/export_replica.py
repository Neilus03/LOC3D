#!/usr/bin/env python3
"""Export the measured Replica example used in the supplementary film."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from export_scene import WORK, aligned_clusters, binary, check, digest, read, verified

SOURCE = WORK / "loc3d_vino_replica_20261110"
COMPARE = SOURCE / "instance_utonia_kmeans"
FOREGROUND = COMPARE / "foreground"
SCENE_ID = "frl_apartment_1"
CHECKPOINT_SHA = "bd11b9c19e21b4c220bd23bff0402fb73ad9a86197ef4ee5c3e4ee81229a447c"
DISPLAY_VOXEL = 0.049
SOURCE_GRID = 0.05


def export(output):
    output = output.resolve()
    check(not output.exists(), "Choose a new output directory")
    evidence = read(verified(SOURCE / "FEATURES_COMPLETE.json",
                             "fcfd3331d2c2c75266a9ce1c0f854984a36dbf1a50cc5aeda19b4bd180a58683"))
    check(evidence["checkpoint_sha256"] == CHECKPOINT_SHA and evidence["no_training"] and
          evidence["grid_size_m"] == SOURCE_GRID and evidence["readout"] == "frozen native dec0 72D",
          "Unexpected frozen LOC3D checkpoint, layer or feature stride")
    with np.load(verified(SOURCE / "scene_points_2cm.npz",
                          "7335d705e43bb183ab3d41b535a9dbf0bbf1b6f2e7d972c13ff79924c2ba70c2")) as scene:
        xyz, rgb, normals, original = (scene[k] for k in ("xyz", "rgb", "normals", "original_vertex_indices"))
    compare = read(verified(COMPARE / "COMMON_COMPARISON_COMPLETE.json",
                            "9380702d3a6ce24b113ad9320ff7467112d72ebcca3ddfe83a4d9e09fa1c4ade"))
    query = compare["query_point_2cm_index"]
    check(original[query] == compare["query_original_vertex"], "Unexpected archived bicycle click")
    feature_path = verified(COMPARE / "loc3d_common_5cm_normalized.npy",
                            "d33c4fc89afed08f850e79faa79796df7f1162493ad72097c01fd80311bf6729")
    features = np.load(feature_path)
    cells = np.load(verified(COMPARE / "point_to_common_cell.npy",
                             "a4d74cb2ce568b6bd16c87c13f1cc29ea89fb8076dcc9cf96ea6361c277491e7"))
    check(features.shape == (evidence["tokens"], 72) and cells.shape == (evidence["points"],)
          and np.isfinite(features).all() and cells.min() == 0 and cells.max() == len(features) - 1,
          "Unexpected archive dimensions")
    receipt_path = verified(FOREGROUND / "large_objects/FOREGROUND_COMPARISON_COMPLETE.json",
                            "6e0de420ed71ca1ce4c2b2da7d0f3d7b3feb56a37be6d1485ca7f02407e0af48")
    receipt = read(receipt_path)
    mask = np.load(verified(FOREGROUND / "large_objects/foreground_points.npy", receipt["foreground_mask_sha256"]))
    with np.load(verified(FOREGROUND / "gt_k/ground_truth_instances.npz", receipt["ground_truth_instances_sha256"])) as gt:
        instance = gt["point_instance_ids"]
    semantics = read(verified(FOREGROUND / "semantic_assets/habitat/info_semantic.json",
                              "9467dcdf922b8ec5d7b67fc4aa52a23b1a662d882d33e425f7bc610c2d41b88a"))
    ids = np.unique(instance[mask])
    check(len(ids) == receipt["n_gt_foreground_instances"] and
          np.array_equal(ids, receipt["foreground_mask_details"]["retained_instance_ids"]) and mask[query],
          "Foreground annotations differ from the film")
    categories = {int(obj["id"]): obj["class_name"] for obj in semantics["objects"]}
    names = {i + 1: categories[int(key)] for i, key in enumerate(ids)}

    truth = np.zeros(len(xyz), dtype=np.uint16)
    truth[mask] = np.searchsorted(ids, instance[mask]) + 1
    # Keep the film's ceiling cut and display a measured vertex near each voxel centre.
    eligible = np.flatnonzero(~((xyz[:, 2] > .65) & (normals[:, 2] < -.75)))
    grid = (xyz[eligible] - xyz.min(axis=0)) / DISPLAY_VOXEL
    voxels = np.floor(grid).astype(np.int32)
    _, inverse = np.unique(voxels, axis=0, return_inverse=True)
    distance = np.sum((grid - voxels - .5)**2, axis=1)
    order = np.lexsort((distance, inverse))
    starts = np.r_[True, inverse[order[1:]] != inverse[order[:-1]]]
    vertices = eligible[order[starts]]
    query_point = int(inverse[np.searchsorted(eligible, query)])
    vertices[query_point] = query
    check(0 < len(vertices) <= 150_000, "Display exceeds the point budget")
    check(np.array_equal(np.unique(truth[vertices]), np.arange(len(ids) + 1)),
          "Display sampling removed an annotated object")

    counts = np.bincount(cells[mask], minlength=len(features))
    check(np.count_nonzero(counts) == receipt["foreground_cells"], "Foreground feature cells disagree")
    print(f"Fitting {len(ids)} spherical clusters on {np.count_nonzero(counts):,} annotated foreground cells",
          flush=True)
    labels = aligned_clusters(features, cells, truth)
    check(np.array_equal(labels > 0, truth > 0), "Cluster labels must cover foreground only")
    kept_cells, mapping = np.unique(cells[vertices], return_inverse=True)
    with threadpool_limits(1):
        pca = PCA(n_components=24, svd_solver="randomized", random_state=42, whiten=False)
        projected = pca.fit_transform(features)
    lo, hi = np.percentile(projected[:, :3], [2, 98], axis=0)
    colors = np.rint(255 * np.clip((projected[:, :3] - lo) / np.maximum(1e-12, hi - lo), 0, 1))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "scene"
        stage.mkdir()
        model = dict(id="loc3d", name="LOC3D", layer="finest decoder stage (dec0)", native_dimensions=72,
                     checkpoint_path=Path(evidence["checkpoint"]).name, checkpoint_sha256=CHECKPOINT_SHA,
                     source="Archived frozen LOC3D embeddings used in the supplementary Replica film",
                     source_file_sha256=digest(feature_path), dimensions=24,
                     pca_explained_variance=pca.explained_variance_ratio_.tolist(),
                     features=binary(stage, "loc3d.f16", projected[kept_cells], "<f2"),
                     labels=binary(stage, "loc3d.u16", labels[vertices], "<u2"),
                     colors=binary(stage, "loc3d.rgb8", colors[kept_cells], "u1"))
        manifest = dict(version=3, placeholder=False, scene_id=SCENE_ID, scene_name="Replica apartment",
                        dataset="Replica", split="Supplementary video example", point_count=len(vertices),
                        original_point_count=len(xyz), source_grid_m=SOURCE_GRID, display_voxel_m=DISPLAY_VOXEL,
                        feature_count=len(kept_cells), background_label=0, clusters=len(ids),
                        cluster_method="foreground_spherical_native", foreground_cell_count=int(np.count_nonzero(counts)),
                        foreground_vertex_count=int(mask.sum()), display_foreground_count=int(mask[vertices].sum()),
                        foreground_mask_sha256=receipt["foreground_mask_sha256"], object_names=names,
                        query_point=query_point, camera=dict(yaw=np.deg2rad(300), pitch=np.deg2rad(54)),
                        positions=binary(stage, "positions.f32", xyz[vertices], "<f4"),
                        rgb=binary(stage, "original.rgb8", rgb[vertices], "u1"),
                        instances=binary(stage, "instances.u16", truth[vertices], "<u2"),
                        feature_indices=binary(stage, "feature-indices.u32", mapping, "<u4"),
                        source_geometry_sha256="7335d705e43bb183ab3d41b535a9dbf0bbf1b6f2e7d972c13ff79924c2ba70c2",
                        pca_method="centered, unwhitened PCA on all archived 5 cm descriptors",
                        source_url="https://github.com/facebookresearch/Replica-Dataset",
                        license_url="https://github.com/facebookresearch/Replica-Dataset/blob/main/LICENSE",
                        models=[model])
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    print(f"{output}: {len(vertices):,} measured display points, {len(kept_cells):,} feature cells", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    export(parser.parse_args().output)
