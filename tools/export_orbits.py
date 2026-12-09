#!/usr/bin/env python3
"""Render a set of paired qualitative turntables without packaging benchmark geometry."""
import argparse
import colorsys
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment

from export_scene import WORK, check, digest, read, verified

ARM = "litept_sam2_selected_proposal_100k_e0150"
CHECKPOINT = "bd11b9c19e21b4c220bd23bff0402fb73ad9a86197ef4ee5c3e4ee81229a447c"
CACHE = WORK / "loc3d_kmeans_fullval_2cm_5cm_20261030_v1"
SCAN = WORK / "delimit3d_feature_clustering_scannet200_20261022_v1/inputs"
VIS = WORK / "loc3d_visual_reset_20261107"
CROSS = WORK / "loc3d_100_scene_gallery_20261118_v1"
VIDEO = WORK / "loc3d_fig8to10_films_085_20261123/scannet"
SITE = Path(__file__).resolve().parents[1]
FRAMES, ROWS, COLS, WIDTH, HEIGHT = 24, 6, 4, 540, 420

SETS = {
    "ScanNet": [
        ("scene0616_00", "Teaser living room"), ("scene0187_01", "Armchairs"),
        ("scene0217_00", "Dining chairs"), ("scene0355_00", "Adjacent chairs"),
        ("scene0549_01", "Table and chairs"), ("scene0575_01", "Neighboring chairs"),
        ("scene0552_00", "Adjacent tables and chairs"), ("scene0329_01", "Facing sofas"),
        ("scene0651_02", "Chair interaction"), ("scene0704_00", "Table interaction"),
        ("scene0488_01", "Kitchen cabinets interaction"), ("scene0549_00", "Sofa interaction"),
        ("scene0378_00", "Office chair parts"), ("scene0278_00", "Molded chair parts"),
        ("scene0316_00", "Pedestal table parts"),
    ],
    "ScanNet++": [
        ("21d970d8de", "Tiered seating"), ("09c1414f1b", "Room 09c1414f1b"),
        ("13c3e046d7", "Room 13c3e046d7"), ("5ee7c22ba0", "Copy room"),
        ("fb5a96b1a2", "Room fb5a96b1a2"),
    ],
    "S3DIS": [(key, key.replace("_", " ").title()) for key in
              ("lobby_1", "office_4", "office_25", "office_36", "office_41")],
}
MASK_ROOMS = {"scene0552_00", "scene0329_01"}
PARTS = WORK / "interactive_full_labels_20261123_v1"
PART_ROOMS = {"scene0378_00", "scene0278_00", "scene0316_00"}

HEAT = np.asarray([[35, 57, 94], [64, 117, 143], [116, 177, 183], [210, 224, 200],
                   [250, 222, 137], [237, 139, 62], [173, 45, 45]])
MASK_ARCHIVE = read(SITE / "static/finetuned/instance/provenance.json")
AGILE = read(SITE / "static/finetuned/interactive/manifest.json")
AGILE_BY_SCENE = {case["scene"]: case for case in AGILE["examples"]}


def palette(n, phase=.565):
    return 255 * np.asarray([colorsys.hsv_to_rgb((phase + i * .61803398875) % 1, .72, .92) for i in range(n)])


def heat(scores):
    x = np.clip(scores, 0, 1) * (len(HEAT) - 1)
    low = np.minimum(x.astype(int), len(HEAT) - 2)
    fraction = (x - low)[:, None]
    return HEAT[low] * (1 - fraction) + HEAT[low + 1] * fraction


def pca_colors(features):
    feat = features.astype("f8")
    feat -= feat.mean(axis=0)
    _, basis = np.linalg.eigh(feat.T @ feat)
    basis = basis[:, -3:][:, ::-1]
    basis *= np.sign(basis[np.argmax(abs(basis), axis=0), np.arange(3)])
    scores = feat @ basis
    radius = np.quantile(np.abs(scores), .99)
    return 255 * np.clip(.5 + scores / (2 * radius), 0, 1)


def cut(xyz, camera):
    keep = np.ones(len(xyz), bool)
    clip = camera["display_clip"]
    if clip["z_max_m"] is not None:
        keep &= xyz[:, 2] <= clip["z_max_m"]
    for i, (lo, hi) in enumerate(clip.get("xyz_crop") or []):
        keep &= (xyz[:, i] >= lo) & (xyz[:, i] <= hi)
    return keep


def cross_scene(dataset, scene):
    key = {"ScanNet++": "scannetpp", "S3DIS": "s3dis"}[dataset]
    folder = CROSS / key / scene
    complete = read(folder / "COMPLETE.json")
    proof = complete["models"]["loc3d"]
    receipt = read(verified(folder / "loc3d_foreground_COMPLETE.json", proof["foreground_receipt_sha256"]))
    check(receipt["checkpoint_sha256"] == CHECKPOINT and receipt["state_before"] == receipt["state_after"] and
          receipt["status"] == "COMPLETE", "Unexpected cross-dataset LOC3D checkpoint")
    spec = read(verified(folder / "foreground_spec.json", receipt["foreground_spec_sha256"]))
    render = read(folder / "foreground/render_provenance.json")
    check(render["scene_marker_sha256"] == digest(folder / "COMPLETE.json"), "Mismatched render receipt")
    with np.load(verified(folder / "geometry.npz", complete["geometry_sha256"])) as z:
        xyz, rgb, inv = z["xyz"], z["rgb255"], z["point_to_cell"]
    ids = spec["object_ids"]
    foreground = np.zeros(len(xyz), bool)
    if key == "s3dis":
        p = WORK / "loc3d_mask3d_zero_shot_s3dis_scannetpp_20261103_v1/inputs/s3dis/Area_5" / scene
        foreground = np.isin(np.load(p / "instance.npy").reshape(-1), ids)
    else:
        p = WORK / "scannetpp_data/data" / scene / "scans/segments_anno.json"
        for obj in read(p)["segGroups"]:
            if obj["objectId"] in ids:
                foreground[np.asarray(obj["segments"], dtype=np.int64)] = True
    with np.load(verified(folder / "loc3d_foreground_clusters.npz", receipt["foreground_clusters_sha256"])) as f:
        check(np.array_equal(f["foreground_cells"], np.unique(inv[foreground]))
              and int(foreground.sum()) == spec["foreground_points"] and np.array_equal(f["object_ids"], ids),
              "Foreground cells differ from the verified fit")
        lookup = np.argsort(f["object_cluster"])
        clusters = np.full_like(rgb, 209, dtype="f4")
        clusters[foreground] = palette(len(ids))[lookup[f["cell_clusters"][inv[foreground]]]]
    features = np.load(verified(folder / "loc3d_features.npy", receipt["feature_sha256"]))
    query = render["query"]["original_vertex"]
    layers = dict(rgb=rgb, pca=pca_colors(features)[inv], query=heat(features @ features[inv[query]])[inv], clusters=clusters)
    camera = render["camera"]
    return xyz, layers, cut(xyz, camera), camera["yaw_degrees"], query, {"gridCm": 5, "k": len(ids), "source": "Supplementary scene gallery"}


def mask_colors(scene, xyz, rgb):
    record = next(row for row in MASK_ARCHIVE["scenes"] if row["id"] == scene)["layers"]["loc3d-600"]
    receipt_path = verified(VIS / record["complete_receipt"], record["complete_sha256"])
    receipt = read(receipt_path)
    check(receipt["checkpoint_sha256"] == MASK_ARCHIVE["checkpoints"]["loc3d-600"]["checkpoint_sha256"],
          "Unexpected Mask3D checkpoint")
    with np.load(verified(receipt_path.parent / "scene.npz", receipt["scene_sha256"])) as geometry:
        check(np.array_equal(geometry["points"], xyz), "Mask3D vertex order differs from the frozen features")
        truth = geometry["labels"]
    with np.load(verified(receipt_path.parent / "proposals.npz", receipt["proposals_sha256"])) as p:
        masks, scores = p["masks"].astype(bool), p["scores"]
    kept = []
    for i in np.argsort(-scores, kind="stable"):
        mask = masks[i]
        if scores[i] < .25 or mask.sum() < 100:
            continue
        if any(np.count_nonzero(mask & masks[j]) / np.count_nonzero(mask | masks[j]) > .5 for j in kept):
            continue
        kept.append(i)
        if len(kept) == 20:
            break
    ids = np.unique(truth[truth >= 1])
    iou = np.zeros((len(kept), len(ids)))
    for row, i in enumerate(kept):
        for col, label in enumerate(ids):
            target = truth == label
            iou[row, col] = np.count_nonzero(masks[i] & target) / np.count_nonzero(masks[i] | target)
    a, b = linear_sum_assignment(-iou)
    matches = {i: j for i, j in zip(a, b) if iou[i, j] >= .1}
    colors = palette(len(ids) + len(kept), phase=0)
    unclaimed = np.ones(len(xyz), bool)
    output = rgb.astype(float)
    for row, i in enumerate(kept):
        visible = unclaimed & masks[i]
        output[visible] = .28 * rgb[visible] + .72 * colors[matches.get(row, len(ids) + row)]
        unclaimed[visible] = False
    return output


def teaser():
    source = WORK / "loc3d_teaser_utonia_gt_background_gray_20261028_v1"
    record = next(r for r in read(source / "provenance.json")["scenes"] if r["scene"] == "scene0616_00")
    audit = read(SITE / "tools/teaser-camera.json")
    folder = WORK / "loc3d_foreground_kmeans_20261107_v1"
    item = record["arms"][ARM]
    with np.load(verified(record["scene_input"], audit["raw_geometry_sha256"])) as x:
        xyz, rgb, truth, inv = x["xyz"], x["rgb255"], x["labels"], x["point_to_cell"]
    with np.load(verified(item["state"], audit["pca_cosine_state_sha256"])) as native:
        check(np.array_equal(inv,native["original_vertex_to_cell"]), "Teaser geometry mapping mismatch")
        pca = 255 * np.clip(.5 + native["pca_scores"][inv] / (2*.7272914055881292), 0, 1)
        query = heat(native["query_cosine"])[inv]
    with np.load(verified(folder / (ARM + "_state.npz"), audit["render_archive_state_sha256"])) as fit:
        foreground = truth >= 0
        check(np.array_equal(fit["foreground_cells"], np.unique(inv[foreground])), "Teaser foreground fit mismatch")
        colors = np.asarray([obj["rgb"] for obj in sorted(record["palette"], key=lambda o: o["target_index"])])
        clusters = np.full_like(rgb, 201, dtype="f4")
        clusters[foreground] = colors[fit["cluster_to_gt"][fit["selected_all_cell_clusters"][inv[foreground]]]]
    camera = record["camera"]
    return xyz, dict(rgb=rgb, pca=pca, query=query, clusters=clusters), cut(xyz, camera), camera["yaw_degrees"], audit["query_vertex"], {"gridCm": 5, "k": audit["K"], "source": "Teaser · Fig. 1"}


def scan_scene(scene):
    if scene == "scene0616_00":
        return teaser()
    prepared = next(iter(VIDEO.glob("*_" + scene)), None)
    if prepared:
        info = read(prepared / "info.json")
        with np.load(prepared / "scene.npz") as x:
            layers = dict(rgb=x["rgb"], pca=x["pca_loc3d"], query=heat(x["cosine_loc3d"]), clusters=x["cluster_loc3d"])
            return x["xyz"], layers, x["display_mask"], info["paper_camera"]["yaw_degrees"], int(x["query"]), {"gridCm": 2, "k": info["k"], "source": "Supplementary scene gallery"}

    metadata = read(CACHE / "data" / scene / ARM / "COMPLETE.json")
    check(metadata["checkpoint_sha256"] == CHECKPOINT and metadata["strict_load"], "Unexpected ScanNet feature identity")
    with np.load(verified(SCAN / scene / "scene.npz", metadata["scene_input_sha256"])) as x:
        xyz, rgb, truth = x["xyz"], x["rgb255"], x["labels"]
    with np.load(verified(metadata["mapping"], metadata["mapping_sha256"])) as m:
        inv = m["original_vertex_to_cell"]
    features = np.load(verified(metadata["features"], metadata["features_sha256"]))
    fit = read(CACHE / "results" / scene / ARM / "scannet200_fg_native2.json")
    foreground = truth >= 0
    k = fit["K"]
    cells, membership = np.unique(inv[foreground], return_inverse=True)
    with np.load(verified(fit["state"], fit["state_sha256"])) as m:
        check(len(cells) == fit["fit_cells"] and fit["feature_sha256"] == metadata["features_sha256"], "Unexpected ScanNet foreground support")
        cluster = m["restart_cell_clusters"][fit["selected_restart"]]
        clusters = np.full_like(rgb, 209, dtype="f4")
        clusters[foreground] = palette(k)[m["cluster_to_gt"][cluster[membership]]]
    objects = read(SCAN / scene / "target.json")["objects"]
    query = max(objects, key=lambda obj: obj["vertices"])["query_vertex"]
    origin = xyz[:, 2].min()
    keep = xyz[:, 2] <= origin + 2.02
    if scene in MASK_ROOMS:
        rec = next(row for row in MASK_ARCHIVE["scenes"] if row["id"] == scene)
        camera = read(verified(VIS / rec["camera_source"], rec["camera_sha256"]))["camera"]
        keep = cut(xyz, camera)
        yaw = camera["yaw_degrees"]
    else:
        yaw = 135
    layers = dict(rgb=rgb, pca=pca_colors(features)[inv], query=heat(features @ features[inv[query]])[inv], clusters=clusters)
    if scene in MASK_ROOMS:
        layers["mask3d"] = mask_colors(scene, xyz, rgb)
    return xyz, layers, keep, yaw, query, {"gridCm": 2, "k": k, "source": "ScanNet-v2 validation"}


def agile_colors(path, scene, xyz, rgb):
    case = AGILE_BY_SCENE[scene]
    source = path / f"{scene}_object{case['source']['object_id']}"
    receipt = read(source / "COMPLETE.json")
    check(receipt["benchmark_replay_matches_at_1e6"] and
          receipt["identity"]["checkpoint_sha256"] == AGILE["checkpoint"]["sha256"] and
          digest(Path(receipt["benchmark_episode"])) == case["source"]["official_episode_sha256"], "AGILE3D replay provenance mismatch")
    with np.load(verified(source / "episode.npz", receipt["episode_sha256"])) as episode:
        check(np.allclose(episode["points"], xyz, rtol=0, atol=1e-5), "AGILE3D vertex order differs")
        last = case["steps"][-1]["clicks"]
        check(receipt["frames"][last]["actual_clicks"] == last, "Unexpected AGILE3D replay step")
        mask = episode["predictions"][last].astype(bool)
    layer = rgb.astype(float)
    layer[mask] = .28 * layer[mask] + .72 * np.array([124, 75, 203])
    markers = [(item["point_index"], item["polarity"]) for item in receipt["frames"][last]["clicks"]]
    check(markers == [(item["vertex"], item["polarity"]) for item in case["source"]["clicks"]], "Published AGILE3D clicks differ")
    return layer, markers, last


def part_scene(scene):
    figure = read(PARTS / "paper_figure/selected/source/provenance.json")
    row = next(item for item in figure["rows"] if item["scene"] == scene)
    office = scene == "scene0378_00"
    geometry = SCAN / scene / "scene.npz"
    if office:
        folder = PARTS / "native" / scene
        receipt = read(folder / "COMPLETE.json")
        meta = read(verified(folder / "metadata.json", receipt["sha256"]["metadata.json"]))
        audit = read(verified(folder / "render_audit.json", receipt["sha256"]["render_audit.json"]))
        geometry = verified(geometry, meta["source_geometry_sha256"])
        mapping = verified(Path(meta["features"]["loc3d"]["file"]).parent / "point_maps.npz", meta["point_map_sha256"])
        yaw = audit["camera"]["azimuth_degrees"]
        bounds = audit["bounds_m"]
        keys = ["click_01", "click_03", "back_click_02"]
        sources = {model: verified(folder / (model + ".npz"), receipt["sha256"][model + ".npz"])
                   for model in ("loc3d", "segment3d")}
    else:
        audit = read(PARTS / "figures" / scene / "render.json")
        input_row = next(item for item in read(WORK / "interactive_20scenes_20261118_v1/manifest.json")["scenes"]
                         if item["scene"] == scene)
        yaw = audit["camera"]["azimuth"]
        bounds = audit["crop_bounds_xyz"]
        keys = [state["key"] for state in row["states"]]
        mapping = verified(input_row["point_maps"], audit["point_maps_sha256"])
        sources = {model: verified(spec["predictions"], spec["sha256"])
                   for model, spec in audit["prediction_sources"].items()}
        meta = read(Path(audit["prediction_sources"]["loc3d"]["metadata"]))
        geometry = verified(input_row["source_geometry"], meta["source_geometry_sha256"])
    with np.load(geometry) as data:
        xyz, rgb = data["xyz"], data["rgb255"]
    with np.load(mapping) as data:
        inverse = data["inverse"]
        representatives = data["representatives"]
    check(len(inverse) == len(xyz) and np.array_equal(inverse[representatives], np.arange(len(representatives))),
          "Invalid part study mapping")
    low, high = np.asarray(bounds)
    keep = np.all((xyz >= low) & (xyz <= high), axis=1)
    values, markers = {"rgb": rgb}, {}
    for model, source in sources.items():
        with np.load(source) as masks:
            for i, key in enumerate(keys, 1):
                mode = f"parts-{model}-{i}"
                mask = masks[key][inverse].astype(bool)
                record = (audit["panels"] if office else audit["counts"])[model][key]
                check(mask.sum() == record.get("positive_vertices", record.get("foreground_vertices")) and
                      np.count_nonzero(mask & ~keep) == record["outside_crop"], "Part mask differs from figure")
                paint = rgb.astype(float)
                paint[mask] = .25 * rgb[mask] + .75 * np.array([29, 138, 180])
                values[mode] = paint
                markers[mode] = [(audit["marker_vertices"][str(c["token"])]["vertex"] if office
                                  else int(representatives[c["token"]]), c["sign"])
                                 for c in row["states"][i-1]["clicks"]]
    return xyz, values, keep, yaw, None, {"source": "Supplementary Fig. 2 · ScanNet-v2 validation",
                                          "partSteps": [step["target"] for step in row["states"]]}, markers


def render(job):
    dataset, (scene, name), output, agile = job
    if scene in PART_ROOMS:
        xyz, values, keep, yaw, query, note, markers = part_scene(scene)
    else:
        xyz, values, keep, yaw, query, note = scan_scene(scene) if dataset == "ScanNet" else cross_scene(dataset, scene)
        markers = {}
    if agile and scene in AGILE_BY_SCENE:
        values["agile3d"], markers["agile3d"], note["clicks"] = agile_colors(agile, scene, xyz, values["rgb"])
    if query is not None:
        markers["query"] = [(query, None)]
    check(np.isfinite(xyz).all() and np.count_nonzero(keep) > 0, "Invalid scan geometry")
    ids = np.flatnonzero(keep)
    xyz = xyz.astype("f4") - (xyz[ids].min(axis=0) + xyz[ids].max(axis=0)) / 2
    pts = xyz[keep]
    rgb = {key: np.rint(layer[keep]).clip(0, 255).astype("u1") for key, layer in values.items()}
    angles = zip(np.tile(yaw + np.arange(12) * 30, 2), np.repeat([25, 49] if scene in PART_ROOMS else [49, 69], 12))
    bases = []
    for angle, elev in np.deg2rad(list(angles)):
        right = (-np.sin(angle), np.cos(angle), 0)
        toward = (np.cos(angle) * np.cos(elev), np.sin(angle) * np.cos(elev), np.sin(elev))
        bases.append(np.column_stack((right, np.cross(toward, right), toward)).astype("f4"))
    extent = np.max([np.ptp(pts @ basis[:, :2], axis=0) for basis in bases], axis=0)
    scale = min((WIDTH - 38)/extent[0], (HEIGHT - 34)/extent[1])
    images = {key: Image.new("RGB", (WIDTH * COLS, HEIGHT * ROWS), "white") for key in rgb}
    radius = 4 if scene in PART_ROOMS else 3 if len(pts) < 65000 else 2
    window = np.arange(-radius, radius+1)
    footprint = window[:, None]**2 + window**2 <= radius**2
    for frame, basis in enumerate(bases):
        points = pts @ basis
        mid = (points[:, :2].min(0) + points[:, :2].max(0)) / 2
        pix = (points[:, :2] - mid) * [scale, -scale] + [WIDTH/2, HEIGHT/2]
        x, y = np.rint(pix).astype("i4").T
        order = np.argsort(points[:, 2], kind="stable")
        ranks = np.full((HEIGHT, WIDTH), -1, np.int32)
        np.maximum.at(ranks, (y[order], x[order]), np.arange(len(order), dtype=np.int32))
        ranks = maximum_filter(ranks, footprint=footprint)
        visible = ranks >= 0
        samples = order[ranks[visible]]
        for key, img in images.items():
            arr = np.full((HEIGHT, WIDTH, 3), 255, "u1")
            arr[visible] = rgb[key][samples]
            tile = Image.fromarray(arr)
            for vertex, polarity in markers.get(key, []):
                if not keep[vertex]:
                    continue
                j = np.searchsorted(ids, vertex)
                qx, qy = x[j], y[j]
                if ranks[qy, qx] < 0 or points[order[ranks[qy, qx]], 2] - points[j, 2] >= .05:
                    continue
                draw = ImageDraw.Draw(tile)
                fill = {"positive": "#22844b", "negative": "#b72d48"}.get(polarity, "#171717")
                draw.ellipse((qx-6,qy-6,qx+6,qy+6), fill=fill, outline="white", width=2)
            img.paste(tile, (frame % COLS * WIDTH, frame // COLS * HEIGHT))
    dest = output / scene
    dest.mkdir()
    for key, img in images.items():
        img.save(dest / (key + ".webp"), quality=80, method=4)
    thumb = images["rgb"].crop((0, 0, WIDTH, HEIGHT))
    thumb.thumbnail((210, 164))
    thumb.save(dest / "preview.webp", quality=82)
    print(f"{scene}: {', '.join(rgb)}", flush=True)
    layers = ["rgb", "parts"] if scene in PART_ROOMS else list(rgb)
    return dict(id=scene, name=name, dataset=dataset, layers=layers, **note)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--agile-dir", type=Path, help="Directory of saved, verified AGILE3D episodes")
    parser.add_argument("--scene", action="append", help="Limit rendering to a scene ID. Repeat as needed.")
    args = parser.parse_args()
    args.output.mkdir()
    candidates = [(dataset, scene, args.output, args.agile_dir) for dataset, scenes in SETS.items() for scene in scenes
                  if not args.scene or scene[0] in args.scene]
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        catalog = list(workers.map(render, candidates))
    (args.output / "catalog.json").write_text(json.dumps(
        dict(columns=COLS, rows=ROWS, width=WIDTH, height=HEIGHT, angles=FRAMES//2, scenes=catalog), indent=2) + "\n")


if __name__ == "__main__":
    main()
