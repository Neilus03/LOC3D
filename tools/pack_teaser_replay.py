#!/usr/bin/env python3
"""Map the archived armchair click predictions to the teaser's display vertices."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pack(site, archive, renders, geometry):
    native = site / "static/native"
    folder = native / "scene0616_00"
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    metadata_path = archive / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    require(metadata["scene"] == manifest["scan"], "Archive scan does not match the teaser")

    vertices_meta = manifest["files"]["vertices"]
    vertices_data = (folder / vertices_meta["file"]).read_bytes()
    require(sha256(vertices_data) == vertices_meta["sha256"], "Teaser vertex index checksum mismatch")
    vertices = np.frombuffer(vertices_data, "<u4")
    require(len(vertices) == manifest["points"], "Unexpected teaser vertex count")
    with np.load(geometry) as scan:
        xyz = np.ascontiguousarray(scan["xyz"], "<f4")
    require(sha256(xyz.tobytes()) == manifest["geometry"]["source_xyz_sha256"], "Teaser vertex order mismatch")

    predictions_path = archive / "predictions.npz"
    predictions_hash = sha256(predictions_path.read_bytes())
    maps_path = Path(metadata["point_maps_file"])
    maps_hash = sha256(maps_path.read_bytes())
    geometry_hash = sha256(geometry.read_bytes())
    require(maps_hash == metadata["point_maps_sha256"], "Replay point map checksum mismatch")
    receipt = json.loads((renders / "result_01.json").read_text())
    require(receipt["prediction_sha256"] == predictions_hash and receipt["point_map_sha256"] == maps_hash
            and receipt["scene_sha256"] == geometry_hash, "Archived render points to a different prediction bundle")
    require(not receipt["prediction_clipped_to_ground_truth"], "Prediction was clipped to ground truth")
    context_view = json.loads((renders / "result_07_context.json").read_text())
    require(context_view["prediction_sha256"] == predictions_hash and context_view["scene_sha256"] == geometry_hash,
            "Archived camera points to a different scan or prediction bundle")

    with np.load(maps_path) as maps:
        inverse, reps, token_xyz = maps["inverse"], maps["representatives"], maps["scene_xyz"]
    require(len(inverse) == len(xyz), "Point map has a different vertex count")
    require(np.array_equal(inverse[reps], np.arange(len(reps))), "Invalid token representatives")
    translation = xyz[reps] - token_xyz
    require(np.allclose(translation, translation[0], atol=1e-6, rtol=0), "Point map representatives differ from the scan")
    require(np.abs(xyz - xyz[reps][inverse]).max() <= metadata["voxel_size_m"] + 1e-6, "Point map does not follow the scan vertex order")

    display_index = {int(vertex): i for i, vertex in enumerate(vertices)}
    bits = np.zeros(len(vertices), "u1")
    steps = []
    with np.load(predictions_path) as predictions:
        for i, state in enumerate(metadata["states"][:5]):
            count = i + 1
            pred = predictions[state["key"]]
            require(pred.shape == (len(reps),) and np.isin(pred, [0, 1]).all()
                    and int(pred.sum()) == state["foreground_tokens"], "Unexpected binary prediction")
            require(state["n_clicks"] == count and len(state["clicks"]) == count, "Incomplete click sequence")
            clicks = []
            for click in state["clicks"]:
                token = click["token"]
                require(np.allclose(token_xyz[token], click["xyz"], atol=1e-6, rtol=0), "Recorded click position mismatch")
                require(click["sign"] in {"positive", "negative"}, "Unknown click polarity")
                clicks.append([display_index[int(reps[token])], click["sign"]])
            bits |= pred[inverse[vertices]] << i
            steps.append(dict(label="1 click" if count == 1 else f"{count} clicks", clicks=clicks))

    require(len(steps) == 5, "Expected five recorded masks")
    target = xyz[vertices[bits != 0]]
    require(len(target) > 0, "Empty recorded masks")
    mask = bits.tobytes()
    manifest["agile3d"] = dict(
        label="Armchair to seat", object_id=metadata["chair_instance"], steps=steps,
        focus=[target.min(0).tolist(), target.max(0).tolist()],
        crop=context_view["crop_bounds_xyz_m"],
        camera=dict(yaw=context_view["camera"]["azimuth_degrees"], elevation=context_view["camera"]["elevation_degrees"]),
        model="Frozen LOC3D with a trained AGILE3D decoder",
        checkpoint_sha256=metadata["checkpoint_sha256"],
        simulator="archived armchair-to-seat prompt sequence",
        replay="each step overlays the saved full-scene prediction",
        vertex_order_verified=True,
        source=dict(predictions_sha256=predictions_hash, point_map_sha256=maps_hash,
                    metadata_sha256=sha256(metadata_path.read_bytes())),
        file=dict(file="agile3d.u8", sha256=sha256(mask), bytes=len(mask)),
    )
    catalog_path = native / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    entry = next(entry for entry in catalog["scans"] if entry["scan"] == manifest["scan"])
    entry["layers"] = sorted(set(entry["layers"]) | {"agile3d"})

    (folder / "agile3d.u8").write_bytes(mask)
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n")
    catalog_path.write_text(json.dumps(catalog, indent=1) + "\n")
    print(f"Packed five recorded click states on {manifest['scan']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Folder containing predictions.npz and metadata.json")
    parser.add_argument("renders", type=Path, help="Folder containing the archived render and context receipts")
    parser.add_argument("geometry", type=Path, help="Original teaser scene.npz")
    parser.add_argument("--site", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    pack(args.site, args.archive, args.renders, args.geometry)
