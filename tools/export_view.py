"""Export a fixed camera from the paper's gallery as a queryable feature image.

The public bundle contains image-space lookups and reduced descriptors for the
visible cells. Camera parameters, world coordinates and scan IDs per pixel stay
on the cluster. This is a qualitative display, separate from the retrieval probes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

GALLERY = Path("/cluster/work/igp_psr/nedela/loc3d_100_scene_gallery_20261118_v1")
DIMS = 24


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Hash mismatch for {path}")
    return path


def visible_vertices(xyz, cam):
    """Use the gallery's orthographic projection, clipping, splats and z order."""
    mask = xyz[:, 2] <= cam["display_clip"]["z_max_m"]
    if cam["display_clip"]["xyz_crop"] or cam["supersampling"] != 1:
        raise ValueError("This export supports the gallery's unclipped XY, 1× camera")
    if hashlib.sha256(mask.tobytes()).hexdigest() != cam["original_point_mask_sha256"]:
        raise ValueError("Original point order or clipping differs from the gallery")
    ids = np.flatnonzero(mask)
    q = (xyz[ids].astype(float) - np.array(cam["center_xyz"])) @ np.array(cam["basis_right_up_towards_camera"])
    lo, hi = np.array(cam["projection_bounds_xy"])
    w, h = cam["image_size"]
    mid = (lo + hi) / 2
    scale = min((w - 60) / (hi[0] - lo[0]), (h - 60) / (hi[1] - lo[1]))
    order = np.argsort(q[:, 2], kind="stable")
    px = np.rint((q[order, 0] - mid[0]) * scale + w / 2).astype(np.int32)
    py = np.rint(h / 2 - (q[order, 1] - mid[1]) * scale).astype(np.int32)
    z = np.full(w * h, -1, np.int32)
    ranks = np.arange(len(ids), dtype=np.int32)
    radius = cam["point_radius_pixels"]
    offsets = range(-int(np.ceil(radius)), int(np.ceil(radius)) + 1)
    for dy in offsets:
        for dx in offsets:
            if dx*dx + dy*dy <= radius*radius:
                x, y = px + dx, py + dy
                keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                np.maximum.at(z, y[keep] * w + x[keep], ranks[keep])
    occupied = z >= 0
    z[occupied] = ids[order[z[occupied]]]
    return z.reshape(h, w)


def build(source, dest):
    receipt = json.loads((source / "COMPLETE.json").read_text())
    render = json.loads((source / "foreground/render_provenance.json").read_text())
    model = receipt["models"]["loc3d"]
    if render["status"] != "COMPLETE" or receipt["status"] != "COMPLETE" or model["state_before"] != model["state_after"]:
        raise ValueError("Incomplete or changed frozen encoder")
    with np.load(checked(source / "geometry.npz", receipt["geometry_sha256"])) as geom:
        visible = visible_vertices(geom["xyz"], render["camera"])
        has_point = visible >= 0
        vertices = visible[has_point]
        cells = np.full(visible.shape, -1, np.int32)
        cells[has_point] = geom["point_to_cell"][vertices]
        source_rgb = np.rint(np.clip(geom["rgb255"][vertices], 0, 255)).astype(np.uint8)
    paper_rgb = Image.open(source / "foreground/rgb.png").convert("RGB")
    if not np.array_equal(np.asarray(paper_rgb)[has_point], source_rgb):
        raise ValueError("Reprojection differs from the source RGB rendering")
    paper_pca = Image.open(checked(source / "foreground/loc3d_pca.png", render["assets"]["loc3d_pca.png"]))
    yy, xx = np.nonzero(has_point)
    h, w = has_point.shape
    crop = (max(0, xx.min()-12), max(0, yy.min()-12), min(w, xx.max()+13), min(h, yy.max()+13))
    x0, y0, x1, y1 = crop
    cells = cells[y0:y1, x0:x1]
    occupied = cells >= 0
    # Assign public indices in screen order. Original cell indices stay local.
    _, first = np.unique(cells[occupied], return_index=True)
    visible_cells = cells[occupied][np.sort(first)]
    features = np.load(checked(source / "loc3d_features.npy", model["feature_sha256"]), mmap_mode="r")
    if not np.isfinite(features).all() or features.shape != tuple(model["feature_shape"]):
        raise ValueError("Unexpected native feature matrix")
    lookup = np.zeros(len(features), dtype=np.int32)
    lookup[visible_cells] = np.arange(1, len(visible_cells)+1)
    indices = np.zeros(cells.shape, dtype=np.int32)
    indices[occupied] = lookup[cells[occupied]]
    # Fit PCA to the full scene at the native 5 cm feature support.
    feat = np.asarray(features, dtype=np.float64)
    feat -= feat.mean(axis=0)
    eig, basis = np.linalg.eigh(feat.T @ feat)
    basis = basis[:, -DIMS:][:, ::-1]
    for col in basis.T:
        if col[np.argmax(np.abs(col))] < 0:
            col *= -1
    reduced = (feat[visible_cells] @ basis).astype("<f2")
    query = render["query"]
    ys, xs = np.where(cells == query["native_token"])
    px, py = query["projected_xy"]
    i = np.argmin((xs + x0-px)**2 + (ys + y0-py)**2)
    public_map = np.stack((indices & 255, (indices >> 8) & 255, indices >> 16), axis=-1).astype("uint8")
    paper_rgb.crop(crop).save(dest / "rgb.webp", quality=93)
    paper_pca.crop(crop).save(dest / "pca.webp", quality=93)
    Image.fromarray(public_map).save(dest / "pick.png", optimize=True)
    reduced.tofile(dest / "visible.f16")
    manifest = dict(scene=receipt["scene"], dataset=receipt["dataset"], grid_m=receipt["grid_m"],
                    width=int(x1-x0), height=int(y1-y0), dimensions=DIMS, visible_cells=len(visible_cells),
                    query_pixel=[int(xs[i]), int(ys[i])], rgb="rgb.webp", pca="pca.webp",
                    pick="pick.png", features="visible.f16",
                    pca_explained_variance_ratio=(eig[::-1][:DIMS] / eig.sum()).tolist(),
                    checkpoint_sha256=model["checkpoint_sha256"], native_features_sha256=model["feature_sha256"],
                    native_layer="finest decoder stage (72 dimensions)", rgb_projection_verified=True)
    (dest / "view.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=["s3dis", "scannetpp"])
    ap.add_argument("scene")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        ap.error("Choose a new output directory")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        dest = Path(tmp) / "view"
        dest.mkdir()
        build(GALLERY / args.dataset / args.scene, dest)
        dest.rename(args.output)
