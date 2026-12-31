"""Optional Table 13 image features from ScanNet .sens, SAM ViT-H and CLIP ViT-L/14@336px.

Projection uses OpenMask3D's registered-depth convention. The reader indexes
ScanNet v4 frame offsets so a long sequence need not fit in memory.
"""

from __future__ import annotations

import hashlib
import io
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from loc3d.runtime.records import file_sha256


class SensReader:
    """Index compressed frames without holding an entire recording in RAM."""

    def __init__(self, path):
        self.path = Path(path)
        self.frames = []
        with self.path.open("rb") as f:
            if self._unpack(f, "<I")[0] != 4:
                raise ValueError("Only ScanNet .sens version 4 is supported")
            length = self._unpack(f, "<Q")[0]
            self.sensor_name = self._read(f, length).decode("utf8")
            for name in ("intrinsic_color", "extrinsic_color", "intrinsic_depth", "extrinsic_depth"):
                setattr(self, name, np.frombuffer(self._read(f, 64), "<f4").reshape(4, 4).copy())
            (
                self.color_compression,
                self.depth_compression,
                self.color_width,
                self.color_height,
                self.depth_width,
                self.depth_height,
                self.depth_shift,
                self.num_frames,
            ) = self._unpack(f, "<iiIIIIfQ")
            if (self.color_compression, self.depth_compression) != (2, 1):
                raise ValueError("Expected JPEG color and zlib ushort depth")
            file_size = self.path.stat().st_size
            for i in range(self.num_frames):
                pose = np.frombuffer(self._read(f, 64), "<f4").reshape(4, 4).copy()
                tc, td, nc, nd = self._unpack(f, "<QQQQ")
                offset = f.tell()
                if offset + nc + nd > file_size:
                    raise EOFError(f"Truncated sensor frame {i}")
                self.frames.append(
                    {
                        "pose": pose,
                        "offset": offset,
                        "color_bytes": nc,
                        "depth_bytes": nd,
                        "timestamp_color": tc,
                        "timestamp_depth": td,
                    }
                )
                f.seek(nc + nd, 1)

    @staticmethod
    def _read(f, n):
        data = f.read(n)
        if len(data) != n:
            raise EOFError("Truncated .sens file")
        return data

    @classmethod
    def _unpack(cls, f, fmt):
        return struct.unpack(fmt, cls._read(f, struct.calcsize(fmt)))

    def depth(self, index):
        frame = self.frames[index]
        with self.path.open("rb") as f:
            f.seek(frame["offset"] + frame["color_bytes"])
            data = zlib.decompress(self._read(f, frame["depth_bytes"]))
        return (
            np.frombuffer(data, "<u2").reshape(self.depth_height, self.depth_width).astype(np.float32)
            / self.depth_shift
        )

    def color(self, index):
        frame = self.frames[index]
        with self.path.open("rb") as f:
            f.seek(frame["offset"])
            data = self._read(f, frame["color_bytes"])
        return Image.open(io.BytesIO(data)).convert("RGB")

    def depth_resolution_color_intrinsic(self):
        # Same adaptation as OpenMask3D/data/load.py, including principal points.
        k = self.intrinsic_color[:3, :3].astype(np.float64).copy()
        resized_width = int(np.floor(self.depth_width * self.color_height / self.color_width))
        k[0, 0] *= resized_width / self.color_height
        k[1, 1] *= self.depth_width / self.color_width
        k[0, 2] *= (self.depth_height - 1) / (self.color_height - 1)
        k[1, 2] *= (self.depth_width - 1) / (self.color_width - 1)
        return k


def visible_projection(points, pose_c2w, intrinsic, depth, tolerance=0.2):
    """Return original vertex IDs and depth-image pixels, rejecting occlusion."""
    if not np.isfinite(pose_c2w).all():
        return np.empty(0, np.int64), np.empty((0, 2), np.int32)
    world_to_camera = np.linalg.inv(pose_c2w)
    camera = points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    positive = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)
    ids = np.flatnonzero(positive)
    projected = camera[ids] @ intrinsic.T
    xy = projected[:, :2] / projected[:, 2, None]
    h, w = depth.shape
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    ids, xy = ids[inside], xy[inside].astype(np.int32)
    sensed = depth[xy[:, 1], xy[:, 0]]
    visible = np.isfinite(sensed) & (sensed > 0) & (np.abs(sensed - camera[ids, 2]) <= tolerance)
    return ids[visible], xy[visible]


def top_views(points, masks, reader, frequency=10, top_k=5, tolerance=0.2):
    """Rank frames by unique visible mask pixels; frame index breaks ties."""
    selected = [[] for _ in masks]
    intrinsic = reader.depth_resolution_color_intrinsic()
    usable = 0
    for frame_id in range(0, reader.num_frames, frequency):
        pose = reader.frames[frame_id]["pose"]
        if not np.isfinite(pose).all():
            continue
        ids, xy = visible_projection(points, pose, intrinsic, reader.depth(frame_id), tolerance)
        usable += 1
        if not len(ids):
            continue
        for i, mask in enumerate(masks):
            pixels = np.unique(xy[mask[ids]], axis=0)
            if not len(pixels):
                continue
            selected[i].append((len(pixels), frame_id, pixels))
            selected[i].sort(key=lambda x: (-x[0], x[1]))
            del selected[i][top_k:]
    return selected, usable


def expanded_boxes(mask, levels=3, ratio=0.1):
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return []
    x1, x2, y1, y2 = int(xx.min()), int(xx.max()) + 1, int(yy.min()), int(yy.max()) + 1
    h, w = mask.shape
    dx, dy = int((x2 - x1) * ratio), int((y2 - y1) * ratio)
    return [
        (max(0, x1 - dx * l), max(0, y1 - dy * l), min(w, x2 + dx * l), min(h, y2 + dy * l))
        for l in range(levels)
    ]


def load_models(clip_weights, sam_weights):
    import clip
    from segment_anything import SamPredictor, sam_model_registry

    if file_sha256(clip_weights) != "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02":
        raise ValueError("Expected OpenAI CLIP ViT-L/14@336px")
    if file_sha256(sam_weights) != "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e":
        raise ValueError("Expected SAM ViT-H sam_vit_h_4b8939.pth")
    torch.manual_seed(20261015)
    torch.backends.cudnn.allow_tf32 = True
    vision, preprocess = clip.load(str(clip_weights), "cuda", jit=False)
    sam = sam_model_registry["vit_h"](checkpoint=str(sam_weights)).cuda()
    return (
        vision.eval().requires_grad_(False),
        preprocess,
        SamPredictor(sam.eval().requires_grad_(False)),
    )


def prompts(name, key, frame, pixels):
    seed = int.from_bytes(hashlib.sha256(f"20261015:{name}:{key}:{frame}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    return np.stack(
        [pixels[rng.choice(len(pixels), min(5, len(pixels)), replace=False)] for _ in range(10)]
    )


@torch.inference_mode()
def encode(name, reader, xyz, masks, keys, vision, preprocess, predictor):
    sums = np.zeros((len(masks), 768), np.float64)
    counts = np.zeros(len(masks), np.int32)
    jobs = {}
    if len(masks):
        selected, _ = top_views(xyz.astype(np.float64), masks, reader)
        for i, views in enumerate(selected):
            for _, frame, pixels in views:
                jobs.setdefault(frame, []).append((i, pixels))
    size = (reader.depth_width, reader.depth_height)
    for frame, tasks in sorted(jobs.items()):
        image = reader.color(frame).resize(size, Image.Resampling.BILINEAR)
        predictor.set_image(np.asarray(image))
        tensors, owners = [], []
        for i, pixels in tasks:
            coords = torch.as_tensor(
                prompts(name, keys[i], frame, pixels), dtype=torch.float32, device="cuda"
            )
            coords = predictor.transform.apply_coords_torch(coords, size[::-1])
            labels = torch.ones(coords.shape[:2], dtype=torch.int64, device="cuda")
            candidates, scores, _ = predictor.predict_torch(coords, labels, multimask_output=False)
            mask = candidates[int(scores[:, 0].argmax()), 0].cpu().numpy()
            if not mask.any():
                mask[pixels[:, 1], pixels[:, 0]] = True
            for box in expanded_boxes(mask):
                tensors.append(preprocess(image.crop(box)))
                owners.append(i)
        for j in range(0, len(tensors), 32):
            features = vision.encode_image(torch.stack(tensors[j : j + 32]).cuda()).float()
            features /= features.norm(dim=-1, keepdim=True)
            np.add.at(sums, owners[j : j + 32], features.cpu().numpy())
            np.add.at(counts, owners[j : j + 32], 1)
    values = sums / np.maximum(counts[:, None], 1)
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    return values.astype(np.float32), counts
