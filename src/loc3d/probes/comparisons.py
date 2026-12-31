"""Full-scene readouts for the external encoders in Tables 1, 10 and 11."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from loc3d.models.concerto_wrapper import CHECKPOINT_SHA256
from loc3d.models.sparse_comparison import CHECKPOINTS as SPARSE
from loc3d.models.sparse_comparison import SparseEncoder, source_package
from loc3d.models.utonia_wrapper import UTONIA_CHECKPOINT_SHA256
from loc3d.retrieval.data import split
from loc3d.retrieval.encoder import scene_inputs
from loc3d.runtime.records import file_sha256
from loc3d.training.sonata_contract import SONATA_CHECKPOINT_SHA256

POINTINS_PLUGIN = "b57960d35f29dd95ce13fc384163786234eca5a61b44cc8e209c83907ec67ee0"
POINTINS_SEED = 20261110
POINTINS_CHANNELS = (48, 96, 192, 384, 512)
DIGESTS = dict(
    SPARSE,
    sonata=SONATA_CHECKPOINT_SHA256,
    concerto=CHECKPOINT_SHA256,
    utonia=UTONIA_CHECKPOINT_SHA256,
    pointins="4a06783c7d9baf5961cfd7b7bc4f35c00c9746f5b6616285b372fa3d68472d7c",
)


def assets(name):
    prefix = "LOC3D_" + name.upper()
    root, checkpoint = (Path(os.environ[prefix + key]) for key in ("_ROOT", "_CHECKPOINT"))
    digest = file_sha256(checkpoint)
    if digest != DIGESTS[name]:
        raise ValueError(f"{name} checkpoint SHA-256 mismatch")
    return dict(source_root=root, checkpoint=checkpoint), digest


def pointins(root, path):
    """The student network uses the PointINS plugin in a pinned Pointcept checkout."""
    plugin = Path(os.environ["LOC3D_POINTINS_PLUGIN"])
    if file_sha256(plugin) != POINTINS_PLUGIN:
        raise ValueError("Expected the PointINS point_transformer_v3m1_base.py plugin")
    with source_package(
        root,
        "pointcept",
        "pointcept.models",
        "pointcept.utils",
        "pointcept.engines",
        "pointcept.engines.hooks",
        "pointcept.models.point_prompt_training",
    ):
        from pointcept.engines.hooks.default import HookBase

        sys.modules["pointcept.engines.hooks"].HookBase = HookBase
        from pointcept.models.point_prompt_training.prompt_driven_normalization import PDNorm

        sys.modules["pointcept.models.point_prompt_training"].PDNorm = PDNorm
        spec = importlib.util.spec_from_file_location("pointcept.models.pointins", plugin)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        model = module.PointTransformerV3(
            in_channels=9,
            order=("z", "z-trans", "hilbert", "hilbert-trans"),
            stride=(2, 2, 2, 2),
            enc_depths=(3, 3, 3, 12, 3),
            enc_channels=POINTINS_CHANNELS,
            enc_num_head=(3, 6, 12, 24, 32),
            enc_patch_size=(1024,) * 5,
            mlp_ratio=4,
            qkv_bias=True,
            qk_scale=None,
            attn_drop=0.0,
            proj_drop=0.0,
            drop_path=0.0,
            pre_norm=True,
            shuffle_orders=False,
            enable_rpe=False,
            enable_flash=True,
            upcast_attention=False,
            upcast_softmax=False,
            cls_mode=True,
            pdnorm_bn=False,
            pdnorm_ln=False,
            pdnorm_decouple=True,
            pdnorm_adaptive=False,
            pdnorm_affine=True,
            pdnorm_conditions=("ScanNet", "S3DIS", "Structured3D"),
            freeze_encoder=True,
            norm_type="layernorm",
        )
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    prefix = "student.backbone."
    model.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}, strict=True
    )
    return model


def load(name, settings, device, *, grid_size=0.02):
    root, path = settings["source_root"], settings["checkpoint"]
    transform = None
    if name in SPARSE:
        model = SparseEncoder(name, settings, grid_size=grid_size, frozen=True)
    elif name == "pointins":
        model = pointins(root, path)
    else:
        # The released task wrappers intentionally disable pooling order shuffling for
        # frozen heads. Here we keep the checkpoint's native config and scene seed.
        with source_package(root, name):
            module = importlib.import_module(name + ".model")
            tf = importlib.import_module(name + ".transform")
            payload = torch.load(path, map_location="cpu", weights_only=True)
            model = module.PointTransformerV3(**payload["config"])
            model.load_state_dict(payload["state_dict"], strict=True)
            transform = tf.Compose(
                [
                    dict(type="CenterShift", apply_z=True),
                    dict(
                        type="GridSample",
                        grid_size=grid_size,
                        hash_type="fnv",
                        mode="train",
                        return_grid_coord=True,
                        return_inverse=True,
                    ),
                    dict(type="NormalizeColor"),
                    dict(type="ToTensor"),
                    dict(
                        type="Collect",
                        keys=("coord", "grid_coord", "color", "inverse", "original_index"),
                        feat_keys=("coord", "color", "normal"),
                    ),
                ]
            )
    return model.requires_grad_(False).eval().to(device), transform


def multiscale(point, channels):
    """Lift parent descriptors through each exact pooling map, finest features first."""
    values = point.feat
    widths = [values.shape[1]]
    while "pooling_parent" in point:
        index = point.pooling_inverse.long()
        point = point.pooling_parent
        if index.shape != (len(point.feat),) or index.min() < 0 or index.max() >= len(values):
            raise ValueError("Invalid native PTv3 inverse map")
        widths.append(point.feat.shape[1])
        values = torch.cat((point.feat, values[index]), dim=1)
    if tuple(reversed(widths)) != channels:
        raise ValueError("Unexpected PTv3 hierarchy")
    return point, values


def pointins_inputs(centered, features, device):
    raw = np.floor(centered / 0.02).astype(np.int64)
    grid, first, inverse = np.unique(raw, axis=0, return_index=True, return_inverse=True)
    grid = (grid - grid.min(axis=0)).astype(np.int32)
    native = centered[first].copy()
    native[:, :2] -= (native[:, :2].min(axis=0) + native[:, :2].max(axis=0)) / 2
    values = np.column_stack((native, features[first, :3] * 2 - 1, features[first, 3:]))
    return dict(
        coord=torch.as_tensor(native, device=device),
        grid_coord=torch.as_tensor(grid, device=device),
        feat=torch.as_tensor(values, device=device),
        offset=torch.tensor([len(grid)], device=device),
    ), inverse


def pointins_retrieval(settings, device, dataset):
    """Table 1. PointINS shuffles four serialization orders in each pooling layer."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(POINTINS_SEED)
        model, _ = load("pointins", settings, device)
        initial = torch.get_rng_state()
    orders = {}
    if dataset == "scannet":
        # The first scene was evaluated separately and reused. Each subsequent scene
        # advanced the CPU stream with a 2 cm pass and a 5 cm clustering pass.
        generator = torch.Generator().set_state(initial)
        for i, scene in enumerate(split(dataset)):
            orders[scene] = dict(seed=POINTINS_SEED, cpu_state=generator.get_state())
            if i:
                for _ in range(2 * (len(POINTINS_CHANNELS) - 1)):
                    torch.randperm(4, generator=generator)
    else:
        for scene in split(dataset):
            key = f"pointins-cross-v1|{dataset}|{scene}|0.02"
            seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % (2**32)
            orders[scene] = dict(seed=seed)
    return model, orders


@contextmanager
def seeded(scene, device, *, seed=None, cpu_state=None):
    if seed is None:
        seed = int.from_bytes(
            hashlib.sha256(("feature-segmentation-input:" + scene).encode()).digest()[:4], "big"
        )
    py, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            random.seed(seed)
            np.random.seed(seed)
            if cpu_state is None:
                torch.default_generator.manual_seed(seed)
            else:
                torch.set_rng_state(cpu_state)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


@torch.inference_mode()
def extract(name, model, transform, xyz, colors, normals, scene, normalize_normals, *, rng=None):
    centered, rgbn = scene_inputs(xyz, colors, normals, normalize_normals=normalize_normals)
    device = next(model.parameters()).device
    with seeded(scene, device, **(rng or {})):
        if name in SPARSE:
            rgb = rgbn[:, :3]
            if name == "unscene3d":
                rgb = (255 * rgb).astype(np.uint8).astype(np.float32) / 255
            values, index = model.native(
                torch.as_tensor(xyz, dtype=torch.float32, device=device),
                torch.as_tensor(rgb, device=device),
            )
            inverse = index.cpu().numpy()
        elif name == "pointins":
            data, inverse = pointins_inputs(centered, rgbn, device)
            point, values = multiscale(model(data), POINTINS_CHANNELS)
            if not torch.equal(point.grid_coord, data["grid_coord"]) or not torch.equal(
                point.coord, data["coord"]
            ):
                raise ValueError("PointINS changed the finest voxel order")
        else:
            data = transform(
                dict(
                    coord=np.array(xyz, dtype=np.float32),
                    color=rgbn[:, :3] * 255,
                    normal=rgbn[:, 3:].copy(),
                    original_index=np.arange(len(xyz)),
                    index_valid_keys=["coord", "color", "normal", "original_index"],
                )
            )
            data = {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}
            channels = (36, 72, 144, 288, 432) if name == "utonia" else (32, 64, 128, 256, 512)
            point, values = multiscale(model(data), channels)
            inverse = point.inverse.long().cpu().numpy()
            if not np.array_equal(
                inverse[point.original_index.long().cpu().numpy()], np.arange(len(values))
            ):
                raise ValueError("PTv3 point-to-voxel mapping changed")
    if (
        inverse.shape != (len(xyz),)
        or inverse.min() < 0
        or inverse.max() >= len(values)
        or not torch.stack([torch.isfinite(block).all() for block in values.split(8192)]).all()
    ):
        raise ValueError("Invalid comparison descriptors or point-to-voxel mapping")
    return values.float().cpu().numpy(), inverse.astype(np.int64, copy=False)
