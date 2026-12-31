"""Optional sparse encoders for the matched frozen-feature and task comparisons."""

from __future__ import annotations

import importlib
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch
from torch import nn

from loc3d.models.litept_wrapper import LitePTBackbone, LitePTFeaturePyramid, LitePTPyramidLevel
from loc3d.runtime.records import file_sha256

CHECKPOINTS = {
    "segment3d": "2affe626b3b3fa16e11f63875cffc635eb1ffb64b16c216ce2bffd6851416f64",
    "unscene3d": "8e6faf24a67804e32270dda547a6adc249ca1b1d927446e530367a113bd56e3a",
    "mosaic3d": "f8eb37f266f66adb02821eed2b3e2001cbc4483abb24cd2d9e3d425f57a81cc4",
}


@contextmanager
def source_package(root, *packages):
    """Import only the upstream backbone, restoring any same-named task packages."""
    prefix = packages[0]

    def members():
        return [k for k in sys.modules if k == prefix or k.startswith(prefix + ".")]

    paths = [Path(root).resolve().joinpath(*name.split(".")) for name in packages]
    if not all(path.is_dir() for path in paths):
        raise FileNotFoundError(f"Missing encoder package under {root}")
    saved = {k: sys.modules.pop(k) for k in members()}
    try:
        for name, path in zip(packages, paths, strict=True):
            module = ModuleType(name)
            module.__path__ = [str(path)]
            module.__package__ = name
            sys.modules[name] = module
            if "." in name:
                parent, child = name.rsplit(".", 1)
                setattr(sys.modules[parent], child, module)
        yield
    finally:
        for key in members():
            del sys.modules[key]
        sys.modules.update(saved)


def load_sparse(name, root, checkpoint):
    # The two Lightning releases contain OmegaConf and optimizer objects.
    # Enforce the published file digest before deserializing either one.
    if file_sha256(checkpoint) != CHECKPOINTS[name]:
        raise ValueError(f"{name} checkpoint SHA-256 mismatch")
    if name == "mosaic3d":
        with source_package(root, "src"):
            from src.models.networks.ppt.model import PPT
            from src.models.networks.spunet.spconv_unet_v1m3_pdnorm import SpUNetBase
        backbone = partial(
            SpUNetBase,
            in_channels=3,
            out_channels=768,
            base_channels=32,
            channels=(32, 64, 128, 256, 256, 128, 96, 96),
            layers=(2, 3, 4, 6, 2, 2, 2, 2),
            norm_decouple=True,
            norm_adaptive=True,
            norm_affine=True,
            conditions=("ScanNet",),
            zero_init=True,
        )
        model = PPT(backbone, conditions=["ScanNet"], context_channels=256)
        prefix = "net."
    else:
        with source_package(root, "models"):
            cls = importlib.import_module("models.res16unet").Res16UNet34C
        model = cls(3, 20, SimpleNamespace(bn_momentum=0.02, conv1_kernel_size=5), D=3, out_fpn=False)
        prefix = "model.backbone."
    state = torch.load(checkpoint, map_location="cpu", weights_only=name == "mosaic3d")["state_dict"]
    model.load_state_dict(
        {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}, strict=True
    )
    return model


def reorder(grid, output_grid, features):
    """Prove that the sparse backend returned one descriptor per input coordinate."""
    n = len(grid)
    union, ids = torch.unique(torch.cat((grid, output_grid)), dim=0, sorted=True, return_inverse=True)
    if (
        len(union) != n
        or len(output_grid) != n
        or ids[:n].unique().numel() != n
        or ids[n:].unique().numel() != n
    ):
        raise ValueError("Sparse output must be a permutation of the input grid")
    index = torch.empty(n, device=grid.device, dtype=torch.long)
    index[ids[n:]] = torch.arange(n, device=grid.device)
    if features.shape != (n, 96) or not torch.isfinite(features).all():
        raise ValueError("Invalid sparse voxel features")
    return features[index[ids[:n]]]


def mean_pool(features, inverse, count):
    sums = features.new_zeros(count, features.shape[1])
    sums.index_add_(0, inverse, features)
    counts = torch.bincount(inverse, minlength=count)
    if (counts == 0).any():
        raise ValueError("Empty parent voxel")
    return sums / counts[:, None].to(features.dtype)


def pool_level(level):
    """Pool within each scene and return the global child-to-parent indices."""
    grids, coords, tokens, maps, offsets = [], [], [], [], []
    start = base = 0
    for end in level.offsets.tolist():
        grid, inverse = torch.unique(level.grid[start:end] // 2, dim=0, sorted=True, return_inverse=True)
        grids.append(grid.int())
        coords.append(mean_pool(level.xyz[start:end], inverse, len(grid)))
        tokens.append(mean_pool(level.features[start:end], inverse, len(grid)))
        maps.append(inverse + base)
        base += len(grid)
        offsets.append(base)
        start = end
    stride = level.stride * 2
    return LitePTPyramidLevel(
        f"pool_{stride}",
        stride,
        level.channels,
        torch.cat(tokens),
        torch.cat(grids),
        torch.cat(coords),
        level.offsets.new_tensor(offsets),
    ), torch.cat(maps)


class SparseEncoder(nn.Module):
    _normalize_inputs = LitePTBackbone._normalize_inputs
    _normalize_offsets = LitePTBackbone._normalize_offsets
    _voxelize_single = LitePTBackbone._voxelize_single
    _voxelize_batched = LitePTBackbone._voxelize_batched

    def __init__(self, name, settings, *, frozen, grid_size):
        super().__init__()
        if grid_size not in (0.02, 0.05) or not frozen and name != "segment3d":
            raise ValueError("Only Segment3D uses joint training. Expected 2 cm or 5 cm voxels.")
        self.name = name
        self.grid_size = grid_size
        self.in_channels = 6
        self.voxel_reduce = "representative"
        self.representative_sampling = "first"
        self.feature_channels = (768 if name == "mosaic3d" else 96,) * 5
        self.model = load_sparse(name, settings["source_root"], settings["checkpoint"])
        self.load_report = dict(
            encoder=name, checkpoint_sha256=CHECKPOINTS[name], strict=True, encoder_grid_m=grid_size
        )
        if name == "unscene3d":
            mean = [0.47796198045312716, 0.43036050212426025, 0.3750000068819382]
            std = [0.2834294924971786, 0.2756626872780937, 0.2702065713781958]
        else:
            mean = [0.47793125906962, 0.4303257521323044, 0.3749598901421883]
            std = [0.2834475483823543, 0.27566157565723015, 0.27018971370874995]
        self.register_buffer("rgb_mean", torch.tensor(mean), persistent=False)
        self.register_buffer("rgb_std", torch.tensor(std), persistent=False)
        self.set_frozen(frozen)

    def train(self, mode=True):
        return super().train(mode and not self.frozen)

    def set_frozen(self, frozen):
        if not frozen and self.name != "segment3d":
            raise ValueError("Only Segment3D uses joint training")
        self.frozen = bool(frozen)
        self.requires_grad_(not frozen)
        self.train(not frozen)

    def encode_grid(self, grid, rgb):
        import MinkowskiEngine as ME

        coords = torch.cat((grid.new_zeros((len(grid), 1)), grid.int()), 1).int()
        sparse = ME.SparseTensor(
            features=((rgb - self.rgb_mean) / self.rgb_std).float(),
            coordinates=coords,
            device=rgb.device,
        )
        result = self.model(sparse)
        return reorder(grid.int(), result.C[:, 1:].to(device=rgb.device, dtype=torch.int32), result.F)

    def native(self, xyz, rgb):
        """Return descriptors and the original-point inverse map for a single scene."""
        if self.name == "mosaic3d":
            low, high = xyz.amin(0), xyz.amax(0)
            shift = (low + high) / 2
            shift[2] = low[2]
            point = self.model(
                dict(
                    coord=xyz - shift,
                    feat=rgb * 2 - 1,
                    offset=torch.tensor([len(xyz)], device=xyz.device),
                    grid_size=self.grid_size,
                    condition=["ScanNet"],
                )
            )
            values, inverse = point.sparse_conv_feat.features, point.v2p_map.long()
            if (
                values.shape[1] != 768
                or inverse.shape != (len(xyz),)
                or inverse.min() < 0
                or inverse.max() >= len(values)
                or not torch.isfinite(values).all()
            ):
                raise ValueError("Invalid Mosaic3D feature map")
            return values.float(), inverse

        # CPU float32 division matches the upstream preprocessing on voxel boundaries.
        raw = np.floor(xyz.detach().cpu().numpy() / self.grid_size).astype(np.int32)
        if self.name == "unscene3d":
            import MinkowskiEngine as ME

            grid = torch.from_numpy(raw).contiguous()
            _, first, inverse = ME.utils.sparse_quantize(
                coordinates=grid.float(), return_index=True, return_inverse=True
            )
            if not torch.equal(grid[first][inverse], grid):
                raise ValueError("UnScene3D voxelization changed input coordinates")
            unique = grid[first].to(xyz.device)
            inverse = inverse.to(device=xyz.device, dtype=torch.long)
        else:
            grid = torch.from_numpy(raw).to(xyz.device)
            unique, inverse = torch.unique(grid, dim=0, sorted=True, return_inverse=True)
            first = torch.full((len(unique),), len(grid), device=xyz.device, dtype=torch.long)
            first.scatter_reduce_(0, inverse, torch.arange(len(grid), device=xyz.device), reduce="amin")
        return self.encode_grid(unique, rgb[first]), inverse

    def forward(self, coord, feat, *, point_offsets=None, grid_coord=None):
        coord, feat = self._normalize_inputs(coord, feat)
        offsets = self._normalize_offsets(point_offsets, num_points=len(coord), device=coord.device)
        if (
            not torch.isfinite(coord).all()
            or not torch.isfinite(feat).all()
            or feat[:, :3].min() < -0.01
            or feat[:, :3].max() > 1.01
        ):
            raise ValueError("Expected finite XYZ and RGB in [0,1]")
        with torch.no_grad() if self.frozen else nullcontext():
            start = 0
            tokens = []
            for end in offsets.tolist():
                rgb = feat[start:end, :3]
                if grid_coord is not None:
                    # AGILE3D has already selected one token per voxel.
                    tokens.append(self.encode_grid(grid_coord[start:end], rgb))
                else:
                    values, inverse = self.native(coord[start:end], rgb)
                    tokens.append(values[inverse])
                start = end
            if grid_coord is not None:
                return SimpleNamespace(
                    finest_features=torch.cat(tokens), finest_xyz=coord, finest_offsets=offsets
                )
            data, inverse, _, _, first = self._voxelize_batched(coord, feat, offsets)
            finest = mean_pool(torch.cat(tokens), inverse, len(data["coord"]))
            level = LitePTPyramidLevel(
                "final", 1, finest.shape[1], finest, data["grid_coord"], data["coord"], data["offset"]
            )
            levels, maps = [], []
            for _ in range(4):
                level, mapping = pool_level(level)
                levels.append(level)
                maps.append(mapping)
            return LitePTFeaturePyramid(
                finest,
                data["grid_coord"],
                data["coord"],
                data["offset"],
                tuple(reversed(levels)),
                coord,
                offsets,
                inverse,
                first,
                tuple(maps),
            )
