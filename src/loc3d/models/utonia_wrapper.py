"""Strict released Utonia Small and exact native pooling maps.

Only the downstream voxelization and feature-pyramid data types are shared with
Concerto. Utonia supplies its own GridPooling, RoPE, LayerNorm and BF16 attention.
Downstream metric XYZ/RGBN6 and scene offsets are retained, with no scale search,
extra centering, or second grid sample. The released mask token is retained and
strictly loaded; no pretraining heads or other state entries are discarded.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch
from torch import nn

from loc3d.models.concerto_wrapper import (
    ConcertoBackbone,
    aggregate_encoder_features,
    file_sha256,
    tensor_hash,
)
from loc3d.training.concerto_contract import NATIVE_STAGE_RECIPE

UTONIA_SOURCE_COMMIT = "de1f9deef4ee65e508d74347f8d0eb848d878abb"
UTONIA_MODEL_SHA256 = "fa7fcc9d1e57ce7657f3942d4e06484d040b0c86b0b71cabe9d4be516244e9ad"
UTONIA_CHECKPOINT_REVISION = "9457f025e36c7001ee962a542f0d27a5b600e1e7"
UTONIA_CHECKPOINT_SHA256 = "3d7afb731771556ebdf20abd1b6a1f022d9b9f105db8446f5eff02037f7fceb9"
UTONIA_ENCODER_CHANNELS = (36, 72, 144, 288, 432)
UTONIA_ENCODER_DEPTHS = (2, 2, 2, 6, 2)
UTONIA_ENCODER_PARAMETERS = 37_248_516
UTONIA_STATE_ENTRIES = 287
FEATURE_CHANNELS = {NATIVE_STAGE_RECIPE: (972, 72, 144, 288, 432)}


def validate_checkpoint_config(config):
    expected = {
        "in_channels": 9,
        "enc_mode": True,
        "traceable": True,
        "enc_channels": UTONIA_ENCODER_CHANNELS,
        "enc_depths": UTONIA_ENCODER_DEPTHS,
        "enc_num_head": (2, 4, 8, 16, 24),
        "stride": (2, 2, 2, 2),
        "enc_patch_size": (1024,) * 5,
        "rope_base": 10,
        "mask_token": True,
        "enable_flash": True,
        "enable_rpe": False,
    }
    for key, wanted in expected.items():
        actual = config.get(key)
        if isinstance(wanted, tuple) and isinstance(actual, (tuple, list)):
            actual = tuple(actual)
        if actual != wanted:
            raise ValueError(f"Released Utonia Small configuration changed: {key}")


def utonia_feature_channels(recipe):
    if recipe not in FEATURE_CHANNELS:
        raise ValueError(
            "Utonia downstream transfers require native memory and all-five finest features"
        )
    return FEATURE_CHANNELS[recipe]


class UtoniaBackbone(ConcertoBackbone):
    def __init__(
        self,
        *,
        source_root,
        checkpoint,
        frozen,
        activation_checkpointing=False,
        grid_size=0.05,
        feature_recipe=NATIVE_STAGE_RECIPE,
    ):
        nn.Module.__init__(self)
        self.feature_recipe = feature_recipe
        self.feature_channels = utonia_feature_channels(feature_recipe)
        if float(grid_size) != 0.05:
            raise ValueError("Utonia comparison grid must remain 5 cm")
        source = Path(source_root).resolve(strict=True)
        if file_sha256(source / "utonia/model.py") != UTONIA_MODEL_SHA256:
            raise ValueError("Utonia implementation differs from the pinned official source")
        sys.path.insert(0, str(source))
        module = importlib.import_module("utonia.model")
        if Path(module.__file__).resolve() != source / "utonia/model.py":
            raise RuntimeError("Imported Utonia from a different source snapshot")
        observed = file_sha256(checkpoint)
        if observed != UTONIA_CHECKPOINT_SHA256:
            raise ValueError(f"Utonia Small checkpoint SHA256 mismatch: {observed}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = dict(payload["config"])
        validate_checkpoint_config(config)
        self.encoder = module.PointTransformerV3(**config)
        expected, incoming = self.encoder.state_dict(), payload["state_dict"]
        missing = sorted(set(expected) - set(incoming))
        unexpected = sorted(set(incoming) - set(expected))
        incompatible = {
            name: {"expected": list(expected[name].shape), "supplied": list(value.shape)}
            for name, value in incoming.items()
            if name in expected and expected[name].shape != value.shape
        }
        self.load_report = {
            "model": "utonia_small",
            "file_sha256": observed,
            "strict": True,
            "source_commit": UTONIA_SOURCE_COMMIT,
            "checkpoint_revision": UTONIA_CHECKPOINT_REVISION,
            "tensor_count": len(incoming),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "incompatible_tensors": incompatible,
            "intentionally_removed_keys": [],
            "pretraining_mask_token_retained": True,
            "config": config,
            "attention_qkv_dtype": "bfloat16",
            "coordinate_scaling": 1.0,
            "extra_input_transforms": [],
        }
        if missing or unexpected or incompatible or len(incoming) != UTONIA_STATE_ENTRIES:
            raise RuntimeError(f"Released Utonia encoder mismatch: {self.load_report}")
        self.encoder.load_state_dict(incoming, strict=True)
        if any(not torch.equal(expected[name], value) for name, value in incoming.items()):
            raise RuntimeError("Loaded Utonia tensor values differ from the released checkpoint")
        count = sum(p.numel() for p in self.encoder.parameters())
        if count != UTONIA_ENCODER_PARAMETERS:
            raise ValueError(f"Unexpected Utonia Small parameter count: {count}")
        self.in_channels = 6
        self.grid_size = float(grid_size)
        self.voxel_reduce = "representative"
        self.representative_sampling = "first"
        self.activation_checkpointing = bool(activation_checkpointing)
        self.frozen = bool(frozen)
        self.set_frozen(frozen)
        self.load_report.update(
            parameters=count,
            state_sha256=tensor_hash(self),
            normalization_modules={
                "batchnorm": sum(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in self.modules()),
                "layernorm": sum(isinstance(m, nn.LayerNorm) for m in self.modules()),
            },
        )

    def _encode(self, coord, grid, feat, offsets):
        point = self.encoder(
            {
                "coord": coord,
                "grid_coord": grid,
                "feat": torch.cat((coord, feat), dim=1),
                "offset": offsets,
            }
        )
        descending = [point]
        while "pooling_parent" in point:
            point = point["pooling_parent"]
            descending.append(point)
        levels = list(reversed(descending))
        if len(levels) != 5 or tuple(p.feat.shape[1] for p in levels) != UTONIA_ENCODER_CHANNELS:
            raise RuntimeError("Utonia native stage count or ordering changed")
        maps = tuple(p.pooling_inverse.long() for p in levels[1:])
        for child, parent, mapping in zip(levels[:-1], levels[1:], maps, strict=True):
            if (
                mapping.shape != (len(child.feat),)
                or mapping.min() < 0
                or mapping.max() >= len(parent.feat)
                or not torch.equal(parent.batch[mapping], child.batch)
                or not torch.equal(parent.grid_coord[mapping], child.grid_coord >> 1)
            ):
                raise RuntimeError("Invalid Utonia pooling inverse or scene boundary")
        features = aggregate_encoder_features([p.feat for p in levels], maps, recipe=self.feature_recipe)
        if tuple(p.shape[1] for p in features) != self.feature_channels:
            raise RuntimeError("Utonia feature aggregation changed")
        return (
            features,
            tuple(p.grid_coord for p in levels),
            tuple(p.coord for p in levels),
            tuple(p.offset for p in levels),
            maps,
        )

    def forward(self, *args, **kwargs):
        from dataclasses import replace

        result = super().forward(*args, **kwargs)
        return replace(
            result,
            memory_levels=tuple(
                replace(level, name=level.name.replace("concerto_", "utonia_"))
                for level in result.memory_levels
            ),
        )
