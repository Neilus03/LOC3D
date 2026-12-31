"""Extract a portable LOC3D encoder from a trusted local training checkpoint."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

from loc3d.runtime.records import file_sha256, write_json


def encoder_state(payload, reference):
    """Validate both copies of the backbone, including persistent BatchNorm state."""
    import torch

    state = payload["backbone_state_dict"]
    full = payload["model_state_dict"]
    if len(reference) != 302 or state.keys() != reference.keys():
        raise ValueError("Expected the 302 LitePT-S* backbone tensors")
    if {k.removeprefix("backbone.") for k in full if k.startswith("backbone.")} != state.keys():
        raise ValueError("Inconsistent model and backbone keys")
    for key, target in reference.items():
        tensor = state[key]
        copied = full["backbone." + key]
        if (tensor.shape != target.shape or tensor.dtype != target.dtype
                or copied.dtype != tensor.dtype or not torch.equal(copied, tensor)
                or not torch.isfinite(tensor).all()):
            raise ValueError(f"Backbone tensor mismatch: {key}")
    return {k: v.detach().contiguous().clone() for k, v in state.items()}


def export_encoder(checkpoint: Path, litept_root: Path, output: Path):
    import torch
    from safetensors.torch import load_file, save_file
    from loc3d.models.litept_wrapper import LitePTBackbone

    if output.suffix != ".safetensors":
        raise ValueError("Choose an output filename ending in .safetensors")
    card = output.with_suffix(".json")
    if output.exists() or card.exists():
        raise FileExistsError(f"Use a fresh destination for {output} and its JSON record")
    # Resumable checkpoints contain Python RNG objects. Only accept trusted
    # local files from the training command here, never downloaded model files.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("schema") == "loc3d.sam2_direct_mask/v1":
        config = payload["contract"]
    elif payload.get("schema_version") == "litept_rgbn6_multigranular_pretrain_checkpoint/v2":
        config = payload["resolved_config"]
    else:
        raise ValueError("Expected a local pretraining checkpoint")
    if int(payload["epoch"]) <= 0 or int(payload["update"]) <= 0:
        raise ValueError("Choose a trained checkpoint after epoch zero")
    if config["grid_size"] != 0.02:
        raise ValueError("LOC3D export expects the Structured3D 2 cm recipe")
    model = LitePTBackbone(litept_root=str(litept_root), in_channels=6,
        grid_size=0.02, litept_variant="litept_s_star", voxel_reduce="representative",
        representative_sampling="first", cache_training_voxelization=False)
    state = encoder_state(payload, model.state_dict())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        staged = Path(folder) / output.name
        save_file(state, staged, metadata={"format": "pt", "task": "encoder",
                                           "epoch": str(payload["epoch"])})
        restored = load_file(staged)
        model.load_state_dict(restored, strict=True)
        for key, tensor in state.items():
            torch.testing.assert_close(restored[key], tensor, rtol=0, atol=0)
        record = {
            "schema": "loc3d_encoder/v1", "architecture": "litept_s_star",
            "input": "rgbn6", "native_dim": 72, "grid_size": 0.02,
            "batchnorm": "saved", "tensor_count": len(state),
            "epoch": int(payload["epoch"]), "update": int(payload["update"]),
            "source_sha256": file_sha256(checkpoint), "sha256": file_sha256(staged),
            "size_bytes": staged.stat().st_size,
        }
        os.link(staged, output)
    write_json(card, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted local training checkpoint")
    parser.add_argument("--litept-root", type=Path, default=os.environ.get("LOC3D_LITEPT_ROOT"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.litept_root is None:
        parser.error("Set LOC3D_LITEPT_ROOT or supply --litept-root")
    record = export_encoder(args.checkpoint, args.litept_root, args.output)
    print(f"Exported {record['tensor_count']} tensors to {args.output} (SHA-256 {record['sha256']})")
