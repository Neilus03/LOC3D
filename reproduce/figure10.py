"""Replay the nine Figure 10 click sequences on full ScanNet validation scenes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from loc3d.inference.api import litept_root
from loc3d.inference.backends import constrain_token_labels, prepare_clicks
from loc3d.models.backbones import comparison_config
from loc3d.retrieval.data import load_scene
from loc3d.retrieval.encoder import center_points, encode_scene
from loc3d.runtime.config import expand_environment, load_config, preset
from loc3d.tasks.agile3d import engine, trainer
from loc3d.tasks.weights import load_weights
from loc3d.transfer import agile

# Original mesh vertices. Each tuple is a separate query. Negative means background.
CLICKS = {
    "scene0378_00": [(73553,), (73553, -118169, -72571), (118169, -73553)],
    "scene0278_00": [(39612,), (40837,), (40837, -39612)],
    "scene0316_00": [(22005,), (22005, -18904), (22005, -18904, 21417)],
}
EPOCHS = {"loc3d": 1100, "segment3d": 1024}


def restore(method, checkpoint):
    cfg = load_config(preset("tasks/agile3d.yaml"), expand_env=False)
    if method == "segment3d":
        comparison_config(cfg, method)
        cfg[method] = expand_environment(cfg[method])
    model = agile.build(cfg, litept_root(), None, "scannet", frozen=True)
    saved = trainer.load_checkpoint(checkpoint, cfg)
    identity = saved.get("data_identity") or {}
    scenes = set()
    for split in ("train", "val"):
        scenes.update(preset(f"splits/agile3d_{split}.txt").read_text().split())
    if (
        saved["epoch"] + 1 != EPOCHS[method]
        or not saved.get("initialization", {}).get("frozen_encoder")
        or "sparse" in identity
        or set(identity.get("scenes", ())) != scenes
    ):
        raise ValueError(f"Use the frozen, fully supervised {method} checkpoint at epoch {EPOCHS[method]}")
    load_weights(model, saved["model"])
    return model.eval().requires_grad_(False)


def decode(decoder, features, xyz, inverse, prompts):
    masks = []
    for prompt in prompts:
        events = [{"point_index": abs(p), "positive": p > 0} for p in prompt]
        ids, times, objects = prepare_clicks(events, inverse, decoder.max_click_events)
        logits = decoder(features, xyz, clicks=ids, click_times=times)["pred_masks"]
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite mask logits")
        labels = constrain_token_labels(logits.argmax(1).cpu().numpy(), events, inverse, objects)
        masks.append(labels[inverse] == 1)
    return np.stack(masks)


@torch.inference_mode()
def predict(model, method, scene, points, rgb, normals):
    # The illustration uses centered, native 5 cm cells, with the first vertex
    # per cell as representative. The quantitative AGILE3D loader shifts by min.
    device = next(model.parameters()).device
    xyz = center_points(points)
    grid, first, inverse = np.unique(
        np.floor(xyz * 20).astype(np.int32), axis=0, return_index=True, return_inverse=True
    )
    inverse = inverse.reshape(-1)
    if method == "loc3d":
        features, mapping = encode_scene(model.backbone, points, rgb, normals, scene)
        if not np.array_equal(inverse, mapping):
            raise ValueError(f"Unexpected 5 cm cell assignments for {scene}")
        features = torch.from_numpy(features).to(device)
    else:
        grid -= grid.min(0)
        color = torch.from_numpy(rgb[first]).to(device).float() / 255
        features = model.backbone.encode_grid(torch.from_numpy(grid).to(device), color)
    coords = torch.from_numpy(xyz[first]).to(device)
    return decode(model.decoder, features, coords, inverse, CLICKS[scene])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Retrieval input root")
    parser.add_argument("--method", choices=EPOCHS, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained full-data checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    engine.set_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = restore(args.method, args.checkpoint).cuda()
    args.output.mkdir(parents=True, exist_ok=True)
    for scene in CLICKS:
        xyz, rgb, normals, _ = load_scene(args.root, "scannet", scene)
        masks = predict(model, args.method, scene, xyz, rgb, normals)
        path = args.output / f"{scene}-{args.method}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, xyz=xyz, rgb=rgb, masks=masks)
        print(path, masks.sum(1).tolist())


if __name__ == "__main__":
    main()
