"""Export the display masks for Figures 6 and 11, independently of AP scoring."""

import argparse
from pathlib import Path

import numpy as np
import torch
from loc3d.evaluation.backbone_batchnorm import current_batch_without_updates
from loc3d.runtime.config import preset
from loc3d.tasks.cli import resolved_task_config
from loc3d.tasks.contracts import model_contract
from loc3d.tasks.mask3d.config import set_seed
from loc3d.tasks.mask3d.engine import _make_dataset
from loc3d.tasks.mask3d.factory import build_model
from loc3d.tasks.mask3d.metrics.litept_mask3d_ca_ap import (
    expand_segment_logits_to_vertices,
    raw_query_proposals,
)
from loc3d.tasks.weights import load_weights, read_weights

SCENES = {
    6: ["scene0552_00"],
    11: ["scene0549_00", "scene0651_02", "scene0633_01", "scene0423_01", "scene0488_01"],
}


def display(prediction, figure):
    """Return one-based instance labels, original query IDs and their confidences."""
    masks, scores, queries = raw_query_proposals(prediction, topk=None)
    masks = np.asarray(masks)
    sizes = masks.sum(1)
    labels = np.zeros(masks.shape[1], dtype=np.int32)
    if figure == 6:
        kept = []
        for i in np.argsort(-scores, kind="stable"):
            if scores[i] < 0.25 or sizes[i] < 100:
                continue
            if any(2 * (masks[i] & masks[j]).sum() > (masks[i] | masks[j]).sum() for j in kept):
                continue
            kept.append(i)
            labels[(labels == 0) & masks[i]] = len(kept)
            if len(kept) == 20:
                break
    else:
        # The gallery chooses a winner per vertex. A tie goes to the lower query ID.
        logits = prediction.get("mask_logits")
        if logits is None:
            logits = expand_segment_logits_to_vertices(
                prediction["segment_mask_logits"], prediction["point_to_segment"]
            )
        best = np.zeros(len(labels), dtype=np.float32)
        for i in np.argsort(queries):
            if scores[i] < 0.5 or sizes[i] < 100:
                continue
            value = logits[queries[i]].detach().float().cpu().sigmoid().numpy() * np.float32(scores[i])
            take = masks[i] & (value > best)
            labels[take], best[take] = i + 1, value[take]
        visible = labels > 0
        kept = np.unique(labels[visible]) - 1
        labels[visible] = np.searchsorted(kept, labels[visible] - 1) + 1
    return dict(instance=labels, query_indices=queries[kept], scores=scores[kept])


def restore(cfg, checkpoint, epoch, device):
    if checkpoint.suffix == ".safetensors":
        state, metadata = read_weights(checkpoint, "mask3d")
        completed = int(metadata["epoch"])
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved["model_contract"] != model_contract(cfg):
            raise ValueError("Checkpoint backbone or decoder differs from the selected method")
        state, completed = saved["model_state_dict"], saved["epoch"]
    if completed != epoch:
        raise ValueError(f"Expected a Mask3D checkpoint at epoch {epoch}")
    model, _ = build_model(cfg, device)
    load_weights(model, state)
    return model.eval().requires_grad_(False)


def settings(args):
    job = argparse.Namespace(
        config=preset("tasks/mask3d.yaml"),
        comparison="utonia" if args.method == "utonia" else None,
        output=args.output,
        backbone_checkpoint=None,
        set=["data.preload=false"],
        show_config=False,
    )
    return resolved_task_config(job, action="evaluate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=int, choices=SCENES, required=True)
    parser.add_argument("--method", choices=["loc3d", "utonia"], default="loc3d")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.figure == 11 and args.method != "loc3d":
        parser.error("Figure 11 uses LOC3D")
    cfg = settings(args)
    set_seed(42)
    model = restore(cfg, args.checkpoint, 50 if args.figure == 6 else 600, torch.device("cuda"))
    dataset = _make_dataset(cfg, train=False)
    args.output.mkdir(parents=True, exist_ok=True)
    for scene in SCENES[args.figure]:
        set_seed(42)
        item = dataset.get_full_item(dataset.scene_ids.index(scene))
        with torch.inference_mode(), current_batch_without_updates(model.backbone):
            pred = model(item["points"].cuda(), item["features"].cuda(), item["scan_segments"].cuda())[0]
            fields = display(pred, args.figure)
        path = args.output / f"{scene}-{args.method}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, xyz=item["points"].numpy(), **fields)
        print(path, len(fields["scores"]), "instances")


if __name__ == "__main__":
    main()
