"""Export the Figure 12 point masks from the frozen KITTI-360 task checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import torch
from loc3d.inference.api import litept_root
from loc3d.models.backbones import comparison_config
from loc3d.runtime.config import expand_environment, load_config, preset
from loc3d.tasks.agile3d.engine import set_seed
from loc3d.tasks.weights import load_weights
from loc3d.transfer import agile, mask
from loc3d.transfer.__main__ import schedule
from loc3d.transfer.io import checked_npz, read, require, sha
from scipy.optimize import linear_sum_assignment

# Zero-based positions in the Table 14 manifests. Check identity before inference.
CROPS = {
    1938: ("0006_0000000002_0000000403", 20002),
    432: ("0000002695_0000002925", 41006),
    939: ("0002_0000005125_0000005328", 34059),
}
TILES = {
    2609: "2013_05_28_drive_0006_sync__0000009383_0000009570__049",
    586: "2013_05_28_drive_0000_sync__0000003711_0000003928__010",
}


def restore(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    recipe = checkpoint["recipe"]
    task = args.task
    expected = schedule("kitti360", task, "frozen")
    require(all(recipe.get(k) == v for k, v in expected.items()), "Expected a Table 14 run")
    require(not recipe["smoke"] and recipe.get("comparison", "loc3d") == args.method, "Wrong run")
    require(
        checkpoint["epoch"] == expected["epochs"] and checkpoint["updates"] == expected["updates"],
        "Training is incomplete",
    )
    names = ("val", "episodes") if task == "agile3d" else ("val",)
    for name in names:
        require(sha(args.data / f"{name}.json") == recipe["manifests"][name], "Validation set changed")
    path = preset(f"tasks/{task}.yaml")
    require(sha(path) == recipe["config"], "Task configuration changed")
    config = load_config(path, expand_env=False)
    if args.method == "utonia":
        comparison_config(config, "utonia")
        config["utonia"] = expand_environment(config["utonia"])
        require(sha(config["utonia"]["checkpoint"]) == recipe["comparison_weights"], "Wrong Utonia-S")
    if task == "agile3d":
        model = agile.build(config, litept_root(), None, "kitti360", True).to(device)
    else:
        model = mask.build(config, litept_root(), None, True, device, dataset="kitti360")
    load_weights(model, checkpoint["model"])
    return model.eval().requires_grad_(False)


def interactive(model, root, row, device):
    a = checked_npz(root / row["path"], row["sha256"])
    geom = agile.geometry(a)
    official = agile.components(outdoor=True)
    masks = []
    measure = official["mean_iou_scene"]

    # Record the original-point predictions as they enter the benchmark metric.
    def capture(prediction, target):
        if len(masks) <= 5:
            masks.append(prediction.reshape(-1).cpu().numpy().astype(bool))
        return measure(prediction, target)

    set_seed(agile.episode_seed("kitti360", row["scene"], row["object_id"]))
    result, _ = agile.evaluate_case(model, a["label"], geom, {**official, "mean_iou_scene": capture}, device)
    return click_panels(a, geom, result, masks)


def click_panels(a, geom, result, masks):
    first = result["clicks"][0]["new_indices"]["1"][0]
    return dict(
        xyz=a["coord"],
        rgb=a["color"],
        target=a["label"].astype(bool),
        masks=np.stack([masks[1], masks[5]]),
        first_click=geom["unique"][first],
        iou=np.asarray(result["iou"])[[1, 5]],
    )


def display(labels, masks, predictions):
    """Match display colors by IoU. Higher-scoring masks own overlapping points."""
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    ids = ids[np.argsort(-counts, kind="stable")]
    target = np.zeros(len(labels), dtype=np.int32)
    for slot, obj in enumerate(ids, 1):
        target[labels == obj] = slot
    kept = sorted((p for p in predictions if p["score"] >= 0.5), key=lambda p: -p["score"])
    queries = np.asarray([p["query_id"] for p in kept], dtype=np.int64)
    selected = masks[queries]
    overlap = np.empty((len(kept), len(ids)))
    for i, region in enumerate(selected):
        for j, obj in enumerate(ids):
            gt = labels == obj
            overlap[i, j] = (region & gt).sum() / (region | gt).sum()
    match = {i: j + 1 for i, j in zip(*linear_sum_assignment(-overlap)) if overlap[i, j] > 0}
    instance = np.zeros_like(target)
    colors = []
    extra = len(ids)
    for i, region in enumerate(selected):
        if i not in match:
            extra += 1
        colors.append(match.get(i, extra))
        instance[region & (instance == 0)] = colors[-1]
    return dict(
        target=target,
        instance=instance,
        masks=selected,
        query_indices=queries,
        scores=np.asarray([p["score"] for p in kept]),
        colors=np.asarray(colors, dtype=np.int32),
    )


@torch.inference_mode()
def automatic(model, root, row, device):
    xyz, rgb, normal, labels, objects = mask.tile(root, row)
    first, inverse = mask.quantize(xyz, device)
    counts, ignored, gt = mask.targets(labels, objects, inverse, len(first))
    features = np.column_stack((rgb[first], normal[first]))
    with mask.evaluation_mode(model):
        mask.set_seed(mask.scene_seed("kitti360", row["scene"]))
        pred = model(
            torch.as_tensor(xyz[first], device=device),
            torch.as_tensor(features, device=device),
            torch.arange(len(first), device=device),
        )[0]
    logits = pred["mask_logits"].cpu()
    records = mask.make_records(
        row["scene"], logits, pred["object_logits"].cpu(), counts, ignored, gt, objects
    )
    masks = (logits > 0).numpy()[:, inverse]
    return dict(
        xyz=xyz, rgb=np.rint(255 * rgb).astype(np.uint8),
        **display(labels, masks, records["predictions"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--task", choices=("agile3d", "mask3d"), required=True)
    parser.add_argument("--method", choices=("loc3d", "utonia"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    clicks = args.task == "agile3d"
    rows = read(args.data / ("episodes.json" if clicks else "val.json"))
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = not clicks
    set_seed(42)
    model = restore(args, device)
    args.output.mkdir(parents=True, exist_ok=True)
    for index, expected in (CROPS if clicks else TILES).items():
        row = rows[index]
        identity = (row["scene"], row["instance"]) if clicks else row["scene"]
        require(identity == expected, f"Unexpected validation example at index {index}")
        fields = (interactive if clicks else automatic)(model, args.data, row, device)
        path = args.output / f"{args.task}-{index}-{args.method}.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, **fields)
        print(path)


if __name__ == "__main__":
    main()
