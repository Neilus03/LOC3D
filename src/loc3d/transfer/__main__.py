"""Train a fresh target head (Tables 4, 14) or transfer the ScanNet head (Table 12)."""

import argparse
import json
import os
from pathlib import Path

import torch

from loc3d.runtime.config import load_config, preset
from loc3d.runtime.records import save_torch
from loc3d.tasks.agile3d import engine
from loc3d.tasks.weights import load_weights

from . import agile, mask
from .io import check_recipe, read, require, save, sha, writer


def schedule(dataset, task, mode):
    require(dataset in ("s3dis", "scannetpp", "kitti360"), "Unknown transfer dataset")
    require(mode in ("joint", "frozen"), "Expected frozen or joint")
    require(dataset != "kitti360" or mode == "frozen", "Table 14 only uses frozen backbones")
    outdoor = dataset == "kitti360"
    if task == "agile3d":
        epochs = 2200 if dataset == "s3dis" else 1100
        steps = {"s3dis": 203, "scannetpp": 856, "kitti360": 240}[dataset]
    else:
        require(task == "mask3d", "Unknown task")
        epochs = 1200 if dataset == "s3dis" else 600
        steps = {"s3dis": 204, "scannetpp": 856, "kitti360": 1200}[dataset]
    recalibrate = not outdoor and task == "mask3d" and mode == "joint"
    return dict(
        dataset=dataset,
        task=task,
        mode=mode,
        epochs=epochs,
        steps_per_epoch=steps,
        updates=epochs * steps,
        normalization="train_scene_calibration" if recalibrate else "saved",
    )


def manifests(root, dataset, task, smoke):
    recipe = read(root / "recipe.json")
    require(recipe["dataset"] == dataset, "Dataset differs from the preparation recipe")
    if not smoke:
        require(
            not recipe.get("synthetic") and recipe.get("device", "cuda") == "cuda",
            "Use CUDA preparation and real inputs for paper runs",
        )
    train = read(root / "train.json")
    val = read(root / "val.json")
    held = {x["scene"] for x in val}
    seen = {x["scene"] for x in train}
    require(
        len(seen) == len(train) and len(held) == len(val) and not seen & held,
        "Duplicate or overlapping scenes",
    )
    if dataset == "kitti360":
        require(
            not {x["window"] for x in train} & {x["window"] for x in val}
            and all(x["drive"] != "0000" for x in train),
            "Invalid training windows",
        )
    if task == "agile3d":
        val = read(root / "episodes.json")
        require(
            len({(x["scene"], x["object_id"]) for x in val}) == len(val), "Repeated validation episodes"
        )
    if not smoke:
        counts = {"s3dis": (204, 68, 2330), "scannetpp": (856, 50, 2661), "kitti360": (6453, 3617, 3572)}
        n, m, k = counts[dataset]
        require(
            len(train) == n and len(held) == m and len(val) == (k if task == "agile3d" else m),
            "Incomplete transfer split",
        )
    if smoke:
        if task == "mask3d":
            val = [x for x in val if x["objects"]]
        train = [x for x in train if x["objects"]][:2]
        val = val[:2]
    require(train and val, "Empty transfer split")
    return train, val


def train(model, config, args, recipe, train_rows, device):
    interactive = args.task == "agile3d"
    root = args.data
    epochs = recipe["epochs"]
    if interactive:
        loader, optimizer, scheduler = agile.training(root, train_rows, model, args.dataset, epochs)
        if args.smoke and args.dataset == "kitti360":
            loader.dataset.steps = len(train_rows)
        official = agile.components(args.dataset == "kitti360")
    else:
        loader, optimizer, scheduler = mask.training(
            root, train_rows, model, args.dataset, epochs, recipe["workers"]
        )
        criterion = mask.criterion(device)
    require(args.smoke or len(loader) == recipe["steps_per_epoch"], "Unexpected updates per epoch")
    start = 0
    path = args.output / "checkpoint.pt"
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        require(checkpoint["recipe"] == recipe, "Resume contract changed")
        load_weights(model, checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start = checkpoint["epoch"]
        require(
            checkpoint["updates"] == start * len(loader)
            and scheduler.last_epoch == (start if interactive else start * len(loader)),
            "Inconsistent resume state",
        )
        del checkpoint
    elif args.evaluate_only:
        raise FileNotFoundError(path)
    if args.evaluate_only:
        require(start == epochs, "Evaluation requires the final checkpoint")
    for epoch in range(start, epochs):
        model.train()
        loader.dataset.epoch = epoch
        if interactive:
            loader.generator.manual_seed(engine.paired_training_seed(42, epoch, 0))
        else:
            mask.set_seed(43 + epoch)
        loss_sum = 0.0
        for index, batch in enumerate(loader, 1):
            if interactive:
                engine.set_seed(engine.paired_training_seed(42, epoch, index))
                result = agile.train_batch(model, optimizer, batch, config, official, device)
                loss_sum += result["loss"]
            else:
                loss_sum += mask.train_batch(model, optimizer, batch, criterion, device)
                scheduler.step()
        if interactive:
            scheduler.step()
        progress = dict(
            epoch=epoch + 1, updates=(epoch + 1) * len(loader), mean_loss=loss_sum / len(loader)
        )
        print(json.dumps(progress), flush=True)
        save_torch(
            path,
            dict(
                recipe=recipe,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                **progress,
            ),
        )


def check_scannet_head(payload):
    """The zero-shot study used a frozen head trained on the nested 5% split."""
    scenes = set(preset("splits/scannet_limited_seed42.txt").read_text().split()[:60])
    val = set(preset("splits/agile3d_val.txt").read_text().split())
    data = payload.get("data_identity") or {}
    require(
        payload.get("epoch") == 1099
        and payload.get("initialization", {}).get("frozen_encoder")
        and "sparse" not in data
        and set(data.get("scenes", ())) == scenes | val,
        "Table 12 requires a frozen encoder and the final 5% ScanNet training checkpoint",
    )


def run(args):
    recipe = schedule(args.dataset, args.task, args.mode)
    interactive = args.task == "agile3d"
    if args.from_scannet:
        require(
            interactive and args.dataset != "kitti360" and args.mode == "frozen",
            "Table 12 requires a frozen ScanNet AGILE3D model and an indoor target",
        )
        recipe.update(epochs=0, steps_per_epoch=0, updates=0, source="scannet")
        recipe["click_distance"] = "dense" if args.dataset == "s3dis" else "blocked_4096"
    comparison = getattr(args, "comparison", None)
    if comparison:
        if comparison == "segment3d":
            require(args.dataset != "kitti360", "Segment3D transfer uses indoor targets")
        else:
            require(
                args.dataset == "kitti360" or args.from_scannet, "Utonia transfer is in Tables 12 and 14"
            )
        recipe["comparison"] = comparison
    if getattr(args, "original_scannetpp_distances", False):
        require(
            args.from_scannet and args.dataset == "scannetpp",
            "--original-scannetpp-distances requires ScanNet++ and --from-scannet",
        )
        count = agile.DENSE_EPISODES[comparison or "loc3d"]
        if count:
            recipe.update(click_distance="dense_then_blocked_4096", dense_episodes=count)
    if args.plan:
        print(json.dumps(recipe, indent=2))
        return
    require(args.data and args.output and args.litept_root, "Specify data, output and the LitePT root")
    require(
        bool(args.from_scannet) != bool(args.backbone), "Choose a backbone or a trained ScanNet model"
    )
    require(torch.cuda.is_available(), "Transfer training and inference require CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    # Training and Mask3D evaluation used the PyTorch 2.4 convolution default.
    torch.backends.cudnn.allow_tf32 = True
    engine.set_seed(42)
    train_rows, val_rows = manifests(args.data, args.dataset, args.task, args.smoke)
    if recipe.get("dense_episodes") and not args.smoke:
        agile.check_scannetpp_order(val_rows)
    cfg_path = preset(f"tasks/{args.task}.yaml")
    config = load_config(cfg_path, expand_env=False)
    if comparison:
        from loc3d.models.backbones import comparison_config
        from loc3d.runtime.config import expand_environment

        comparison_config(config, comparison)
        config[comparison] = expand_environment(config[comparison])
        recipe["comparison_weights"] = sha(config[comparison]["checkpoint"])
    names = ["recipe", "train", "val"] + (["episodes"] if interactive else [])
    recipe.update(
        config=sha(cfg_path),
        input_weights=sha(args.from_scannet or args.backbone),
        manifests={n: sha(args.data / f"{n}.json") for n in names},
        smoke=args.smoke,
        workers=0 if interactive or args.smoke else 4,
    )
    if args.smoke and not args.from_scannet:
        recipe.update(epochs=2, steps_per_epoch=2, updates=4)
    with writer(args.output):
        check_recipe(args.output, recipe)
        if interactive:
            model = agile.build(
                config, args.litept_root, args.backbone, args.dataset, args.mode == "frozen"
            ).to(device)
        else:
            model = mask.build(
                config, args.litept_root, args.backbone, args.mode == "frozen", device, dataset=args.dataset
            )
        if args.from_scannet:
            from loc3d.tasks.agile3d.trainer import load_checkpoint

            payload = load_checkpoint(args.from_scannet, config)
            if not args.smoke:
                check_scannet_head(payload)
            load_weights(model, payload["model"])
        else:
            frozen = engine.state_sha256(model.backbone.state_dict()) if args.mode == "frozen" else None
            train(model, config, args, recipe, train_rows, device)
            if frozen:
                require(
                    engine.state_sha256(model.backbone.state_dict()) == frozen, "Frozen backbone changed"
                )
        if recipe["normalization"] == "train_scene_calibration":
            mask.recalibrate(model, args.data, train_rows, device)
        if interactive and args.dataset == "kitti360":
            # The final KITTI-360 click evaluation explicitly disabled cuDNN TF32.
            torch.backends.cudnn.allow_tf32 = False
        if args.dataset == "kitti360" or args.from_scannet:
            model.eval().requires_grad_(False)
        if interactive:
            metrics, records = agile.evaluate(
                args.data, val_rows, model, args.dataset, device,
                from_scannet=bool(args.from_scannet),
                dense_episodes=recipe.get("dense_episodes", 0),
            )
        else:
            metrics, records = mask.evaluate(args.data, val_rows, model, args.dataset, device)
        report = dict(recipe=recipe, **metrics)
        save(args.output / "records.json", records)
        save(args.output / "metrics.json", report)
        print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("s3dis", "scannetpp", "kitti360"))
    parser.add_argument("task", choices=("agile3d", "mask3d"))
    parser.add_argument("--mode", choices=("joint", "frozen"), default="frozen")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backbone", type=Path)
    parser.add_argument(
        "--comparison",
        choices=("utonia", "segment3d"),
        help="Comparison backbone for Tables 4, 12 and 14",
    )
    parser.add_argument("--litept-root", type=Path, default=os.environ.get("LOC3D_LITEPT_ROOT"))
    parser.add_argument(
        "--from-scannet",
        type=Path,
        help="Evaluate a trained ScanNet AGILE3D checkpoint without adaptation",
    )
    parser.add_argument(
        "--original-scannetpp-distances",
        action="store_true",
        help="Replay the Table 12 switch from dense to blocked distances (higher GPU memory use)",
    )
    parser.add_argument(
        "--plan", action="store_true", help="Print the paper schedule without data or a GPU"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Short diagnostic on a subset of the prepared data"
    )
    parser.add_argument(
        "--evaluate-only", action="store_true", help="Require a completed run or a ScanNet checkpoint"
    )
    args = parser.parse_args()
    if args.comparison and args.backbone:
        parser.error("Use the comparison checkpoint environment variable instead of --backbone")
    name = (args.comparison or "").upper()
    variable = f"LOC3D_{name}_CHECKPOINT" if name else "LOC3D_BACKBONE_CHECKPOINT"
    if not args.from_scannet and args.backbone is None and variable in os.environ:
        args.backbone = Path(os.environ[variable])
    run(args)


if __name__ == "__main__":
    main()
