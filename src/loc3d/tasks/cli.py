"""Public task training and evaluation commands."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from loc3d.models.backbones import TASK_COMPARISONS

from loc3d.runtime.config import expand_environment, load_config
from loc3d.runtime.records import config_sha256, file_sha256, write_json


def validate_resume_frontier(latest, resume, payload):
    """A numbered checkpoint can be newer than latest after failed validation."""
    if not latest.exists() or file_sha256(latest) == file_sha256(resume):
        return
    import torch
    previous = torch.load(latest, map_location="cpu", weights_only=False)
    if int(previous["epoch"]) >= int(payload["epoch"]):
        raise ValueError("Resume would overwrite a newer checkpoint; use a fresh output directory")
    for key in ("baseline_config_sha256", "data_identity", "model_contract"):
        if key not in previous or key not in payload or previous[key] != payload[key]:
            raise ValueError("Newer resume checkpoint belongs to a different experiment")
    for key in ("backbone_source", "backbone_checkpoint", "decoder_template", "source_file_sha256"):
        if previous.get("initialization", {}).get(key) != payload.get("initialization", {}).get(key):
            raise ValueError("Newer resume checkpoint has a different initialization")


def resolved_task_config(args, action=None):
    config = load_config(args.config, expand_env=False)
    if getattr(args, "comparison", None):
        from loc3d.models.backbones import comparison_config
        comparison_config(config, args.comparison)
    if config["task"] == "mask3d":
        for key in ("train_split", "val_split"):
            path = config["data"][key]
            if path and not path.startswith("${") and not Path(path).is_absolute():
                config["data"][key] = str((args.config.parent / path).resolve())
    if args.output is not None:
        if config["task"] == "mask3d":
            config["experiment"]["output_root"] = str(args.output.parent)
            config["experiment"]["name"] = args.output.name
        else:
            config["paths"]["output_root"] = str(args.output)
    if args.backbone_checkpoint is not None:
        name = config["model"].get("backbone_name", "litept_s_star")
        if name in TASK_COMPARISONS:
            config[name]["checkpoint"] = str(args.backbone_checkpoint)
        elif config["task"] == "mask3d":
            config["initialization"].update(backbone_source="structured3d", backbone_checkpoint=str(args.backbone_checkpoint))
        else:
            config["encoder_initialization"].update(kind="pretrained_checkpoint", checkpoint=str(args.backbone_checkpoint))
    if args.set:
        import yaml
        for assignment in args.set:
            key, separator, value = assignment.partition("=")
            if not separator:
                raise ValueError("--set expects section.key=value")
            keys, parent = key.split("."), config
            for part in keys[:-1]:
                if part not in parent or not isinstance(parent[part], dict):
                    raise ValueError(f"Unknown config section: {key}")
                parent = parent[part]
            if keys[-1] not in parent:
                raise ValueError(f"Unknown config key: {key}")
            parent[keys[-1]] = yaml.safe_load(value)
    if action == "evaluate":
        if config["task"] == "mask3d":
            config["data"]["train_split"] = None
            config["initialization"].update(backbone_source="scratch", backbone_checkpoint=None, decoder_template=None)
        else:
            config["paths"]["train_list"] = None
            config["paths"].pop("sparse_root", None)
            config["encoder_initialization"].update(kind="scratch", checkpoint=None)
            config["paths"]["decoder_initialization"] = None
    if config["task"] == "agile3d" and (action == "train" or args.protocol == "mo"):
        config["paths"]["single_object_root"] = None
    if not args.show_config:
        config = expand_environment(config)
    config["_config_sha256"] = config_sha256(config)
    config["_config_path"] = str(args.config.resolve())
    return config


def agile_paths(config, *, training=True, object_index=None):
    from .agile3d import protocol
    paths = {key: Path(value).expanduser().resolve() for key, value in config["paths"].items() if value is not None}
    paths["agile3d_root"] = Path(protocol.__file__).parent
    sparse = training and "sparse" in config
    train_key = "sparse_root" if sparse else "train_list"
    for key in ("scan_folder", "val_list", "normal_root") + ((train_key,) if training else ()):
        if not paths[key].exists():
            raise FileNotFoundError(f"{key}: {paths[key]}")
    policy = config.get("evaluation", {}).get("backbone_batchnorm_policy")
    if policy not in {"eval", "train_no_update"}:
        raise ValueError("Specify the AGILE3D BatchNorm inference policy explicitly")
    if config["protocol"].get("quantization_backend") != "numpy_utility_compat_v1":
        raise ValueError("AGILE3D uses the pinned NumPy representative ordering")
    if config["protocol"].get("coordinate_contract") != "official_agile3d_per_axis_minimum":
        raise ValueError("Unknown AGILE3D coordinate convention")
    from .data_identity import agile3d_data_identity
    config["_data_identity"] = agile3d_data_identity(paths, training=training and not sparse, object_index=object_index)
    if sparse:
        from .agile3d.limited import sparse_identity
        config["_data_identity"]["sparse"] = sparse_identity(paths, config["sparse"]["points"])
    return paths


def run_task(action, argv=None):
    parser = argparse.ArgumentParser(description=f"{action.title()} a LOC3D Mask3D or AGILE3D task.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--show-config", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backbone-checkpoint", type=Path)
    parser.add_argument("--comparison", choices=tuple(TASK_COMPARISONS),
                        help="Use a comparison backbone with matched decoder inputs.")
    parser.add_argument("--checkpoint", type=Path, help="Full task checkpoint for evaluation.")
    parser.add_argument("--resume", type=Path, help="Full task checkpoint including optimizer/RNG for continuation.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--protocol", choices=("all", "mo", "so"), default="all", help="AGILE3D evaluation coverage.")
    if action == "evaluate":
        parser.add_argument("--object-index", type=int, help="Replay one AGILE3D object by its zero-based index in the official list.")
    if action == "train":
        parser.add_argument("--stop-after-epoch", type=int, help="Stop after checkpointing this epoch, keeping the complete LR schedule.")
    args = parser.parse_args(argv)
    config = resolved_task_config(args, action)
    if action == "train" and args.stop_after_epoch is not None:
        if args.stop_after_epoch < 1:
            parser.error("--stop-after-epoch must be positive")
        # A wall-time boundary is independent of the recorded optimizer schedule.
        config["_stop_after_epoch"] = args.stop_after_epoch
    if args.show_config:
        print(json.dumps(config, indent=2))
        return
    if action == "evaluate" and args.object_index is not None:
        if config["task"] != "agile3d" or args.protocol != "so":
            parser.error("--object-index requires --protocol so for AGILE3D")
    if action == "evaluate" and args.checkpoint is None:
        parser.error("evaluation requires --checkpoint")
    if action == "train" and args.checkpoint is not None:
        parser.error("use --resume to continue training")
    if args.resume is not None and action != "train":
        parser.error("only training accepts --resume")
    if args.resume is not None and args.resume.suffix == ".safetensors":
        parser.error("--resume requires a training checkpoint including optimizer and RNG state")
    if action == "train":
        output = (Path(config["experiment"]["output_root"]) / config["experiment"]["name"]
                  if config["task"] == "mask3d" else Path(config["paths"]["output_root"]))
        if output.exists() and any(output.iterdir()):
            if args.resume is None:
                raise FileExistsError("Choose a fresh training output directory or supply --resume")
            import torch
            payload = torch.load(args.resume, map_location="cpu", weights_only=False)
            latest = output / ("checkpoints/latest.pt" if config["task"] == "mask3d" else "checkpoints/checkpoint.pth")
            if config["task"] == "mask3d":
                validate_resume_frontier(latest, args.resume, payload)
            elif latest.exists() and file_sha256(latest) != file_sha256(args.resume):
                raise ValueError("Resume would overwrite a newer checkpoint; use a fresh output directory")
            if config["task"] == "mask3d" and (output / "metrics.jsonl").exists():
                for line in (output / "metrics.jsonl").read_text().splitlines():
                    if json.loads(line).get("epoch", 0) > payload["epoch"]:
                        raise ValueError("Metrics extend beyond the resume checkpoint")
    if config["task"] == "mask3d":
        if action == "evaluate":
            from .mask3d.evaluate import evaluate
            return evaluate(config, args.checkpoint, args.device)
        from .mask3d.engine import main
        # Pass the resolved mapping directly; the engine retains its DDP,
        # target mapping, losses, scheduler and checkpoint recovery behavior.
        forwarded = ["--config", str(args.config), "--device", args.device]
        if args.resume:
            forwarded += ["--resume", str(args.resume)]
        main(forwarded, config=config)
        return
    if config["task"] != "agile3d":
        raise ValueError("task must be mask3d or agile3d")
    import torch
    from .agile3d import engine, trainer
    from .agile3d.model import Agile3DModel
    paths = agile_paths(config, training=action == "train", object_index=getattr(args, "object_index", None))
    engine.set_seed(int(config["seed"]))
    device = torch.device(args.device)
    model = Agile3DModel(config, paths).to(device)
    if action == "train":
        trainer.train(model, config, paths, device, resume=args.resume)
        return
    payload = trainer.load_checkpoint(args.checkpoint, config)
    from .weights import load_weights
    load_weights(model, payload["model"])
    model.initial_encoder_state_sha256 = engine.state_sha256(model.backbone.state_dict())
    paths["output_root"].mkdir(parents=True, exist_ok=True)
    official = engine.protocol_functions()
    result = {"checkpoint_sha256": file_sha256(args.checkpoint), "epoch": payload["epoch"] + 1,
              "evaluation_config_sha256": config["_config_sha256"], "evaluation_data": config["_data_identity"],
              "training_data": payload.get("data_identity")}
    state_before = engine.state_sha256(model.state_dict())
    if args.protocol in {"all", "mo"}:
        dataset, collate = engine.make_dataset(config, paths, official, "val")
        loader = torch.utils.data.DataLoader(dataset, batch_size=int(config["protocol"]["val_batch_size"]),
            shuffle=False, drop_last=False, collate_fn=collate, num_workers=int(config["runtime"]["num_workers"]),
            pin_memory=True, generator=torch.Generator().manual_seed(int(config["seed"]) + 1))
        result["multi_object"] = engine.evaluate(model, loader, config, paths, official, device, payload["epoch"] + 1)
    if args.protocol in {"all", "so"}:
        from loc3d.evaluation.granularity_single_object import evaluate_single
        if "single_object_root" not in paths:
            raise ValueError("SO evaluation requires paths.single_object_root")
        root = paths["single_object_root"]
        result["single_object"] = evaluate_single(
            model, config, paths, official, engine, device,
            object_list=root / "object_ids.npy", object_classes=root / "object_classes.txt",
            output=paths["output_root"] / "single_object", object_index=args.object_index,
            voxel_size=float(config["protocol"]["voxel_size_m"]),
            identity={"checkpoint_sha256": result["checkpoint_sha256"], "config_sha256": config["_config_sha256"],
                      "data_identity": config["_data_identity"]},
        )
    if engine.state_sha256(model.state_dict()) != state_before:
        raise RuntimeError("AGILE3D evaluation changed weights or running statistics")
    result["state_unchanged"] = True
    write_json(paths["output_root"] / f"evaluation_epoch_{payload['epoch'] + 1:04d}.json", result)
    print(json.dumps({k:v for k,v in result.items() if k not in {"evaluation_data","training_data","single_object"}}, indent=2), flush=True)
    if "single_object" in result:
        print(json.dumps(result["single_object"]["metrics"], indent=2), flush=True)


def train_main(argv=None):
    run_task("train", argv)


def evaluate_main(argv=None):
    run_task("evaluate", argv)
