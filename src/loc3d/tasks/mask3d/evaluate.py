"""Full ScanNet Mask3D evaluation, independent of training loaders/optimizers."""
import json
import math
import os
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from loc3d.runtime.records import file_sha256, write_json
from loc3d.tasks.contracts import model_contract
from loc3d.tasks.data_identity import mask3d_data_identity
from .config import parse_granularities, set_seed
from .data.batched_scene_batch import collate_multi_scene_samples
from .engine import _evaluate, _make_dataset
from .factory import build_model


def _serialization_order(config, checkpoint_sha256, epoch):
    """Restore the CPU RNG position used by the final in-training validation."""
    from loc3d.registry import for_mode
    from loc3d.runtime.config import preset
    from loc3d.training.contracts import load_scene_ids

    model = for_mode("instances")
    seed = int(config["experiment"]["seed"])
    standalone = {"mode": "standalone", "seed": seed}
    if (checkpoint_sha256 != model.sha256 or epoch != model.epoch
            or not config["eval"].get("replay_epoch_order", False)):
        return standalone
    if load_scene_ids(Path(config["data"]["val_split"])) != load_scene_ids(preset("splits/scannet_val.txt")):
        return standalone

    # The original single-rank run used epoch seeding, a shuffled DataLoader
    # and five scenes per step with the final partial batch retained.
    scenes = len(load_scene_ids(preset("splits/scannet_train.txt")))
    batches = math.ceil(scenes / 5)
    set_seed(seed + epoch)
    # Iterator base seed, then RandomSampler's private generator seed.
    for _ in range(2):
        torch.empty((), dtype=torch.int64).random_()
    # LitePT-S* serializes its two attention stages in four orders. Each
    # forward shuffles those orders on CPU, including during evaluation.
    for _ in range(batches * 2):
        torch.randperm(4)
    return {"mode": "final_training_epoch", "seed": seed + epoch,
            "training_batches": batches, "order_permutations": batches * 2}


def evaluate(config, checkpoint, device):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Evaluate Mask3D with one worker; its validation protocol uses one scene at a time")
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("Native Mask3D backbones require a CUDA device")
    if Path(checkpoint).suffix == ".safetensors":
        from loc3d.tasks.weights import read_weights
        state, metadata = read_weights(checkpoint, "mask3d")
        payload = {"model_state_dict": state, "epoch": int(metadata["epoch"])}
    else:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    output = Path(config["experiment"]["output_root"]) / config["experiment"]["name"]
    path = output / f"evaluation_epoch_{payload['epoch']:04d}.json"
    if path.exists():
        raise FileExistsError("Choose a fresh evaluation output directory")
    set_seed(int(config["experiment"]["seed"]))
    config["_data_identity"] = mask3d_data_identity(config, evaluation=True)
    model, initialization = build_model(config, device)
    if payload.get("model_contract") is not None and payload["model_contract"] != model_contract(config):
        raise ValueError("Checkpoint model/readout contract differs")
    from loc3d.tasks.weights import load_weights
    load_weights(model, payload["model_state_dict"])
    dataset = _make_dataset(config, train=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
        num_workers=int(config["train"]["num_workers"]), pin_memory=True,
        collate_fn=collate_multi_scene_samples)
    from .initialization import tensor_state_sha256
    state_before = tensor_state_sha256(model.state_dict())
    settings = config["eval"]
    digest = file_sha256(checkpoint)
    order = _serialization_order(config, digest, payload["epoch"])
    metrics = _evaluate(model, loader, granularity=parse_granularities(config["data"])[0],
        class_aware=config["model"]["architecture"] == "litept_mask3d_class_aware_scannet20", device=device,
        report_dbscan=bool(settings["report_dbscan"]), dbscan_eps=float(settings["dbscan_eps"]),
        dbscan_min_samples=int(settings["dbscan_min_samples"]), topk_per_image=settings["topk_per_image"],
        backbone_batchnorm_policy=settings["backbone_batchnorm_policy"])
    if tensor_state_sha256(model.state_dict()) != state_before:
        raise RuntimeError("Mask3D evaluation changed weights or running statistics")
    result = {"state_unchanged": True, "epoch": payload["epoch"], "checkpoint_sha256": digest,
        "serialization_order": order,
        "evaluation_config_sha256": config["_config_sha256"], "model_contract": model_contract(config),
        "data_identity": config["_data_identity"], "training_data_identity": payload.get("data_identity"),
        "initialization": payload.get("initialization"), "model_construction_initialization": initialization,
        "normalization_policy": settings["backbone_batchnorm_policy"], "optimizer_steps": 0, "metrics": metrics}
    write_json(path, result)
    print(json.dumps({key: value for key, value in result.items() if key not in {
        "data_identity", "training_data_identity", "initialization", "model_construction_initialization"}}, indent=2))
