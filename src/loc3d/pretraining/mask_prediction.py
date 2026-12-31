"""Matched scratch SAM2 mask objective. Two-rank SyncBN, original update schedule."""

import argparse
import fcntl
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from loc3d.data.contrastive_sampler_v2 import (
    FrameProposalCatalog,
    NoRetainedFrameGroupsError,
    sample_multigranular_frame_group_plan,
)
from loc3d.data.sam2_source import load_sam2_source
from loc3d.models.litept_mask3d import LitePTMask3DModel
from loc3d.runtime.config import preset
from loc3d.runtime.records import file_sha256 as sha
from loc3d.training.adaptation import (
    build_scene_visit_input,
    optimizer_parameter_groups,
    scene_source_for_visit,
    set_optimizer_lr,
)
from loc3d.training.contracts import lr_factor, stable_seed
from loc3d.training.logical_batch_schedule import LogicalBatchSchedule
from loc3d.training.sam2_rank_balance import ROTATING, epoch_scene_order, partition_scene_ids
from loc3d.training.sam2_sampling import sampling_visit_for_scene

from .mask_objective import prediction_loss, pure_targets


def visits(names, rank, epochs=50):
    local, count = partition_scene_ids(names, rank=rank, world_size=2, policy=ROTATING)
    for epoch in range(epochs):
        for index in epoch_scene_order(
            scene_count=len(local), visits=count, rank=rank, epoch=epoch, seed=42, policy=ROTATING
        ):
            yield epoch, local[index]


def load_scene(root, name, verify=True):
    return load_sam2_source(
        root / name / "source_manifest.json",
        input_features="rgbn6",
        coordinate_normalization_policy="structured3d_local_y_up_to_scannet_z_up_v1",
        verify_hashes=verify,
        maximum_raw_points=100_000,
        color_mean=[0.0, 0.0, 0.0],
        color_std=[1.0, 1.0, 1.0],
    )


def prepare(scene, epoch, states, update, device):
    scene = scene_source_for_visit(scene, epoch=epoch, global_seed=42)
    visit = build_scene_visit_input(
        scene=scene,
        epoch=epoch,
        global_seed=42,
        input_features="rgbn6",
        augmentation_profile="mask3d_scannet_rgbn6_fullscene_v1",
        color_mean=[0.0, 0.0, 0.0],
        color_std=[1.0, 1.0, 1.0],
    )
    points = torch.as_tensor(visit.points, device=device)
    features = torch.as_tensor(visit.features, device=device)
    sampling = sampling_visit_for_scene(
        scene, global_epoch=epoch, seed=42, cells=("2d/sam2",), saved_states=states
    )
    frames = tuple(
        FrameProposalCatalog(
            cell="2d/sam2",
            frame_id=f.physical_frame_id,
            visible_indices=torch.as_tensor(f.visible_indices, dtype=torch.long, device=device),
            proposal_offsets=torch.as_tensor(f.proposal_offsets, dtype=torch.long, device=device),
            proposal_point_indices=torch.as_tensor(
                f.proposal_point_indices, dtype=torch.long, device=device
            ),
        )
        for f in scene.frames("sam2", "train")
    )
    try:
        plan = sample_multigranular_frame_group_plan(
            scene_id=scene.scene_id,
            epoch=sampling.epoch,
            seed=42,
            points=points,
            frames_by_cell={"2d/sam2": frames},
            total_proposal_quota=16,
            cells=("2d/sam2",),
            positive_pairs_per_proposal=64,
            num_uniform_negatives=256,
            num_spatial_hard_negatives=128,
            spatial_candidate_pool=1024,
            num_feature_hard_negatives=128 if update >= 6106 else 0,
            feature_candidate_pool=1024,
            require_negative_proposal_membership=True,
            allow_shared_proposal_negatives=True,
            require_hierarchy_routes=False,
            grid_size=0.02,
            operation=sampling.operation,
            coverage_states=sampling.states_by_cell,
        )
    except NoRetainedFrameGroupsError as exc:
        plan = exc.plan
    for cell, coverage in plan.coverage_by_cell.items():
        states[sampling.keys_by_cell[cell]] = coverage.get("state_after")
    _, segments = torch.unique(
        torch.floor(points / 0.02).long(), dim=0, sorted=True, return_inverse=True
    )
    return scene, points, features, segments, plan


SCHEDULE = LogicalBatchSchedule(1465, 6, 150, (25, 50, 75, 100, 125, 150))


def save_json(path, value):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def seed(value):
    random.seed(value)
    np.random.seed(value % (2**32))
    torch.manual_seed(value)


def tensor_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--initial-checkpoint",
        type=Path,
        required=True,
        help="Trusted scratch initialization used by the contrastive run.",
    )
    p.add_argument("--litept-root", type=Path, default=os.environ.get("LOC3D_LITEPT_ROOT"))
    p.add_argument("--source-root", type=Path, default=os.environ.get("LOC3D_SOURCE_ROOT"))
    p.add_argument("--stop-update", type=int, default=12210)
    p.add_argument("--resume", type=Path)
    p.add_argument("--loader-workers", type=int, default=2)
    args = p.parse_args()
    rank, world, local = [
        int(os.environ.get(k, d)) for k, d in [("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0")]
    ]
    if world != 2:
        p.error("Launch with torchrun --standalone --nproc_per_node=2")
    if args.litept_root is None or args.source_root is None:
        p.error("Provide the LitePT and Structured3D source roots")
    if args.loader_workers < 1:
        p.error("At least one loader worker is required")
    if not 1 <= args.stop_update <= 12210:
        p.error("Choose 1 to 12210 updates for this 50-epoch control")
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    writer = None
    if rank == 0:
        writer = (out / "writer.lock").open("a")
        fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume is None and (out / "metrics.jsonl").exists():
            raise RuntimeError("Existing run requires explicit checkpoint resume")
        if args.resume and (out / "LATEST.json").exists():
            latest = json.loads((out / "LATEST.json").read_text())
            if latest["sha256"] != sha(args.resume):
                raise ValueError("Resume from the latest checkpoint or use a fresh output directory")
    initial = args.initial_checkpoint
    split = preset("splits/structured3d_train.txt")
    names = split.read_text().splitlines()
    if len(names) != 2930 or len(set(names)) != 2930:
        raise ValueError("Expected 2,930 distinct training scenes")
    manifests = hashlib.sha256()
    for name in names:
        manifests.update(bytes.fromhex(sha(args.source_root / name / "source_manifest.json")))
    seed(42)
    model = LitePTMask3DModel(
        litept_root=str(args.litept_root),
        backbone_kwargs={
            "in_channels": 6,
            "grid_size": 0.02,
            "litept_variant": "litept_s_star",
            "representative_sampling": "first",
            "feature_pyramid_mode": "mask3d_dec0_pooled_fpn",
        },
    )
    init = torch.load(initial, map_location="cpu", weights_only=True)
    if (
        init.get("schema_version") != "loc3d_initial/v1"
        or init.get("seed") != 42
        or init["architecture"]["grid_size"] != 0.02
        or init.get("public_checkpoint_used") is not False
    ):
        raise ValueError("Use the seed-42 2 cm scratch initialization from LOC3D pretraining")
    initial_state = init["model_state_dict"]
    backbone = {
        k.removeprefix("backbone."): v for k, v in initial_state.items() if k.startswith("backbone.")
    }
    if len(backbone) != 302:
        raise ValueError("Expected all 302 LitePT tensors in the scratch checkpoint")
    model.backbone.load_state_dict(backbone, strict=True)
    if not all(torch.equal(model.backbone.state_dict()[k], v) for k, v in backbone.items()):
        raise ValueError("Backbone differs from scratch initialization")
    model = model.to(device)
    if world > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    groups, group_names = optimizer_parameter_groups(
        model, backbone_lr=1e-4, head_lr=1e-4, weight_decay=0.05
    )
    optimizer = torch.optim.AdamW(groups)
    stream = list(visits(names, rank, epochs=50))
    coverage, checked = {}, set()
    start, cumulative_valid, cumulative_attempts = 0, 0, 0
    code_hashes = {
        name: sha(Path(__file__).with_name(name)) for name in ["mask_prediction.py", "mask_objective.py"]
    }
    contract = dict(
        initial_sha256=sha(initial),
        train_split_sha256=sha(split),
        source_manifests_sha256=manifests.hexdigest(),
        grid_size=0.02,
        schedule=SCHEDULE.as_dict(),
        total_updates=36630,
        warmup_updates=4151,
        global_scenes_per_update=12,
        physical_world_size=world,
        max_visit_points=100000,
        seed=42,
        precision="float32",
        feature="72D dec0",
        mask_memory="dec0 pooled FPN",
        sampler="sealed full contrastive sampler; same selected proposals",
        mask_weights={"class": 2, "bce": 5, "dice": 2, "no_object": 0.1},
        auxiliary_losses=True,
        support="pure voxels in R positive; pure voxels in Kv minus R negative; all other voxels ignored",
        backbone_peak_lr=1e-4,
        decoder_peak_lr=1e-4,
        code_hashes=code_hashes,
    )
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt["contract"] != contract or not 0 < ckpt["update"] < args.stop_update:
            raise ValueError("Checkpoint contract or requested continuation differs")
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        coverage = ckpt["rank_states"][rank]["coverage"]
        start = ckpt["update"]
        cumulative_valid = ckpt["rank_states"][rank]["valid"]
        cumulative_attempts = ckpt["rank_states"][rank]["attempts"]
    initial_hash = tensor_hash(model)
    if world > 1:
        hashes = [None] * world
        dist.all_gather_object(hashes, initial_hash)
        if len(set(hashes)) != 1:
            raise RuntimeError("Ranks have different initial model parameters or buffers")
    if rank == 0:
        save_json(out / "contract.json", contract)
        save_json(
            out / "STARTED.json",
            dict(
                pid=os.getpid(),
                world=world,
                start_update=start,
                stop_update=args.stop_update,
                device=torch.cuda.get_device_name(),
                started_unix=time.time(),
                initial_model_state_sha256=initial_hash,
            ),
        )
    model.train()
    parameters = list(model.parameters())
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()

    def reduce(value, operation=dist.ReduceOp.SUM):
        if world > 1:
            dist.all_reduce(value, op=operation)
        return value

    def submit_batch(pool, update):
        begin = SCHEDULE.consumed_visits(update - 1)
        batch = stream[begin : begin + SCHEDULE.batch_size(update)]
        jobs = []
        for epoch, name in batch:
            verify = name not in checked
            checked.add(name)
            jobs.append(pool.submit(load_scene, args.source_root, name, verify))
        return batch, jobs

    def checkpoint(update):
        state = dict(coverage=coverage, valid=cumulative_valid, attempts=cumulative_attempts)
        if world > 1:
            hashes = [None] * world
            dist.all_gather_object(hashes, tensor_hash(model))
            if len(set(hashes)) != 1:
                raise RuntimeError("Rank parameters or saved normalization buffers diverged")
        rank_states = [None] * world
        if world > 1:
            dist.all_gather_object(rank_states, state)
        else:
            rank_states[0] = state
        if rank == 0:
            value = dict(
                schema="loc3d.sam2_direct_mask/v1",
                contract=contract,
                update=update,
                epoch={1220: 5, 2441: 10, 6105: 25, 12210: 50}.get(
                    update, SCHEDULE.consumed_visits(update) / 1465
                ),
                model_state_dict=model.state_dict(),
                backbone_state_dict=model.backbone.state_dict(),
                optimizer_state_dict=optimizer.state_dict(),
                rank_states=rank_states,
                consumed_visits_per_rank=SCHEDULE.consumed_visits(update),
                saved_unix=time.time(),
            )
            path = out / f"update_{update:06d}.pt"
            tmp = path.with_suffix(".tmp")
            torch.save(value, tmp)
            if path.exists():
                raise FileExistsError(path)
            os.replace(tmp, path)
            save_json(out / "LATEST.json", dict(path=str(path), update=update, sha256=sha(path)))
        if world > 1:
            dist.barrier()

    with ThreadPoolExecutor(max_workers=args.loader_workers) as pool:
        pending = submit_batch(pool, start + 1)
        for update in range(start + 1, args.stop_update + 1):
            step_start = time.monotonic()
            batch, jobs = pending
            scenes = [job.result() for job in jobs]
            load_seconds = time.monotonic() - step_start
            if update < args.stop_update:
                pending = submit_batch(pool, update + 1)
            optimizer.zero_grad(set_to_none=True)
            factor = lr_factor(update=update, total_updates=36630, warmup_updates=4151)
            set_optimizer_lr(optimizer, factor=factor)
            valid_count, losses, samples = 0, [], []
            for (epoch, name), raw_scene in zip(batch, scenes):
                cumulative_attempts += 1
                scene, points, features, segments, plan = prepare(
                    raw_scene, epoch, coverage, update, device
                )
                admitted = reduce(
                    torch.tensor(int(bool(plan.groups)), device=device), dist.ReduceOp.MIN
                ).item()
                if not admitted:
                    samples.append(dict(scene=name, epoch=epoch, valid=False))
                    continue
                seed(stable_seed(42, rank, name, epoch, "train-forward"))
                prediction = model(points, features, segments)[0]
                targets, support, identity = pure_targets(
                    scene, plan.groups, prediction["point_to_voxel"]
                )
                loss, metrics = prediction_loss(prediction, targets, support)
                finite = reduce(torch.isfinite(loss).int(), dist.ReduceOp.MIN).item()
                if not finite:
                    raise FloatingPointError(f"Nonfinite loss at {update}/{name}")
                loss.backward()
                valid_count += 1
                losses.append(float(loss.detach()))
                samples.append(
                    dict(
                        scene=name,
                        epoch=epoch,
                        fragment=scene.crop_id,
                        points=len(points),
                        voxels=prediction["voxel_mask_logits"].shape[1],
                        target_ids=identity,
                        valid=True,
                        **metrics,
                    )
                )
                del prediction, loss, targets, support, plan, points, features, segments, scene
            cumulative_valid += valid_count
            denominator = int(reduce(torch.tensor(valid_count, device=device)).item())
            if denominator == 0:
                raise RuntimeError("No valid scenes in logical update")
            # One reduction per logical update, mathematically identical to DDP
            # averaging followed by actual-valid-scene normalization.
            used = reduce(
                torch.tensor([p.grad is not None for p in parameters], device=device, dtype=torch.int32)
            )
            flat = torch.cat(
                [(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in parameters]
            )
            reduce(flat)
            flat.div_(denominator)
            offset = 0
            used = used.cpu().tolist()
            for index, parameter in enumerate(parameters):
                size = parameter.numel()
                parameter.grad = flat[offset : offset + size].view_as(parameter) if used[index] else None
                offset += size
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 5.0, error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            record = dict(
                update=update,
                rank=rank,
                seconds=time.monotonic() - step_start,
                load_wait_seconds=load_seconds,
                elapsed_seconds=time.monotonic() - started,
                loss=np.mean(losses).item() if losses else None,
                grad_norm=float(grad_norm),
                global_valid_scenes=denominator,
                cumulative_valid=cumulative_valid,
                cumulative_attempts=cumulative_attempts,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                lr_factor=factor,
                samples=samples,
            )
            with (out / f"rank{rank}_metrics.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
            if rank == 0:
                compact = {k: v for k, v in record.items() if k != "samples"}
                with (out / "metrics.jsonl").open("a") as log:
                    log.write(json.dumps(compact) + "\n")
                save_json(
                    out / "PROGRESS.json",
                    dict(compact, updated_unix=time.time(), target=args.stop_update),
                )
                print(json.dumps(compact), flush=True)
            if update % 1000 == 0 or update == args.stop_update or update in (1220, 2441, 6105, 12210):
                checkpoint(update)
            del flat, scenes
    if rank == 0:
        latest = json.loads((out / "LATEST.json").read_text())
        save_json(
            out / ("TRAIN_COMPLETE.json" if args.stop_update == 12210 else "PAUSED.json"),
            dict(
                update=args.stop_update,
                checkpoint=latest,
                contract=contract,
                seconds=time.monotonic() - started,
                complete=args.stop_update == 12210,
                finished_unix=time.time(),
            ),
        )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
