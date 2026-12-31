"""Opt-in one- or two-GPU SAM2 policy, fixed evaluation and state recovery check."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def compare(a, b, *, rtol=1e-5, atol=1e-6):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key], rtol=rtol, atol=atol)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y, rtol=rtol, atol=atol)
    else:
        assert a == b


def compare_recovery(a, b):
    # Policy verification requires exact replay of random and sampling state.
    # Floating-point model/optimizer differences are measured against a fresh
    # uninterrupted control and recorded, rather than asserting GPU identity.
    for key in ("rank_coverage_states", "rank_exposure_counts", "rank_rng_states",
                "rank_sampling_totals", "update", "epoch"):
        compare(a[key], b[key])


def max_tensor_difference(a, b):
    if isinstance(a, torch.Tensor):
        return (a - b).abs().max().item() if a.numel() else 0.0
    if isinstance(a, dict):
        return max((max_tensor_difference(a[key], b[key]) for key in a), default=0.0)
    if isinstance(a, (list, tuple)):
        return max((max_tensor_difference(x, y) for x, y in zip(a, b)), default=0.0)
    return 0.0


def stricter_model_comparison(a, b):
    try:
        compare(a["model_state_dict"], b["model_state_dict"])
    except AssertionError:
        return False
    return True


def cloud():
    axes = torch.arange(16, dtype=torch.float32)
    points = torch.stack(torch.meshgrid(axes, axes, axes, indexing="ij"), dim=-1).reshape(-1, 3) * .2
    generator = torch.Generator().manual_seed(42)
    features = torch.rand((len(points), 6), generator=generator)
    features[:, 3:] = torch.nn.functional.normalize(features[:, 3:], dim=1)
    return points, features


def make_sources(folder):

    from loc3d.cli.export_structured3d_sam2 import _file_record
    from loc3d.data.prepare_2d import _array_record
    from loc3d.data.sam2_source import SCENE_SCHEMA, CACHE_SCHEMA, SOURCE_CELL
    from loc3d.runtime.records import write_json
    from loc3d.training.contracts import EXPERIMENT_ID

    source = folder / "sources"
    source.mkdir()
    points, features = cloud()
    points, features = (points * 4).numpy(), features.numpy()
    count = len(points)
    scenes = [f"scene_{index:05d}" for index in range(13)]
    # Nested masks exercise the policy difference. All points are known;
    # the CPU tests separately cover unknown points and mixed native tokens.
    proposals = (*np.split(np.arange(count), 16), np.arange(count // 2))
    sizes = [len(proposal) for proposal in proposals] * 2
    offsets = np.concatenate(([0], np.cumsum(sizes))).astype(np.int64)
    for scene in scenes:
        destination = source / scene
        destination.mkdir()
        arrays = {"points": points, "colors": np.uint8(features[:, :3] * 255),
                  "normals": features[:, 3:], "crop_indices": np.arange(count, dtype=np.int64)}
        for key, array in arrays.items():
            np.save(destination / f"{key}.npy", array)
        artifacts = {key: _array_record(destination / f"{key}.npy", relative_to=destination)
                     for key in arrays}
        cache = destination / "sam2_projection_cache.npz"
        np.savez_compressed(cache,
            schema_version=np.array(CACHE_SCHEMA), scene_id=np.array(scene),
            teacher_source_key=np.array(SOURCE_CELL),
            crop_indices_sha256=np.array(artifacts["crop_indices"]["sha256"]),
            physical_frame_ids=np.array(["0:0", "0:1"]), split_codes=np.array([0, 1], dtype=np.int8),
            frame_offsets=np.array([0, count, 2 * count], dtype=np.int64),
            eligible_point_indices=np.tile(np.arange(count, dtype=np.int64), 2),
            visible_frame_offsets=np.array([0, count, 2 * count], dtype=np.int64),
            visible_point_indices=np.tile(np.arange(count, dtype=np.int64), 2),
            proposal_frame_offsets=np.array([0, len(proposals), 2 * len(proposals)], dtype=np.int64),
            proposal_point_offsets=offsets,
            proposal_point_indices=np.tile(np.concatenate(proposals).astype(np.int64), 2))
        artifacts["sam2_projection_cache"] = _file_record(cache, relative_to=destination)
        write_json(destination / "source_manifest.json", {
            "schema_version": SCENE_SCHEMA, "scene_id": scene, "dataset": "structured3d",
            "experiment_id": EXPERIMENT_ID, "complete": True,
            "source_cells": [SOURCE_CELL], "teacher_source_key": SOURCE_CELL,
            "single_granularity": True, "labels": None,
            "crop": {"mode": "full_scene", "num_points": count}, "artifacts": artifacts,
            "checks": {"synthetic_artifacts_complete": True},
            "semantics": {key: True for key in (
                "frame_local", "overlap_preserved", "unseen_points_are_unknown",
                "visible_but_unmasked_points_are_unknown", "zero_proposal_frames_contribute_no_supervision")},
            "frames": {"physical": ["0:0", "0:1"], "train": ["0:0"], "heldout": ["0:1"]},
            "counts": {name: {SOURCE_CELL: len(proposals)} for name in (
                "trainable_proposals", "heldout_trainable_proposals")}})
    train, val = folder / "train.txt", folder / "val.txt"
    train.write_text("\n".join(scenes[:12]) + "\n")
    val.write_text(scenes[12] + "\n")
    return source, train, val


def main():
    world = torch.cuda.device_count()
    litept = Path(os.environ.get("LOC3D_LITEPT_ROOT", ROOT / ".deps/LitePT")).resolve()
    if os.environ.get("LOC3D_NATIVE_CHECKS") != "1" or world not in (1, 2):
        raise RuntimeError("This check needs an isolated allocation with one or two CUDA GPUs")
    from loc3d.data.cli import seal_main, fixed_eval_main, code_record_main
    from loc3d.data.partfield_contrastive import negative_policy_name
    from loc3d.runtime.config import load_config
    from loc3d.runtime.records import file_sha256, write_json

    folder = Path(os.environ.get("LOC3D_NATIVE_OUTPUT_DIR", ROOT / "runs/native_sam2_policies_check"))
    folder.mkdir(parents=True, exist_ok=False)
    source, train, val = make_sources(folder)
    audit, code, initial = (folder / name for name in ("audit.json", "code.json", "initial.pt"))
    seal_main(["--source-root", str(source), "--train-split", str(train),
               "--holdout-split", str(val), "--output", str(audit)])
    code_record_main(["--output", str(code), "--repo-root", str(ROOT)])
    subprocess.run([sys.executable, "-m", "loc3d", "prepare", "--action", "backbone-init",
        "--litept-root", str(litept), "--litept-variant", "litept_s_star",
        "--output", str(initial), "--seed", "42", "--grid-size", "0.02", "--input-features", "rgbn6"],
        check=True, cwd=ROOT)
    results = {}
    flag = True
    policy = negative_policy_name(flag)
    arm = folder / policy
    arm.mkdir()
    preset = ROOT / "configs/pretrain/structured3d.yaml"
    fixed = arm / "fixed"
    fixed_eval_main(["--source-root", str(source), "--holdout-split", str(val),
        "--teacher", "sam2", "--grid-size", "0.02", "--pretraining-contract", str(preset),
        "--output", str(fixed)])
    config = load_config(preset, expand_env=False)
    config.update(litept_root=str(litept), source_root=str(source), source_audit=str(audit),
        train_split=str(train), holdout_split=str(val), output_dir=str(arm / "continuous"),
        code_manifest=str(code), fixed_eval_pack=str(fixed), initial_checkpoint=str(initial),
        expected_world_size=world, scenes_per_rank_per_update=12 // world,
        rank_balance_policy="strict_even" if world == 1 else config["rank_balance_policy"],
        epochs=3, warmup_epochs=1, evaluation_epochs="0,1,3", checkpoint_epochs="0,1,3")
    recipe = arm / "recipe.json"
    write_json(recipe, config)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}",
               "--module", "loc3d", "pretrain", "--config", str(recipe)]
    subprocess.run(command, check=True, cwd=ROOT)
    summary = json.loads((arm / "continuous/run_summary.json").read_text())
    assert summary["mechanics_passed"] and all(summary["checks"].values())
    assert summary["allow_shared_proposal_negatives"] is flag
    assert summary["negative_policy"] == policy
    resolved = json.loads((arm / "continuous/resolved_config.json").read_text())
    assert resolved["allow_shared_proposal_negatives"] is flag
    execution = json.loads((arm / "continuous_execution.json").read_text())
    assert execution["allow_shared_proposal_negatives"] is flag
    # Stage a true interruption at epoch one, including required history.
    parent = arm / "parent_at_epoch_0001/checkpoints"
    parent.mkdir(parents=True)
    for epoch in (0, 1):
        name = f"epoch_{epoch:04d}.pt"
        shutil.copy2(arm / "continuous/checkpoints" / name, parent / name)
    checkpoint = parent / "epoch_0001.pt"
    subprocess.run(command + ["--resume", str(checkpoint), "--resume-sha256", file_sha256(checkpoint),
        "--resume-into-fresh-attempt", "--output-dir", str(arm / "recovered")], check=True, cwd=ROOT)
    resumed_summary = json.loads((arm / "recovered/run_summary.json").read_text())
    assert resumed_summary["mechanics_passed"] and all(resumed_summary["checks"].values())
    continuous = torch.load(arm / "continuous/checkpoints/epoch_0003.pt", map_location="cpu", weights_only=False)
    recovered = torch.load(arm / "recovered/checkpoints/epoch_0003.pt", map_location="cpu", weights_only=False)
    for payload in (continuous, recovered):
        assert payload["allow_shared_proposal_negatives"] is flag
        assert payload["negative_policy"] == policy
        assert payload["resumable"] and payload["update"] == 3
        assert len(payload["rank_rng_states"]) == len(payload["rank_coverage_states"]) == world
    # Measure repeated-training variation on the same GPUs, initialization
    # and data before comparing recovery state.
    subprocess.run(command + ["--output-dir", str(arm / "replica")], check=True, cwd=ROOT)
    replica_summary = json.loads((arm / "replica/run_summary.json").read_text())
    assert replica_summary["mechanics_passed"] and all(replica_summary["checks"].values())
    replica = torch.load(arm / "replica/checkpoints/epoch_0003.pt", map_location="cpu", weights_only=False)
    compare_recovery(continuous, recovered)
    compare_recovery(continuous, replica)
    exported = arm / "encoder.safetensors"
    from loc3d.pretraining.export import export_encoder
    export_encoder(arm / "recovered/checkpoints/epoch_0003.pt", litept, exported)
    results[policy] = {"passed": True, "updates": 3,
        "encoder_sha256": file_sha256(exported), "continuous_runtime_checks": len(summary["checks"]),
        "resumed_runtime_checks": len(resumed_summary["checks"]),
        "fixed_evaluation_verified": True, "checkpoint_policy_and_sampler_recovery_verified": True,
        "rng_and_discrete_state_exact": True, "uninterrupted_replication_control_verified": True,
        "stricter_model_tolerance_passed": {kind: stricter_model_comparison(continuous, other)
            for kind, other in (("resume", recovered), ("uninterrupted_replica", replica))},
        "maximum_absolute_difference": {kind: {key: max_tensor_difference(continuous[key], other[key])
            for key in ("model_state_dict", "optimizer_state_dict")}
            for kind, other in (("resume", recovered), ("uninterrupted_replica", replica))}}
    write_json(folder / "progress.json", results)
    print(json.dumps({"policy": policy, "training_evaluation_resume_passed": True}), flush=True)
    write_json(folder / "COMPLETE.json", {"passed": True, "fixture": "synthetic_nested_sam2_masks",
        "world_size": world, "global_batch": 12, "normalization": "sync_batchnorm", "precision": "fp32",
        "verification_scope": "negative policy and exact RNG/sampler/counter recovery",
        "floating_point_recovery_scope": "measured against uninterrupted repetition; GPU tensor identity is not asserted",
        "stricter_model_rtol": 1e-5, "stricter_model_atol": 1e-6,
        "initialization_sha256": file_sha256(initial), "policies": results,
        "production_teacher_export_verified": False, "full_benchmark_verified": False})
    print(json.dumps({"passed": True, "sam2_policies_public_training_evaluation_resume": True}), flush=True)


if __name__ == "__main__":
    main()
