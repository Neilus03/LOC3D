"""Contract tests for the published train/validation split and encoder export."""
from __future__ import annotations

import json

import pytest

from loc3d.data.structured3d_check import reference_splits, verify
from loc3d.runtime.config import load_config, preset
from loc3d.training.logical_batch_schedule import LogicalBatchSchedule


def test_reference_membership_and_optimization_schedule():
    reference = json.loads(preset("datasets/structured3d.json").read_text())
    rows = reference_splits(reference)
    assert [len(rows[k]) for k in ["train", "val", "fixed_eval"]] == [2930, 326, 322]
    recipe = load_config(preset("pretrain/structured3d.yaml"), expand_env=False)
    assert recipe["allow_shared_proposal_negatives"] is True
    assert recipe["sam2_maximum_raw_points"] == reference["training_point_limit"] == 100000
    assert recipe["expected_world_size"] == 2
    assert recipe["checkpoint_epochs"] == recipe["evaluation_epochs"]
    epochs = tuple(map(int, recipe["evaluation_epochs"].split(",")))
    schedule = LogicalBatchSchedule(len(rows["train"]) // 2, recipe["scenes_per_rank_per_update"],
                                    recipe["epochs"], epochs[1:])
    assert schedule.total_updates == 36630
    assert schedule.update_at_epoch(recipe["warmup_epochs"], allow_partial=True) == 4151
    assert schedule.update_at_epoch(25) + 1 == 6106


def test_crosscheck_rejects_changed_teacher_or_panel():
    reference = json.loads(preset("datasets/structured3d.json").read_text())
    names = reference_splits(reference)
    rows = [dict(scene_id=scene, point_count=0, train_frames=0, physical_frames=0, trainable_proposals=0,
                 teacher={"official_repository_commit": reference["teacher_commit"]},
                 manifest_sha256=scene) for scene in names["all"]]
    rows[names["all"].index(names["train"][0])].update(
        physical_frames=78009, train_frames=61558, trainable_proposals=2915540, point_count=2006971802)
    dataset = dict(scenes=rows, complete=True, cache_hashes_verified=True,
                   teacher_checkpoint_sha256=reference["teacher_sha256"],
                   automatic_mask_generator=reference["teacher_settings"])
    audit = dict(passed=True, artifact_hashes_verified=True, scenes=rows, source_cells=["2d/sam2"],
                 splits={"optimization": reference["splits"]["train"], "validation": reference["splits"]["val"]})
    fixed = dict(seed=42, allow_shared_proposal_negatives=True, sam2_maximum_raw_points=500000,
                 source_cells=["2d/sam2"], sampling_profile="pf_hnm_512_v1",
                 scenes=[dict(scene_id=name, source_manifest_sha256=name) for name in names["fixed_eval"]])
    assert verify(dataset, audit, fixed)["passed"]
    fixed["scenes"].reverse()
    dataset["automatic_mask_generator"]["points_per_side"] = 16
    checks = verify(dataset, audit, fixed)["checks"]
    assert not checks["teacher"] and not checks["fixed_panel"]


def test_encoder_export_checks_values_dtypes_and_missing_buffers():
    import torch
    from loc3d.pretraining.export import encoder_state

    state = {f"model.norm{i}.num_batches_tracked": torch.tensor(i) for i in range(302)}
    full = {"backbone." + k: t.clone() for k, t in state.items()}
    full["projector.weight"] = torch.ones(1)
    payload = {"model_state_dict": full, "backbone_state_dict": state}
    assert encoder_state(payload, state).keys() == state.keys()
    name = "backbone.model.norm0.num_batches_tracked"
    full[name] = torch.tensor(1)
    with pytest.raises(ValueError, match="tensor mismatch"):
        encoder_state(payload, state)
    full[name] = torch.tensor(0.0)
    with pytest.raises(ValueError, match="tensor mismatch"):
        encoder_state(payload, state)
    del full[name]
    with pytest.raises(ValueError, match="backbone keys"):
        encoder_state(payload, state)


def test_geometry_uses_raw_depth_cross_products_and_first_rgb_sample(tmp_path):
    import numpy as np
    from loc3d.source.datasets.structured3d.prepare import prepare_structured3d_scene, depth_normals

    # In the local camera image plane, down cross right points toward -Z.
    world = np.array([[[0, 0, 1], [1, 0, 1]], [[0, 1, 1], [1, 1, 1]]], dtype=np.float32)
    np.testing.assert_array_equal(depth_normals(world), [[(0, 0, -1), (0, 0, 1)], [(0, 0, 1), (0, 0, 1)]])

    class Reader:
        names_mapper = {
            f"Structured3D/scene_00000/2D_rendering/room/perspective/full/{i}/{name}"
            for i in range(2) for name in ("camera_pose.txt", "depth.png", "rgb_rawlight.png")
        }

        def listdir(self, path):
            return ["room"] if path.endswith("2D_rendering") else ["0", "1"]

        def read_camera(self, _):
            return np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32), np.full(2, np.pi / 4, np.float32)

        def read_depth(self, _):
            return np.array([[1000, 1000], [1000, 0]], dtype=np.uint16)

        def read_color(self, path):
            return np.full((2, 2, 3), 128 if "/0/" in path else 255, dtype=np.uint8)

    prepare_structured3d_scene("scene_00000", tmp_path, Reader())
    scene = tmp_path / "scene_00000"
    xyz, rgb, normals = (np.load(scene / f"{key}.npy") for key in ("points", "colors", "normals"))
    assert xyz.dtype == rgb.dtype == normals.dtype == np.float32
    assert xyz.shape == normals.shape == (3, 3)
    np.testing.assert_array_equal(rgb, np.full((3, 3), 128 / 255, dtype=np.float32))
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0, atol=1e-6)


def test_structured3d_camera_rounding_and_other_resolutions():
    import numpy as np
    from loc3d.source.datasets.structured3d.reader import focal_lengths

    fov = np.array([0.698132, 0.440992], dtype=np.float32)
    geometry = focal_lengths(720, 1280, fov)
    projection = focal_lengths(720, 1280, fov, projection=True)
    np.testing.assert_array_equal(geometry, np.array([762.72186, 762.72327], dtype=np.float32))
    np.testing.assert_array_equal(projection, np.array([762.7219, 762.7232], dtype=np.float32))
    np.testing.assert_array_equal(focal_lengths(360, 640, fov), np.array([320, 180], np.float32) / np.tan(fov))
    with pytest.raises(ValueError, match="field of view"):
        focal_lengths(720, 1280, [0.0, 0.4])
