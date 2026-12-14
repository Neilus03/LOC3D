"""Select fixed validation scenes and replay LOC3D sampling on CPU."""

from __future__ import annotations

import json

from loc3d.data.sam2_source import SOURCE_CELL
from loc3d.runtime.records import write_json
from loc3d.training.sam2_sampling import sampling_visit_for_scene


def admit_sam2_holdout(scenes, *, sampling, seed, grid_size, report_path,
                       allow_shared_proposal_negatives=False):
    """Record inadmissible scenes, never relax token purity or safe negatives."""
    import torch
    from loc3d.training.adaptation import _token_pure_fixed_holdout_plan

    admitted, plans, rows = [], {}, []
    for scene in scenes:
        try:
            plan = _token_pure_fixed_holdout_plan(
                scene=scene, points=torch.from_numpy(scene.points), device=torch.device("cpu"),
                sampling=sampling, seed=seed, cells=(SOURCE_CELL,), grid_size=grid_size,
                allow_shared_proposal_negatives=allow_shared_proposal_negatives,
            )
        except ValueError as error:
            # Only documented data-quality exhaustion is an admissible
            # exclusion. Corrupt caches/relations and programming errors stop.
            message = str(error)
            if "V2 fixed-eval catalog lacks a granularity" not in message and "V2 fixed-eval queue exhausted" not in message:
                raise
            rows.append({"scene_id": scene.scene_id, "manifest_sha256": scene.manifest_sha256,
                         "fragment_id": scene.crop_id, "admitted": False, "reason": message})
            continue
        admitted.append(scene)
        plans[scene.scene_id] = plan
        rows.append({"scene_id": scene.scene_id, "manifest_sha256": scene.manifest_sha256,
                     "fragment_id": scene.crop_id, "admitted": True})
    if not admitted:
        raise RuntimeError("No relation-safe SAM2 validation scenes; pretraining is not ready")
    report = {"schema_version": "loc3d_structured3d_sam2_fixed_eval_admission/v1", "passed": True,
              "requested_scene_count": len(scenes), "admitted_scene_count": len(admitted),
              "excluded_scene_count": len(scenes) - len(admitted), "source_cells": [SOURCE_CELL],
              "policy": "fixed_epoch0_geometry_fragment_unknown_safe_token_pure",
              "downstream_transfer_evidence": False, "scenes": rows}
    if allow_shared_proposal_negatives:
        report["allow_shared_proposal_negatives"] = True
    if report_path.exists() and json.loads(report_path.read_text()) != report:
        raise RuntimeError("Frozen SAM2 validation admission changed")
    write_json(report_path, report)
    return admitted, plans


def sample_cpu_training_visit(scene, *, epoch: int, coverage_states: dict,
                              allow_shared_proposal_negatives=False):
    """The production augmentation/quota/admission path, without a GPU model."""
    import torch
    from loc3d.data.contrastive_sampler_v2 import FrameProposalCatalog, sample_multigranular_frame_group_plan
    from loc3d.training.adaptation import build_scene_visit_input

    visit = build_scene_visit_input(scene=scene, epoch=epoch, global_seed=42, input_features="rgbn6",
                                   augmentation_profile="mask3d_scannet_rgbn6_fullscene_v1",
                                   color_mean=(0, 0, 0), color_std=(1, 1, 1))
    catalogs = tuple(FrameProposalCatalog(SOURCE_CELL, frame.physical_frame_id,
                                          torch.from_numpy(frame.visible_indices),
                                          torch.from_numpy(frame.proposal_offsets),
                                          torch.from_numpy(frame.proposal_point_indices))
                     for frame in scene.frames("sam2", "train"))
    sampling_visit = sampling_visit_for_scene(scene, global_epoch=epoch, seed=42,
                                              cells=(SOURCE_CELL,), saved_states=coverage_states)
    plan = sample_multigranular_frame_group_plan(
        scene_id=scene.scene_id, epoch=sampling_visit.epoch, seed=42, points=torch.from_numpy(visit.points),
        frames_by_cell={SOURCE_CELL: catalogs}, cells=(SOURCE_CELL,), total_proposal_quota=16,
        positive_pairs_per_proposal=64, num_uniform_negatives=256, num_spatial_hard_negatives=128,
        spatial_candidate_pool=1024, num_feature_hard_negatives=0, feature_candidate_pool=1024,
        require_negative_proposal_membership=True, require_hierarchy_routes=False, grid_size=0.02,
        allow_shared_proposal_negatives=allow_shared_proposal_negatives,
        operation=sampling_visit.operation, coverage_states=sampling_visit.states_by_cell,
    )
    for cell, record in plan.state_after_by_cell().items():
        coverage_states[sampling_visit.keys_by_cell[cell]] = record
    return plan, sampling_visit
