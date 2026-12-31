"""Coverage ablation: preserve positives; admit only fully visible negatives."""

import pytest
import torch
from loc3d.data.contrastive_sampler_v2 import (
    FrameProposalCatalog,
    sample_multigranular_frame_group_plan,
)
from loc3d.data.partfield_contrastive import sample_safe_overlapping_proposal_triplets
from loc3d.losses.litept_hierarchy_supervision import build_token_pure_dec0_contrastive_batch
from loc3d.training.adaptation import (
    _triplet_batch_from_record,
    _triplet_batch_record,
    sampling_config_for_profile,
)
from loc3d.training.sampling_ablation import negative_budget


@pytest.mark.parametrize("update", [1, 6105, 6106, 12210])
def test_negative_budget_matches_full(update):
    assert negative_budget("allow_uncovered_negatives", update=update) == negative_budget(
        "full", update=update
    )


def test_positive_queue_pairs_and_coverage_stay_at_reference():
    points = torch.zeros(11, 3)
    points[:, 0] = torch.arange(11) * 0.05
    catalog = FrameProposalCatalog(
        "2d/sam2",
        "frame",
        torch.arange(8),
        torch.tensor([0, 4, 12]),
        torch.tensor([0, 1, 2, 3, *range(8)]),
    )
    kwargs = dict(
        scene_id="nested",
        epoch=0,
        seed=42,
        points=points,
        frames_by_cell={"2d/sam2": (catalog,)},
        cells=("2d/sam2",),
        total_proposal_quota=2,
        positive_pairs_per_proposal=6,
        num_uniform_negatives=1,
        num_spatial_hard_negatives=1,
        spatial_candidate_pool=4,
        num_feature_hard_negatives=2,
        feature_candidate_pool=4,
        allow_shared_proposal_negatives=True,
        require_hierarchy_routes=False,
        grid_size=0.02,
    )
    full = sample_multigranular_frame_group_plan(**kwargs, require_negative_proposal_membership=True)
    new = sample_multigranular_frame_group_plan(
        **kwargs,
        require_negative_proposal_membership=False,
        preselection_require_negative_proposal_membership=True,
        negative_visible_indices_by_frame={"frame": torch.arange(10)},
    )
    assert full.groups[0].selected_proposal_indices == new.groups[0].selected_proposal_indices == (0,)
    assert full.coverage_by_cell == new.coverage_by_cell
    a, b = full.groups[0].batch, new.groups[0].batch
    assert a.token_positive_pair_digest == b.token_positive_pair_digest
    assert torch.equal(a.token_positive_pair_indices, b.token_positive_pair_indices)
    assert not b.require_negative_proposal_membership
    assert not b.deferred_token_loss.require_negative_proposal_membership
    token_batch, _ = build_token_pure_dec0_contrastive_batch(b, torch.arange(11), points)
    assert token_batch is not None
    sampled = torch.cat((token_batch.negative_indices, token_batch.feature_candidate_indices), dim=1)
    assert torch.isin(sampled, torch.arange(4, 10)).all()
    assert torch.isin(sampled, torch.tensor([8, 9])).any()


def test_mixed_positive_and_partly_invisible_tokens_still_excluded():
    points = torch.zeros(14, 3)
    points[:, 0] = torch.arange(14) * 0.05
    batch, _ = sample_safe_overlapping_proposal_triplets(
        num_scene_points=14,
        visible_indices=torch.arange(12),
        proposal_offsets=torch.tensor([0, 4, 8]),
        proposal_point_indices=torch.arange(8),
        selected_proposal_indices=torch.tensor([0]),
        points=points,
        positive_pairs_per_proposal=6,
        num_uniform_negatives=1,
        num_spatial_hard_negatives=1,
        spatial_candidate_pool=4,
        num_feature_hard_negatives=2,
        feature_candidate_pool=4,
        require_negative_proposal_membership=False,
        allow_shared_proposal_negatives=True,
        defer_token_loss=True,
        generator=torch.Generator().manual_seed(42),
    )
    # Token 1 mixes positive/negative; token 9 mixes visible/invisible.
    mapping = torch.tensor([0, 1, 2, 3, 1, 4, 5, 6, 7, 8, 9, 10, 9, 11])
    rebuilt, _ = build_token_pure_dec0_contrastive_batch(batch, mapping, points[:12])
    assert rebuilt is not None
    for sampled in (rebuilt.negative_indices, rebuilt.feature_candidate_indices):
        assert torch.isin(sampled, torch.tensor([4, 5, 6, 7, 8, 10])).all()
        assert torch.isin(sampled, torch.tensor([7, 8, 10])).any()
    assert torch.isin(rebuilt.positive_pairs, torch.tensor([0, 2, 3])).all()
    record = _triplet_batch_record(batch)
    kwargs = dict(
        device=torch.device("cpu"),
        include_feature_hard=True,
        sampling=sampling_config_for_profile("pf_hnm_512_v1"),
        num_scene_points=14,
    )
    assert record["require_negative_proposal_membership"] is False
    assert record["deferred_token_loss"]["require_negative_proposal_membership"] is False
    # The common fixed evaluation retains its original strict policy.
    record["token_pure_fixed_pack"] = True
    with pytest.raises(ValueError, match="known relation members"):
        _triplet_batch_from_record(record, **kwargs)


def test_loader_keeps_reference_catalog_and_retains_separate_camera_visibility(tmp_path, monkeypatch):
    import numpy as np
    from loc3d.data.sam2_source import sam2_scene_for_visit
    from loc3d.training.adaptation import (
        STRUCTURED3D_COORDINATE_NORMALIZATION_POLICY,
        load_scene_source,
    )
    from loc3d.training.sampling_ablation import uncovered_negative_visibility
    from test_sam2_pretraining import _pack

    monkeypatch.setattr("loc3d.data.sam2_source.maximum_points_for_policy", lambda policy: 4)
    scene = load_scene_source(
        _pack(tmp_path),
        load_camera_visibility=True,
        coordinate_normalization_policy=STRUCTURED3D_COORDINATE_NORMALIZATION_POLICY,
    )
    frame = scene.raw_frames[0]
    assert np.array_equal(frame.visible_indices, np.arange(8))
    assert np.array_equal(frame.camera_visible_indices, np.arange(12))
    # Camera visibility follows the same geometry-only fragment mapping.
    for epoch in range(3):
        fragment = sam2_scene_for_visit(scene, epoch=epoch, global_seed=42)
        assert len(fragment.points) <= 4
        for frame in fragment.raw_frames:
            assert np.array_equal(frame.camera_visible_indices, np.arange(len(fragment.points)))
            assert np.isin(frame.visible_indices, frame.camera_visible_indices).all()
        support = uncovered_negative_visibility(fragment, device=torch.device("cpu"))
        assert all(torch.equal(value, torch.arange(len(fragment.points))) for value in support.values())


def test_negative_camera_override_cannot_drop_reference_support():
    points = torch.zeros(8, 3)
    points[:, 0] = torch.arange(8) * 0.05
    catalog = FrameProposalCatalog(
        "2d/sam2", "frame", torch.arange(8), torch.tensor([0, 4, 8]), torch.arange(8)
    )
    with pytest.raises(ValueError, match="contain reference support"):
        sample_multigranular_frame_group_plan(
            scene_id="toy",
            epoch=0,
            seed=42,
            points=points,
            frames_by_cell={"2d/sam2": (catalog,)},
            cells=("2d/sam2",),
            total_proposal_quota=1,
            require_hierarchy_routes=False,
            require_negative_proposal_membership=False,
            preselection_require_negative_proposal_membership=True,
            allow_shared_proposal_negatives=True,
            negative_visible_indices_by_frame={"frame": torch.arange(7)},
        )
