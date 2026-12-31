"""The projection and loss ablations change separate parts of optimization."""

from types import SimpleNamespace

import pytest
import torch
from loc3d.data.partfield_contrastive import ContrastiveTripletBatch
from loc3d.losses.partfield_contrastive_loss import PartFieldContrastiveCriterion
from loc3d.training.sampling_ablation import configure_objective, negative_budget
from torch.nn import functional as F


def test_raw_logit_control_still_mines_by_cosine():
    features = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [2.0, 1.0], [100.0, 100.0], [0.0, 1.0]], requires_grad=True
    )
    batch = ContrastiveTripletBatch(
        positive_pairs=torch.tensor([[0, 1]]),
        negative_indices=torch.tensor([[4]]),
        proposal_labels=torch.tensor([0]),
        feature_candidate_indices=torch.tensor([[2, 3]]),
        num_feature_hard_negatives=1,
    )
    criterion = PartFieldContrastiveCriterion(symmetric_feature_hard_mining=True)
    original = criterion(features, batch)["loss_total"]
    torch.testing.assert_close(original, criterion(2 * features, batch)["loss_total"])
    configure_objective(SimpleNamespace(criterion=criterion), "no_loss_normalization")
    result = criterion(features, batch)
    # Candidate 2 has the higher cosine, candidate 3 has the higher dot product.
    expected = F.cross_entropy(
        torch.tensor([[1.0, 0.0, 2.0]]) / criterion.temperature, torch.tensor([0])
    )
    torch.testing.assert_close(result["loss_total"], expected)
    assert not torch.allclose(result["loss_total"], criterion(2 * features, batch)["loss_total"])
    assert result["positive_cosine_mean"] == pytest.approx(1.0)
    result["loss_total"].backward()
    assert torch.isfinite(features.grad).all() and features.grad.norm() > 0


@pytest.mark.parametrize("variant", ["no_projection", "no_loss_normalization", "full"])
def test_head_removed_before_optimizer(variant, tmp_path, monkeypatch):
    from loc3d.training import adaptation
    from test_single_granularity_pretraining import _CPUBackbone, _plan, _scene

    monkeypatch.setattr("loc3d.pretraining.model.LitePTBackbone", _CPUBackbone)
    model = adaptation.LitePTContrastiveModel(
        litept_root=tmp_path, token_pure_dec0=True, token_pure_cells=("2d/g05",), grid_size=0.05
    )
    configure_objective(model, variant)
    scene = _scene("g05")
    points, features = torch.from_numpy(scene.points), torch.from_numpy(scene.features)
    groups, names = adaptation.optimizer_parameter_groups(
        model, backbone_lr=1e-4, head_lr=0.003, weight_decay=0.05
    )
    assert ("head/decay" in names) == (variant != "no_projection")
    assert "criterion.log_temperature" in names["head/no_decay"]
    assert model.criterion.normalize_loss_features == (variant != "no_loss_normalization")
    opt = torch.optim.AdamW(groups)
    _, _, projected, _ = model.encode_with_multiscale(points, features, token_space=True)
    assert projected.shape[1] == (72 if variant == "no_projection" else 128)
    result = model(points, features, frame_groups=_plan(scene).groups)
    result["loss_total"].backward()
    grad = model.backbone.projection.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    opt.step()
    assert negative_budget(variant, update=6109, activation_update=6110).feature == 0
    assert negative_budget(variant, update=6110, activation_update=6110).feature == 128


def test_four_rank_schedule_and_preview(capsys):
    import json

    from loc3d.pretraining.cli import main
    from loc3d.training.logical_batch_schedule import LogicalBatchSchedule
    from loc3d.training.sam2_rank_balance import ROTATING, partition_scene_ids

    main(
        [
            "--show-config",
            "--ablation-variant",
            "no_loss_normalization",
            "--expected-world-size",
            "4",
            "--scenes-per-rank-per-update",
            "3",
            "--pause-after-update",
            "12218",
            "--ablation-activation-update",
            "6110",
        ]
    )
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["ablation_variant"] == "no_loss_normalization"
    _, count = partition_scene_ids(
        list(range(2930)), rank=3, world_size=cfg["expected_world_size"], policy=ROTATING
    )
    steps = LogicalBatchSchedule(
        count, cfg["scenes_per_rank_per_update"], cfg["epochs"], tuple(range(25, 151, 25))
    )
    assert (steps.update_at_epoch(25) + 1, steps.update_at_epoch(50)) == (
        cfg["ablation_activation_update"],
        cfg["pause_after_update"],
    )
    assert steps.total_updates == 36654
