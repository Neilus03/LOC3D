"""Small CPU fixtures for the target transfer protocols."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from loc3d.tasks.mask3d.model import decoder_stage_features
from loc3d.transfer import agile, episodes, indoor, mask
from loc3d.transfer.__main__ import run, schedule
from loc3d.transfer.io import checked_npz
from torch import nn


@pytest.mark.parametrize(
    "dataset,mask_steps,click_steps",
    [("kitti360", 720000, 264000), ("s3dis", 244800, 446600), ("scannetpp", 513600, 941600)],
)
def test_schedules(dataset, mask_steps, click_steps):
    assert schedule(dataset, "mask3d", "frozen")["updates"] == mask_steps
    assert schedule(dataset, "agile3d", "frozen")["updates"] == click_steps
    if dataset == "kitti360":
        with pytest.raises(ValueError):
            schedule(dataset, "agile3d", "joint")
    else:
        assert schedule(dataset, "mask3d", "joint")["normalization"] == "train_scene_calibration"
        assert schedule(dataset, "agile3d", "joint")["normalization"] == "saved"


def test_stage_readout_uses_exact_ancestors_and_preserves_gradients():
    widths = [72, 72, 144, 252, 504]
    features = [torch.randn(n, d, requires_grad=True) for n, d in zip([5, 3, 2, 1, 1], widths)]
    mappings = tuple(map(torch.tensor, [[2, 0, 0, 1, 2], [1, 1, 0], [0, 0], [0]]))
    levels = SimpleNamespace(
        finest_features=features[0], memory_features=features[:0:-1], parent_maps=mappings
    )
    result = decoder_stage_features(levels)
    assert result.shape == (5, 540)
    torch.testing.assert_close(result[:, 144:288], features[2][[0, 1, 1, 1, 0]])
    result.sum().backward()
    assert all(x.grad is not None for x in features[:-1]) and features[-1].grad is None


def fixture():
    # Two overlapping objects and a small object outside the evaluated set.
    xyz = np.stack(
        [np.repeat(np.arange(120, dtype="f"), 2), np.zeros(240, "f"), np.ones(240, "f")], axis=1
    )
    rgb = np.ones_like(xyz) * 255
    normal = np.zeros_like(xyz)
    targets = [
        dict(gt_id=i, class_name="chair", indices=idx)
        for i, idx in enumerate((np.arange(120), np.arange(90, 220), np.arange(220, 230)), 1)
    ]
    return indoor.voxel_targets(xyz, rgb, normal, targets, "cpu")


def test_independent_targets_counts_and_empty_tile_penalty(tmp_path):
    a, objects = fixture()
    matrix = indoor.matrix(a)
    assert [o["points"] for o in objects] == [120, 130]
    assert matrix.shape == (120, 2)
    assert matrix[45].toarray().tolist() == [[2, 2]]
    assert a["ignored_counts"].sum() == 20
    row = dict(scene="scene", objects=objects, **indoor.save_arrays(tmp_path, "a.npz", **a))
    data = episodes.Rooms(tmp_path, [row])
    assert int(data[0][3].sum()) in (60, 65)
    data.epoch = 1
    assert int(data[0][3].sum()) in (60, 65)
    perfect = mask.make_records(
        "A",
        np.where(matrix.T.toarray() > 0, 5.0, -5.0),
        [[5.0, -5.0], [5.0, -5.0]],
        a["counts"],
        a["ignored_counts"],
        matrix,
        objects,
    )
    assert mask.scores([perfect])["metrics"]["AP50"] == pytest.approx(100)
    empty = mask.make_records(
        "B", np.full((1, 120), 9.0), [[9.0, -9.0]], a["counts"], np.zeros(120), matrix[:, :0], []
    )
    assert mask.scores([perfect, empty])["metrics"]["AP50"] < 100
    with pytest.raises(ValueError, match="Changed"):
        checked_npz(tmp_path / "a.npz", "bad")


def test_augmented_collision_preserves_overlap_and_ignores_only_at_loss():
    xyz = torch.tensor([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.10, 0.0, 0.0], [0.20, 0.0, 0.0]])
    kept = torch.tensor([True, True, False, True])
    masks = torch.tensor([[1, 0, 0, 0], [0, 1, 0, 1]], dtype=torch.bool)
    obj = [dict(gt_id=9, points=1), dict(gt_id=18, points=2)]
    pooled = mask.regrid(xyz, masks, kept, obj)
    assert pooled.point_to_segment.tolist() == [0, 0, 1, 2]
    assert pooled.segment_ids.tolist() == [0, 2]
    assert pooled.gt_masks.tolist() == [[True, False], [True, True]]
    pred = {"segment_mask_logits": torch.tensor([[1.0, 2.0, 3.0]])}
    out = mask.restrict_logits({**pred, "aux_outputs": [pred]}, pooled.segment_ids)
    assert out["aux_outputs"][0]["segment_mask_logits"].tolist() == [[1.0, 3.0]]


class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(6)
        self.shuffle_orders = True

    def forward(self, points, features):
        assert not self.training and not self.shuffle_orders
        return self.bn(features)


def test_train_scene_recalibration_is_unweighted_and_does_not_change_parameters(tmp_path):
    model = nn.Module()
    model.backbone = Backbone()
    rows = [
        indoor.save_arrays(
            tmp_path, f"{i}.npz", xyz=np.zeros((n, 3), "f"), features=np.full((n, 6), float(i), "f")
        )
        for i, n in enumerate((5, 50))
    ]
    mask.recalibrate(model, tmp_path, rows, "cpu")
    bn = model.backbone.bn
    assert not bn.training and bn.momentum == 0.1 and model.backbone.shuffle_orders
    with mask.evaluation_mode(model):
        assert not model.backbone.shuffle_orders and not bn.training
    assert model.backbone.shuffle_orders and bn.num_batches_tracked.item() == 2
    torch.testing.assert_close(bn.running_mean, torch.full((6,), 0.5))
    torch.testing.assert_close(bn.weight, torch.ones(6))


def test_single_object_eval_on_original_points_and_capped_failures():
    a = dict(
        coord=np.array([[1e8, 0, 0], [1e8 + 0.155, 0, 0], [1e8 + 0.16, 0, 0]], dtype="d"),
        color=np.zeros((3, 3)),
        normal=np.ones((3, 3)),
    )
    geom = episodes.geometry(a)
    assert len(geom["grid"]) == 2
    unrepresented, _ = agile.evaluate_case(None, np.array([0, 0, 1]), geom, {}, "cpu")
    assert unrepresented["unrepresentable"]
    good = dict(iou=[0.0] + [0.8] * 10 + [1.0] * 10, unrepresentable=False)
    result = agile.scores([unrepresented, good])
    assert result["metrics"]["IoU@5"] == pytest.approx(40)
    assert result["metrics"]["NoC@80"] == 10.5 and result["metrics"]["NoC@90"] == 15.5


def test_bounded_distances_and_degenerate_first_click():
    torch.manual_seed(122)
    xyz = torch.randn(4160, 3)
    region = torch.arange(len(xyz)) % 2 == 0
    expected = torch.cdist(xyz[~region], xyz[region]).min(0).values
    torch.testing.assert_close(agile.bounded_distances(xyz, region), expected, atol=2e-5, rtol=1e-4)
    labels = torch.ones(5, dtype=torch.long)
    controls = agile.components(outdoor=True)
    click, *_ = controls["get_simulated_clicks"](labels * 0, labels, xyz[:5], 0, True)
    assert click == {"1": [0]}


@pytest.mark.parametrize("dataset,expected", [("s3dis", "dense"), ("scannetpp", "blocked_4096")])
def test_zero_shot_plan(dataset, expected, capsys):
    args = SimpleNamespace(
        task="agile3d", dataset=dataset, mode="frozen", from_scannet="model.pth", plan=True
    )
    run(args)
    recipe = json.loads(capsys.readouterr().out)
    assert recipe["source"] == "scannet" and recipe["click_distance"] == expected
    assert recipe["epochs"] == recipe["steps_per_epoch"] == recipe["updates"] == 0


@pytest.mark.parametrize("model,count", [(None, 1914), ("segment3d", 1882), ("utonia", 0)])
def test_original_scannetpp_plan(model, count, capsys):
    args = SimpleNamespace(
        task="agile3d", dataset="scannetpp", mode="frozen", from_scannet="model.pth",
        comparison=model, plan=True, original_scannetpp_distances=True,
    )
    run(args)
    recipe = json.loads(capsys.readouterr().out)
    assert recipe.get("dense_episodes", 0) == count
    assert recipe["click_distance"] == ("dense_then_blocked_4096" if count else "blocked_4096")
    args.dataset = "s3dis"
    with pytest.raises(ValueError, match="original-scannetpp-distances"):
        run(args)


def test_original_scannetpp_switch(tmp_path, monkeypatch):
    asset = indoor.save_arrays(
        tmp_path, "one.npz", coord=np.eye(3, dtype="f"), color=np.zeros((3, 3), "f"),
        normal=np.ones((3, 3), "f"), indices=np.arange(3), offsets=np.arange(4),
    )
    rows = [dict(scene="a", object_id=str(i), column=i, **asset) for i in range(3)]
    with pytest.raises(ValueError, match="episode order"):
        agile.check_scannetpp_order(rows)

    class Background(nn.Module):
        def encode_batch(self, grid, xyz, features, offsets):
            return [features], [xyz]

        def decode(self, tokens, xyz, clicks, times):
            return {"pred_masks": torch.zeros(len(tokens), 2)}

    # A single positive point is corrected with the first click of each episode.
    modes = []
    cdist = torch.cdist

    def observe(a, b, **kwargs):
        modes.append(kwargs.get("compute_mode"))
        return cdist(a, b, **kwargs)

    monkeypatch.setattr(torch, "cdist", observe)
    result, records = agile.evaluate(
        tmp_path, rows, Background(), "scannetpp", "cpu", from_scannet=True, dense_episodes=2
    )
    assert result["objects"] == 3
    assert all(row["iou"] == [0.0] + [1.0] * 20 for row in records)
    assert modes == [None, None, "donot_use_mm_for_euclid_dist"]
    with pytest.raises(ValueError, match="Mixed distances"):
        agile.evaluate(tmp_path, rows, Background(), "s3dis", "cpu", dense_episodes=2)


def test_zero_shot_click_distances(monkeypatch):
    # A few targets and a long complement keep the test small while exercising
    # the final short block of both the supervised and zero-shot reductions.
    cdist = torch.cdist
    calls = []

    def observe(a, b, **kwargs):
        calls.append((len(a), len(b), kwargs.get("compute_mode")))
        return cdist(a, b, **kwargs)

    monkeypatch.setattr(torch, "cdist", observe)
    xyz = torch.randn(4103, 3, generator=torch.Generator().manual_seed(3))
    labels = torch.zeros(len(xyz), dtype=torch.long)
    labels[:4] = 1
    mm = "use_mm_for_euclid_dist"
    for method, sizes in [
        (None, [(2048, 4, mm), (2048, 4, mm), (3, 4, mm)]),
        ("s3dis", [(4099, 4, None)]),
        ("scannetpp", [(4096, 4, mm), (3, 4, mm)]),
    ]:
        calls.clear()
        clicks = agile.components(zero_shot=method)["get_simulated_clicks"]
        got = clicks(torch.zeros_like(labels), labels, xyz, 0, training=False)[0]
        assert calls == sizes
        assert got == {"1": [int(cdist(xyz[4:], xyz[:4]).min(0).values.argmax())]}

    calls.clear()
    clicks(torch.zeros_like(labels[:10]), labels[:10], xyz[:10], 0, training=False)
    assert calls == [(6, 4, "donot_use_mm_for_euclid_dist")]


def test_indoor_initialization_preserves_constructor_weights():
    from loc3d.tasks.mask3d.initialization import load_decoder_template

    model = SimpleNamespace(decoder_state_hash=lambda: "constructor")
    report = load_decoder_template(model, None, paired=False)
    assert report["decoder_state_sha256"] == "constructor"
    with pytest.raises(ValueError, match="decoder template"):
        load_decoder_template(model, "unexpected.pt", paired=False)


def test_s3dis_crop_uses_separate_coordinate_precisions(tmp_path, monkeypatch):
    from plyfile import PlyData, PlyElement

    dtype = [(k, "f8") for k in "xyz"] + [(k, "u1") for k in "RGB"] + [("label", "i1")]
    vertices = np.zeros(2, dtype=dtype)
    vertices["label"][1] = 1
    vertices["x"] = [1.00000001, 1.00000002]
    path = tmp_path / "crop.ply"
    PlyData([PlyElement.describe(vertices, "vertex")]).write(str(path))
    monkeypatch.setattr(indoor, "crop_normals", lambda xyz: xyz)
    data = indoor.s3dis_crop(path)
    assert data["coord"].dtype == np.float64
    assert np.array_equal(data["coord"][:, 0], vertices["x"])
    assert data["normal"].dtype == np.float32
    assert np.array_equal(data["normal"], data["coord"].astype(np.float32))
