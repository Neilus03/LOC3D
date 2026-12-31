"""Checks for Table 13 without protected scans or pretrained weights."""

import numpy as np
import torch
from loc3d.probes.semantic import crops, encoder, pointwise, readout
from loc3d.probes.semantic.extract import masks, pool


def test_original_vertex_pooling_and_parent_composition():
    idx = torch.tensor([1, 0, 1, 1])
    stages = {
        i: (torch.arange(2)[:, None].expand(-1, w).float() + i * 10, torch.tensor([1, 0]))
        for i, w in enumerate(encoder.WIDTHS)
    }
    features = encoder.gather(stages, idx)
    assert features.shape == (4, 1008)
    assert features[:, 36].tolist() == [10, 11, 10, 10]
    descriptor = pool(features, np.array([[True, True, True, True]]))
    assert descriptor.shape == (1, 2016)
    assert (descriptor[0, 0], descriptor[0, 1008]) == (0.75, 1)


def test_object_threshold_and_training_labels():
    truth = np.repeat([1, 2, 3, 4], [100, 100, 99, 1])
    ids, gt, cls = readout.ground_truth(truth, {1: 0, 2: 2, 3: 3, 4: 4})
    assert ids.tolist() == [2] and cls.tolist() == [2]
    logits = np.full((5, len(truth)), -1.0)
    logits[:2, :200] = 1
    logits[2, :99] = 1
    logits[3, :100] = 1
    logits[4, 100:200] = 1
    queries, pred, quality = readout.predictions(
        logits, np.array([[2, 1], [2, 1], [2, 1], [2, 1], [1, 2]])
    )
    assert queries.tolist() == [0, 1, 3] and np.all(quality > 0)
    # Both predictions at IoU exactly .5 supply training examples.
    assert readout.assign(pred, gt, cls).tolist() == [2, 2, -1]
    assert readout.holdout("scene0001_00") == readout.holdout("scene0001_03")
    record = dict(pred_masks=np.packbits(pred, axis=1, bitorder="little"), xyz=np.zeros((len(truth), 3)))
    np.testing.assert_array_equal(pred, masks(record, "pred"))


def test_ownership_and_global_confusion():
    base = np.array([0, 0, 0, 1])
    mask = np.array([[1, 1, 0, 0], [0, 1, 1, 0]], bool)
    assert readout.compose(base, mask, [5, 7], [0.5, 0.5]).tolist() == [5, 5, 7, 1]
    out = readout.compose(base, mask, [5, 7], [0.49, 0.5])
    assert out.tolist() == [5, 7, 7, 1]
    assert base.tolist() == [0, 0, 0, 1]
    matrix = readout.confusion(np.array([5, -1, 7, 1]), out)
    assert matrix.sum() == 3 and readout.miou(matrix) == 15.0


def test_projection_and_deterministic_prompts():
    xyz = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [1.0, 1.0, 1.0], [0.0, 0.0, -1.0]])
    ids, xy = crops.visible_projection(xyz, np.eye(4), np.eye(3), np.ones((2, 2)))
    assert ids.tolist() == [0, 2] and xy.tolist() == [[0, 0], [1, 1]]
    pixels = np.arange(36).reshape(18, 2)
    prompts = crops.prompts("s", "query_004", 7, pixels)
    assert prompts.shape == (10, 5, 2)
    np.testing.assert_array_equal(prompts, crops.prompts("s", "query_004", 7, pixels))
    assert len(crops.expanded_boxes(np.ones((50, 50), bool))) == 3


def test_thirteen_views_and_zero_range_contrast(monkeypatch):
    class Ops:
        def __getattr__(self, key):
            return lambda **values: (key, values)

    views = list(pointwise.views(Ops()))
    assert len(views) == 13 and views[-1] == [("RandomFlip", {"p": 1})]
    monkeypatch.setattr(np.random, "rand", lambda: 0.1)
    values = np.array([[1, 2, 3], [1, 2, 4]], dtype="f")
    assert np.isfinite(pointwise.contrast({"color": values})["color"]).all()
