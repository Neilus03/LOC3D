"""Predicted-mask supervision, fixed affine classifiers and full-scene mIoU."""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
from scipy.special import expit

from loc3d.evaluation.linear_instance_classifier import CLASS_IDS, MIN_VERTICES, probabilities


def predictions(mask_logits, objects):
    """Use the raw object-argmax queries. Keep duplicates in original query order."""
    binary = mask_logits > 0
    ids = np.flatnonzero((objects.argmax(1) == 0) & (binary.sum(1) >= MIN_VERTICES))
    masks = binary[ids]
    obj = objects[ids].astype(np.float64)
    obj = np.exp(obj - obj.max(1, keepdims=True))
    quality = (expit(mask_logits[ids]).astype(np.float64) * masks).sum(1) / (masks.sum(1) + 1e-6)
    return ids, masks, obj[:, 0] / obj.sum(1) * quality


def ground_truth(instances, classes):
    """Positive instance IDs in the Mask3D target cache, with contiguous ScanNet20 IDs."""
    ids, sizes = np.unique(instances, return_counts=True)
    keep = [
        int(i) for i, n in zip(ids, sizes) if i > 0 and n >= MIN_VERTICES and 2 <= classes[int(i)] < 20
    ]
    masks = np.asarray([instances == i for i in keep], bool).reshape(len(keep), len(instances))
    return np.asarray(keep, np.int64), masks, np.asarray([classes[i] for i in keep], np.int64)


def assign(predictions, targets, classes):
    """Independently match each training prediction, including ties at 0.5 IoU."""
    result = np.full(len(predictions), -1, np.int64)
    if not len(targets):
        return result
    sizes = targets.sum(1)
    for i, mask in enumerate(predictions):
        intersection = np.array([np.count_nonzero(m & mask) for m in targets])
        iou = intersection / np.maximum(mask.sum() + sizes - intersection, 1)
        j = iou.argmax()
        if iou[j] >= 0.5:
            result[i] = classes[j]
    return result


def holdout(scene):
    """Group rescans of the same room into the same training fold."""
    name = scene.split("_")[0]
    return int(hashlib.sha256(f"20261016:{name}".encode()).hexdigest()[:8], 16) % 5 == 0


def fit(x, y, hold, with_clip):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    x = np.asarray(x, np.float64)
    classes = np.arange(2, len(CLASS_IDS) + 2)
    if not all(np.array_equal(np.unique(y[subset]), classes) for subset in [hold, ~hold]):
        raise ValueError("Expected all 18 object classes in both training folds")

    def train(features, labels, c):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            return LogisticRegression(
                C=c, solver="lbfgs", max_iter=20000, tol=1e-6, random_state=42
            ).fit(features, labels)

    scaler = StandardScaler().fit(x[~hold])
    train_x = scaler.transform(x[~hold])
    held_x = scaler.transform(x[hold])
    held_y = y[hold]
    results = []
    for c in [0.001, 0.01, 0.1, 1.0, 10.0] if with_clip else [0.01, 0.1, 1.0, 10.0, 100.0]:
        predicted = train(train_x, y[~hold], c).predict(held_x)
        score = float(np.mean([np.mean(predicted[held_y == label] == label) for label in classes]))
        results.append((score, c))
    _, c = max(results, key=lambda row: (row[0], -row[1]))
    scaler = StandardScaler().fit(x)
    classifier = train(scaler.transform(x), y, c)
    return dict(
        weights=classifier.coef_,
        intercept=classifier.intercept_,
        mean=scaler.mean_,
        scale=scaler.scale_,
        C=c,
        holdout_trials=np.array(results),
        train_masks=len(y),
    )


def classify(descriptors, head):
    p = probabilities(descriptors, head["weights"], head["intercept"], head["mean"], head["scale"])
    if not np.isfinite(p).all():
        raise ValueError("Invalid class probabilities")
    return p.argmax(1) + 2, p.max(1)


def compose(pointwise, masks, labels, scores):
    """Resolve ties in favor of the earlier query. Only uncovered vertices use the point probe."""
    scores = np.asarray(scores, dtype=np.float64)
    output = np.asarray(pointwise).copy()
    best = np.full(len(output), -1.0, np.float64)
    if masks.shape != (len(labels), len(output)) or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("Invalid mask predictions")
    for mask, label, score in zip(masks, labels, scores, strict=True):
        replace = mask & (score > best)
        output[replace] = label
        best[replace] = score
    return output


def confusion(truth, labels):
    truth = np.asarray(truth, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    if (
        truth.ndim != 1
        or truth.shape != labels.shape
        or labels.min() < 0
        or labels.max() >= 20
        or truth.min() < -1
        or truth.max() >= 20
    ):
        raise ValueError("Expected contiguous ScanNet20 indices and -1 for ignored truth")
    keep = truth != -1
    return np.bincount(20 * truth[keep] + labels[keep], minlength=400).reshape(20, 20)


def miou(matrix):
    hit = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - hit
    return float(100 * np.mean(np.divide(hit, union, out=np.zeros(20), where=union > 0)))
