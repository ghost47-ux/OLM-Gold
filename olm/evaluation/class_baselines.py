"""Class-baseline helpers with unambiguous definitions.

Definitions used everywhere in the project after the 2026-12 baseline audit:

* ``majority_class_accuracy(actual)`` — accuracy of always predicting the
  class that is most frequent **in the actual evaluation labels**. This is the
  no-skill reference for a given evaluation distribution. It must equal the
  frequency of the argmax class; ``test_majority_matches_actual_frequency``
  enforces exactly that.
* ``constant_class_baseline(predicted, actual)`` — accuracy of a constant
  class prediction (e.g. the train-partition majority class applied to a later
  evaluation partition). This is the causal version: it may be *lower* than
  ``majority_class_accuracy`` when the class balance shifts between
  partitions, which is precisely what happened in the audited M5 selection
  partition (train majority = flat at 34.7 % of train, but flat is only
  29.6 % of selection, so the causal baseline scored 29.6 % while the
  evaluation-distribution no-skill reference is 35.9 %).
* Both operate on integer labels in {-1, 0, +1} = {bearish/flat-side, flat,
  bullish/up} unless stated otherwise; the ordering is fixed by convention and
  asserted, never inferred from dtype ranges.
"""
from __future__ import annotations

import numpy as np

_VALID_CLASSES = (-1, 0, 1)


def _validate_labels(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels).ravel().astype(np.int64)
    if labels.size == 0:
        raise ValueError("empty label array")
    if not np.isin(labels, _VALID_CLASSES).all():
        raise ValueError(f"labels outside {{-1, 0, 1}}: {np.unique(labels)}")
    return labels


def class_frequencies(labels: np.ndarray) -> dict[int, float]:
    """Relative frequency of each class in {-1, 0, +1}."""
    labels = _validate_labels(labels)
    counts = np.bincount(labels + 1, minlength=3)
    return {c: float(counts[c + 1]) / labels.size for c in _VALID_CLASSES}


def majority_class(labels: np.ndarray) -> int:
    """The most frequent class; ties resolved toward the bearish<flat<bullish order."""
    labels = _validate_labels(labels)
    counts = np.bincount(labels + 1, minlength=3)
    return int(counts.argmax()) - 1


def majority_class_accuracy(actual: np.ndarray) -> float:
    """Accuracy of predicting the majority class of ``actual`` itself.

    By definition this equals the frequency of the most frequent class in
    ``actual`` — the regression test asserts the two computations agree to
    floating-point precision.
    """
    actual = _validate_labels(actual)
    counts = np.bincount(actual + 1, minlength=3)
    return float(counts.max()) / actual.size


def constant_class_accuracy(predicted_class: int, actual: np.ndarray) -> float:
    """Accuracy of always predicting ``predicted_class`` on ``actual``."""
    if predicted_class not in _VALID_CLASSES:
        raise ValueError(f"predicted class {predicted_class} outside {{-1, 0, 1}}")
    actual = _validate_labels(actual)
    return float((actual == predicted_class).sum()) / actual.size


def train_majority_baseline(train_labels: np.ndarray, actual: np.ndarray) -> dict:
    """Causal constant-class baseline: train majority applied to ``actual``."""
    cls = majority_class(train_labels)
    return {
        "predicted_class": cls,
        "train_frequency": class_frequencies(train_labels)[cls],
        "accuracy_on_actual": constant_class_accuracy(cls, actual),
        "evaluation_majority_accuracy": majority_class_accuracy(actual),
        "evaluation_majority_class": majority_class(actual),
    }
