"""Regression tests for the corrected class-baseline definitions.

Guards against the audited inconsistency where a train-partition majority
class was reported as "the" majority baseline on a differently-balanced
evaluation partition. The tests pin the definitions in
olm/evaluation/class_baselines.py.
"""
from __future__ import annotations

import numpy as np
import pytest

from olm.evaluation.class_baselines import (
    class_frequencies,
    constant_class_accuracy,
    majority_class,
    majority_class_accuracy,
    train_majority_baseline,
)


def test_majority_accuracy_equals_actual_most_frequent_class_frequency():
    """The definitional invariant from the baseline audit."""
    generator = np.random.default_rng(0)
    for trial in range(20):
        actual = generator.choice([-1, 0, 1], size=500, p=[0.3, 0.2, 0.5])
        counts = np.bincount(actual + 1, minlength=3)
        assert majority_class_accuracy(actual) == pytest.approx(counts.max() / actual.size)
        # and a constant prediction of that class achieves exactly it
        assert constant_class_accuracy(majority_class(actual), actual) == pytest.approx(
            majority_class_accuracy(actual)
        )


def test_majority_class_picks_the_largest_count():
    assert majority_class(np.array([-1, -1, -1, 0, 1])) == -1
    assert majority_class(np.array([1, 1, 1, 0, -1])) == 1
    assert majority_class(np.array([0, 0, -1, 1])) == 0


def test_frequencies_sum_to_one_and_ordering_is_fixed():
    actual = np.array([-1, -1, 0, 0, 0, 1])
    freq = class_frequencies(actual)
    assert sum(freq.values()) == pytest.approx(1.0)
    assert freq == {-1: pytest.approx(2 / 6), 0: pytest.approx(3 / 6), 1: pytest.approx(1 / 6)}


def test_train_majority_can_underperform_the_evaluation_majority():
    """Reproduces the audited M5-selection situation: train majority = flat,
    evaluation distribution has more bullish candles, so the causal constant
    baseline scores below the evaluation-distribution no-skill reference."""
    train = np.array([0] * 50 + [-1] * 25 + [1] * 25)
    actual = np.array([1] * 40 + [-1] * 35 + [0] * 25)
    result = train_majority_baseline(train, actual)
    assert result["predicted_class"] == 0
    assert result["accuracy_on_actual"] == pytest.approx(0.25)
    assert result["evaluation_majority_accuracy"] == pytest.approx(0.40)
    assert result["evaluation_majority_accuracy"] > result["accuracy_on_actual"]


def test_invalid_labels_are_rejected():
    with pytest.raises(ValueError):
        majority_class_accuracy(np.array([2, 0, 1]))
    with pytest.raises(ValueError):
        majority_class_accuracy(np.array([], dtype=np.int64))
