"""Tests for the day-block bootstrap comparison (§16 machinery)."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.block_bootstrap_compare import bootstrap_brier_diff, _day_blocks


def _probs(actual: np.ndarray, sharpness: float) -> np.ndarray:
    """Perfectly-ordered but imperfect probabilities: P(true class) = sharpness."""
    conf = np.eye(3)[actual]
    return (1 - sharpness) / 3 + (sharpness - (1 - sharpness) / 3) * conf


def test_bootstrap_detects_a_real_difference():
    rng = np.random.default_rng(3)
    n_days, per_day = 40, 288
    actual = rng.integers(0, 3, size=n_days * per_day)
    blocks = np.repeat(np.arange(n_days), per_day)
    good = _probs(actual, 0.45)
    bad = _probs(actual, 0.40)
    result = bootstrap_brier_diff(good, bad, actual, blocks, n_boot=200, seed=1)
    assert result["brier_a_minus_b"] < 0
    assert result["ci95"][1] < 0  # CI entirely negative -> significant


def test_bootstrap_finds_no_difference_for_identical_models():
    rng = np.random.default_rng(5)
    n_days, per_day = 30, 100
    actual = rng.integers(0, 3, size=n_days * per_day)
    blocks = np.repeat(np.arange(n_days), per_day)
    probs = _probs(actual, 0.40)
    result = bootstrap_brier_diff(probs, probs.copy(), actual, blocks, n_boot=100, seed=1)
    assert result["brier_a_minus_b"] == pytest.approx(0.0)
    assert result["p_two_sided_bootstrap"] == pytest.approx(1.0, abs=1e-9)


def test_day_blocks_are_contiguous_and_labelled_by_calendar_day():
    ts = np.arange(np.datetime64("2026-01-01"), np.datetime64("2026-01-05"), np.timedelta64(1, "h"))
    blocks = _day_blocks(ts)
    assert blocks.min() == 0
    assert blocks.max() == 3
    assert (np.diff(blocks) >= 0).all()
