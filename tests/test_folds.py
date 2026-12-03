"""Tests for the chronological fold definitions (leakage guards)."""
from __future__ import annotations

import numpy as np
import pytest

from scripts.folds import dev_folds, fold_masks

BOUNDARIES = {
    "train_start": "2024-01-01T00:00:00+00:00",
    "train_end": "2026-03-18T01:45:00+00:00",
    "val_end": "2026-07-22T18:45:00+00:00",
}


def test_folds_are_chronological_disjoint_and_embargoed():
    folds = dev_folds(BOUNDARIES)
    assert len(folds) == 3
    val_slices = []
    for fold in folds:
        assert fold["val_start"] >= np.datetime64(
            str(BOUNDARIES["train_end"]).replace("+00:00", "")
        ) + np.timedelta64(60, "m"), "embargo must separate train from validation"
        val_slices.append((fold["val_start"], fold["val_end"]))
    for (a0, a1), (b0, b1) in zip(val_slices, val_slices[1:]):
        assert a1 <= b0, "fold validation slices must be disjoint and ordered"
    assert val_slices[-1][1] <= np.datetime64(
        str(BOUNDARIES["val_end"]).replace("+00:00", "")
    ), "folds must never cross the sealed-test boundary"


def test_fold_masks_respect_regions_and_embargo():
    ts = np.arange(np.datetime64("2024-01-01T00:00"), np.datetime64("2026-07-23T00:00"),
                   np.timedelta64(5, "m"))
    for fold in dev_folds(BOUNDARIES):
        train_mask, val_mask = fold_masks(ts, fold)
        assert not (train_mask & val_mask).any()
        assert ts[val_mask].min() >= fold["train_end"] + np.timedelta64(60, "m")
        assert train_mask.sum() > 0 and val_mask.sum() > 0


def test_no_fold_reaches_the_sealed_test_region():
    sealed_start = np.datetime64("2026-07-22T18:45:00")
    ts = np.arange(np.datetime64("2024-01-01T00:00"), np.datetime64("2026-12-31T00:00"),
                   np.timedelta64(5, "m"))
    for fold in dev_folds(BOUNDARIES):
        _, val_mask = fold_masks(ts, fold)
        assert ts[val_mask].max() < sealed_start


def test_missing_train_start_is_rejected():
    with pytest.raises(ValueError):
        dev_folds({"train_end": BOUNDARIES["train_end"], "val_end": BOUNDARIES["val_end"]})
