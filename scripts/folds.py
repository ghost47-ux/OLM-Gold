"""Chronological rolling-origin folds over the authorized development data.

The selection partition has been used repeatedly for development, so
repeated wins on it are no longer independent evidence. This module defines
three chronological validation folds *inside the authorized dev region*
(train + selection validation; the sealed test partition is never touched).

Design (fairness-first):

* Every fold's training region is the ENTIRE original training partition —
  identical to the champion's training data — so any model compared across
  folds saw exactly the same training information.
* The selection/validation region [train_end + embargo, val_end) is divided
  into ``n_folds`` consecutive wall-clock slices; fold k validates on slice k.
  The slices are disjoint and strictly ordered in time, so a result that only
  holds in one market period cannot carry all three folds.
* An embargo of 60 minutes (>= longest evaluated horizon) separates each
  training region from its validation slice.
* Normalizers and any fitted parameters must be computed on the fold's
  training region only (which equals the original training partition).

Boundaries come from the data manifest, so the last slice ends exactly at
``val_end`` and nothing beyond it is ever read.
"""
from __future__ import annotations

import numpy as np

EMBARGO_MINUTES = 60
N_FOLDS = 3


def dev_folds(boundaries: dict, n_folds: int = N_FOLDS, train_start=None) -> list[dict]:
    if train_start is None:
        train_start = boundaries.get("train_start")
        if train_start is None:
            raise ValueError("train_start missing: pass the earliest authorized timestamp")
    start = np.datetime64(str(train_start).replace("+00:00", ""))
    train_end = np.datetime64(str(boundaries["train_end"]).replace("+00:00", ""))
    val_end = np.datetime64(str(boundaries["val_end"]).replace("+00:00", ""))
    embargo = np.timedelta64(EMBARGO_MINUTES, "m")
    val_start = train_end + embargo
    span = (val_end - val_start) / n_folds
    folds = []
    for k in range(n_folds):
        folds.append({
            "fold": k,
            "train_start": start,
            "train_end": train_end,
            "embargo_minutes": EMBARGO_MINUTES,
            "val_start": val_start + span * k,
            "val_end": val_start + span * (k + 1),
            "note": "training region = full original training partition; "
                    "validation = consecutive selection-region slice",
        })
    folds[-1]["val_end"] = val_end
    return folds


def fold_masks(ts: np.ndarray, fold: dict) -> tuple[np.ndarray, np.ndarray]:
    train_mask = (ts >= fold["train_start"]) & (ts < fold["train_end"])
    val_mask = (ts >= fold["val_start"]) & (ts < fold["val_end"])
    if not train_mask.any() or not val_mask.any():
        raise ValueError(f"empty fold region: {fold}")
    if val_mask[train_mask].any():
        raise ValueError("train/val overlap inside a fold")
    earliest_val = ts[val_mask].min()
    embargo = np.timedelta64(fold["embargo_minutes"], "m")
    if earliest_val < fold["train_end"] + embargo:
        raise ValueError("embargo violated")
    return train_mask, val_mask
