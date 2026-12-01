from __future__ import annotations

import types

import numpy as np

from scripts.tail_report import _stratified_indices


def test_stratified_indices_are_relative_to_partition() -> None:
    # The checkpoint partition is itself a Subset of the underlying window
    # dataset.  Selection indices must address that Subset, not the base
    # dataset; otherwise a later Subset(dataset, indices) is out of range.
    base = types.SimpleNamespace(starts=np.arange(100, dtype=np.int64))
    partition = types.SimpleNamespace(dataset=base, indices=np.arange(10, 30, dtype=np.int64))
    prices = np.ones((100, 4), dtype=np.float64)
    prices[:, 1] = 10.0 + 0.1 * np.arange(100)
    prices[:, 2] = 10.0
    own = types.SimpleNamespace(prices=prices)
    chosen = _stratified_indices(partition, own, 6)
    assert len(chosen) == 6
    assert chosen.min() >= 0
    assert chosen.max() < len(partition.indices)
    assert len(set(chosen.tolist())) == 6
