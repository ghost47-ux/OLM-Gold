"""Test for the generation-time wick-context support guard."""
from __future__ import annotations

import torch

from scripts.directional_eval import WICK_CONTEXT_LIMITS, clamp_wick_context


def test_clamp_pulls_zero_wick_encoding_back_into_support():
    # a sampled hurdle-zero wick normalizes to ~ -18.4 / std_wick
    normalized = torch.zeros(2, 1, 4)
    normalized[0, 0, 2] = -18.42 / 1.0   # u, std=1 for the test
    normalized[0, 0, 3] = 99.0           # d, far above support
    mean_t = torch.zeros(4)
    std_t = torch.ones(4)
    out = clamp_wick_context(normalized, mean_t, std_t)
    assert out[0, 0, 2] == WICK_CONTEXT_LIMITS[0]
    assert out[0, 0, 3] == WICK_CONTEXT_LIMITS[1]
    # g/b coordinates are never touched
    assert out[0, 0, 0] == 0.0 and out[0, 0, 1] == 0.0
    # rows already in support are unchanged
    normalized2 = torch.zeros(1, 1, 4)
    normalized2[0, 0, 2] = -1.0
    out2 = clamp_wick_context(normalized2, mean_t, std_t)
    assert out2[0, 0, 2] == -1.0
    # mean/std are respected (the clamp is expressed in normalized units)
    mean3 = torch.tensor([0.0, 0.0, 0.5, 0.5])
    std3 = torch.tensor([1.0, 1.0, 0.5, 0.5])
    normalized3 = torch.zeros(1, 1, 4)
    normalized3[0, 0, 2] = 0.0  # raw value 0.5 == the lower clamp boundary in raw units
    out3 = clamp_wick_context(normalized3, mean3, std3, limits=(-0.1, 3.0))
    assert torch.isclose(out3[0, 0, 2], torch.tensor(0.0))
