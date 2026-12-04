"""Test for the generation-time wick sampling cap (autoregressive stability).

Root cause (2026-12-04): a degenerate Gamma rate on out-of-support generated
context produced an astronomical raw wick; ``expm1`` overflowed to ``inf``
and NaN-poisoned the rollout. ``_to_model_wicks`` now caps the raw wick so
the model wick coordinate stays bounded (~3.0, data max ~1.8/2.1). The
likelihood path does not use this mapping.
"""
from __future__ import annotations

import torch

from olm.models.structured_head import _to_model_wicks


def test_to_model_wicks_never_overflows_on_pathological_input():
    value = torch.tensor([0.0, 1e-7, 1.8, 30.0, 1e300, float("inf")])
    out = _to_model_wicks(value)
    assert bool(torch.isfinite(out).all())
    assert float(out[0]) < -15.0          # exact-zero wick keeps its encoding
    assert float(out[2]) < 2.0            # realistic wick is unchanged
    assert float(out.max()) <= 3.1        # the cap


def test_to_model_wicks_matches_the_original_encoding_on_the_data_range():
    # within the realistic range the mapping is unchanged (log(expm1(v)+eps))
    value = torch.tensor([1e-7, 0.01, 0.11, 0.5, 1.8])
    expected = torch.log(torch.expm1(value.clamp_min(0.0) + 1e-8).clamp_min(1e-12))
    out = _to_model_wicks(value)
    assert torch.allclose(out, expected, atol=1e-6)
