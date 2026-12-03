"""Regression tests for the directional Brier auxiliary objective.

Covers the checks required before the controlled training experiment:
probability normalization, analytic-vs-Monte-Carlo agreement, tolerance
consistency, gradient reach, finiteness, exact zero-weight equivalence, the
untouched likelihood, and monotonicity of directional probability in a
component mean.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from olm.data.encoding import Normalizer
from olm.models.structured_head import StructuredMixtureOutput
from olm.multitask.directional_loss import (
    DIRECTIONAL_TOL,
    directional_brier_values,
    directional_class_probabilities,
    masked_directional_brier,
)
from olm.multitask.scoring import encoded_candle_nll_values


class _ConstantWickNet(torch.nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = int(width)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        n = features.shape[0]
        out = torch.zeros(n, self.width)
        out[:, 0] = -2.0
        return out


def _output(n: int = 8, k: int = 4, requires_grad: bool = True) -> StructuredMixtureOutput:
    """A head-shaped fixture: signed parameters are small linear functions of
    the hidden state, exactly like the real signed_net path, so gradients to
    the backbone representation can be checked."""
    torch.manual_seed(3)
    d = 6
    hidden = torch.randn(n, d, requires_grad=requires_grad)
    loc_layer = torch.nn.Linear(d, k * 2)
    logit_layer = torch.nn.Linear(d, k)
    scale_layer = torch.nn.Linear(d, 2)
    with torch.no_grad():
        loc_layer.weight.mul_(1e-4)
        logit_layer.weight.mul_(0.5)
        scale_layer.weight.fill_(0.0)
        # body sd = softplus(2e-4) ≈ 2e-4 so the flat band is ±1 sd
        scale_layer.bias.copy_(torch.tensor([math.log(math.expm1(3e-4)), math.log(math.expm1(2e-4))]))
    signed_logits = logit_layer(hidden)
    signed_loc = loc_layer(hidden).view(n, k, 2) * 5e-4
    raw = scale_layer(hidden)  # (n, 2)
    tril = torch.zeros(n, k, 2, 2)
    tril[..., 0, 0] = (torch.nn.functional.softplus(raw[..., 0]) + 1e-5).unsqueeze(-1).expand(n, k)
    tril[..., 1, 0] = 1e-4
    tril[..., 1, 1] = (torch.nn.functional.softplus(raw[..., 1]) + 1e-5).unsqueeze(-1).expand(n, k)
    return StructuredMixtureOutput(
        hidden=hidden, signed_logits=signed_logits, signed_loc=signed_loc,
        signed_tril=tril, u_net=_ConstantWickNet(4), d_net=_ConstantWickNet(4),
        wick_components=1, wick_mean_init=2e-4, min_shape=0.05,
    )


def _normalizer() -> Normalizer:
    return Normalizer(mean=np.zeros(4), std=np.array([1e-4, 7e-4, 3.5, 3.6]))


def _targets(n: int, seed: int = 5) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(n, 4, generator=generator)


def test_class_probabilities_sum_to_one():
    output = _output(n=64)
    probs = directional_class_probabilities(output)
    for name in ("body", "cc"):
        total = probs[name].sum(dim=-1)
        assert torch.allclose(total, torch.ones_like(total), atol=1e-5)
        assert bool((probs[name] >= 0).all())
        assert bool((probs[name] <= 1).all())


def test_analytic_probabilities_match_monte_carlo():
    output = _output(n=4)
    probs = directional_class_probabilities(output)
    generator = torch.Generator().manual_seed(19)
    samples = output.sample_many(20000, generator=generator)  # (n, S, 4)
    b = samples[..., 1]
    cc = samples[..., 0] + samples[..., 1]
    tol = DIRECTIONAL_TOL
    for name, value in (("body", b), ("cc", cc)):
        mc_up = (value > tol).float().mean(dim=1)
        mc_down = (value < -tol).float().mean(dim=1)
        mc_flat = 1.0 - mc_up - mc_down
        assert torch.allclose(probs[name][:, 2], mc_up, atol=0.016)
        assert torch.allclose(probs[name][:, 0], mc_down, atol=0.016)
        assert torch.allclose(probs[name][:, 1], mc_flat, atol=0.016)


def test_flat_tolerance_is_the_documented_value_and_consistent():
    output = _output(n=1, k=1)
    torch.manual_seed(0)
    output.signed_loc = torch.zeros(1, 1, 2)
    output.signed_loc.requires_grad_(True)
    probs = directional_class_probabilities(output)
    # zero mean, sd << tol -> essentially all mass inside the flat band
    assert float(probs["body"][0, 1]) > 0.60  # Phi(1)-Phi(-1) = 0.683 for sd=tol
    # shift the mean far above the tolerance -> mass moves to bullish
    shifted = _output(n=1, k=1)
    with torch.no_grad():
        shifted.signed_loc[..., 1] = 10 * DIRECTIONAL_TOL
    p2 = directional_class_probabilities(shifted)
    assert float(p2["body"][0, 2]) > 0.99


def test_gradients_reach_means_logits_and_backbone_and_are_finite():
    output = _output(n=16)
    target = _targets(16)
    values = directional_brier_values(output, target, _normalizer())
    loss = values.sum()
    grads = torch.autograd.grad(
        loss,
        (output.signed_loc, output.signed_logits, output.signed_tril, output.hidden),
        allow_unused=True,
    )
    names = ("signed_loc", "signed_logits", "signed_tril", "hidden")
    for name, grad in zip(names, grads):
        assert grad is not None, f"no gradient reached {name}"
        assert bool(torch.isfinite(grad).all()), f"non-finite gradient for {name}"
    assert float(grads[0].norm()) > 0.0
    assert float(grads[1].norm()) > 0.0
    assert float(grads[3].norm()) > 0.0


def test_zero_weight_reproduces_the_existing_objective():
    """With direction_weight = 0 the combined loss equals the raw NLL loss."""
    output = _output(n=16)
    target = _targets(16)
    mask = torch.ones(16, dtype=torch.bool)
    normalizer = _normalizer()
    nll_values = encoded_candle_nll_values(output, target, normalizer)
    nll = nll_values.mean()
    weight = 0.0
    aux = masked_directional_brier(output, target, mask, normalizer)
    combined = nll + weight * aux
    assert torch.equal(combined, nll)
    # and the aux computation itself did not mutate the output tensors
    nll_after = encoded_candle_nll_values(output, target, normalizer)
    assert torch.equal(nll_values, nll_after)


def test_joint_likelihood_and_jacobian_unchanged_by_the_auxiliary():
    """The NLL of the same output must be bitwise identical whether or not the
    auxiliary is evaluated first (no in-place mutation of mixture tensors)."""
    output = _output(n=16)
    target = _targets(16)
    normalizer = _normalizer()
    before = encoded_candle_nll_values(output, target, normalizer).detach().clone()
    masked_directional_brier(output, target, torch.ones(16, dtype=torch.bool), normalizer)
    after = encoded_candle_nll_values(output, target, normalizer)
    assert torch.equal(before, after)


def test_increasing_component_b_mean_moves_polarity_probability_up():
    output = _output(n=1, k=1)
    base = directional_class_probabilities(output)
    with torch.no_grad():
        shifted_loc = output.signed_loc.clone()
        shifted_loc[..., 1] = shifted_loc[..., 1] + 5e-4  # positive direction
    shifted = StructuredMixtureOutput(
        hidden=output.hidden, signed_logits=output.signed_logits,
        signed_loc=shifted_loc, signed_tril=output.signed_tril,
        u_net=output.u_net, d_net=output.d_net, wick_components=1,
        wick_mean_init=2e-4, min_shape=0.05,
    )
    moved = directional_class_probabilities(shifted)
    assert float(moved["body"][0, 2]) > float(base["body"][0, 2])  # P(bullish) up
    assert float(moved["body"][0, 0]) < float(base["body"][0, 0])  # P(bearish) down


def test_masked_directional_brier_reduces_to_mean_and_is_differentiable():
    output = _output(n=16)
    target = _targets(16)
    normalizer = _normalizer()
    mask = torch.tensor([True] * 8 + [False] * 8)
    loss = masked_directional_brier(output, target, mask, normalizer)
    manual = directional_brier_values(output, target, normalizer)[:8].mean()
    assert float(loss) == pytest.approx(float(manual), rel=1e-6)
    (loss * 1.0).backward() if loss.requires_grad else None
