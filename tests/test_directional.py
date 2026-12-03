"""Unit tests for the directional probability derivation.

The analytic mixture probabilities are validated against Monte Carlo sampling
from the structured head's own sampler, using a small deterministic head.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from olm.models.structured_head import StructuredMixtureOutput
from olm.multitask.directional import (
    DIRECTIONAL_TOL,
    actual_direction_labels,
    classification_metrics,
    directional_probabilities,
    run_lengths,
    transition_frequencies,
)


class _ConstantWickNet(torch.nn.Module):
    """Deterministic stand-in for the wick parameter networks."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.width = width

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        n = features.shape[0]
        out = torch.zeros(n, self.width)
        out[:, 0] = -2.0  # moderate exact-zero probability
        out[:, 1:] = 0.0
        return out


def _tiny_output(n: int = 8, k: int = 4) -> StructuredMixtureOutput:
    torch.manual_seed(3)
    d = 6
    hidden = torch.randn(n, d)
    signed_logits = torch.randn(n, k)
    signed_loc = torch.randn(n, k, 2) * 5e-4
    tril = torch.zeros(n, k, 2, 2)
    tril[..., 0, 0] = 3e-4
    tril[..., 1, 0] = 1e-4
    tril[..., 1, 1] = 2e-4
    # wick_components=1 -> each wick net outputs 1 logit + 1 log-mean + 1 shape
    return StructuredMixtureOutput(
        hidden=hidden, signed_logits=signed_logits, signed_loc=signed_loc,
        signed_tril=tril, u_net=_ConstantWickNet(4), d_net=_ConstantWickNet(4),
        wick_components=1, wick_mean_init=2e-4, min_shape=0.05,
    )


def test_analytic_direction_matches_monte_carlo():
    output = _tiny_output(n=4)
    probs = directional_probabilities(output)
    generator = torch.Generator().manual_seed(19)
    samples = output.sample_many(20000, generator=generator)  # (n, 20000, 4)
    body = samples[..., 1]
    cc = samples[..., 0] + samples[..., 1]
    mc_bull = (body > DIRECTIONAL_TOL).float().mean(dim=1)
    mc_up = (cc > DIRECTIONAL_TOL).float().mean(dim=1)
    # 20k draws give a binomial standard error of ~0.0035 at p=0.5; allow 4.5x.
    assert torch.allclose(probs.p_body_bull, mc_bull, atol=0.016)
    assert torch.allclose(probs.p_cc_up, mc_up, atol=0.016)
    total_body = probs.p_body_bull + probs.p_body_bear + probs.p_body_flat
    total_cc = probs.p_cc_up + probs.p_cc_down + probs.p_cc_flat
    assert torch.allclose(total_body, torch.ones_like(total_body), atol=1e-5)
    assert torch.allclose(total_cc, torch.ones_like(total_cc), atol=1e-5)


def test_directional_probabilities_are_exact_for_single_component():
    output = _tiny_output(n=1, k=1)
    probs = directional_probabilities(output)
    # Independent closed form: P(b > tol) = 1 - Phi((tol - mu) / sigma), where
    # the marginal standard deviations follow from Cov = L L^T directly:
    # sd_b = sqrt(L21^2 + L22^2), sd_cc = sqrt((L11 + L21)^2 + L22^2).
    mu_b = float(output.signed_loc[0, 0, 1])
    l11 = float(output.signed_tril[0, 0, 0, 0])
    l21 = float(output.signed_tril[0, 0, 1, 0])
    l22 = float(output.signed_tril[0, 0, 1, 1])
    sd_b = math.hypot(l21, l22)
    expected = 1.0 - 0.5 * (1.0 + math.erf((DIRECTIONAL_TOL - mu_b) / sd_b / math.sqrt(2.0)))
    assert float(probs.p_body_bull[0]) == pytest.approx(expected, abs=1e-6)
    mu_cc = float(output.signed_loc[0, 0, 0]) + mu_b
    sd_cc = math.hypot(l11 + l21, l22)
    expected_cc = 1.0 - 0.5 * (1.0 + math.erf((DIRECTIONAL_TOL - mu_cc) / sd_cc / math.sqrt(2.0)))
    assert float(probs.p_cc_up[0]) == pytest.approx(expected_cc, abs=1e-6)


def test_labels_and_classification_metrics():
    prices = np.array([
        [100.0, 101.0, 99.5, 100.8],   # bull body (0.8%), cc up
        [100.8, 101.0, 100.5, 100.8],  # zero body -> flat, cc flat
        [100.8, 101.2, 100.8, 101.1],  # bull body (0.3%), cc up
        [101.1, 101.2, 100.0, 100.1],  # bear body, cc down
    ])
    prev = np.array([100.0, 100.8, 100.8, 101.1])
    labels = actual_direction_labels(prices, prev)
    assert labels["body"].tolist() == [1, 0, 1, -1]
    assert labels["cc"].tolist() == [1, 0, 1, -1]
    metrics = classification_metrics(labels["body"], labels["body"])
    assert metrics["accuracy"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    wrong = classification_metrics(np.array([1, 1, 1, 1], np.int8), labels["body"])
    assert wrong["accuracy"] == 0.5
    assert wrong["class_distribution_actual"]["1"] == 2


def test_run_lengths_and_transitions():
    signs = np.array([[1, 1, -1, -1, -1, 0, 1, 1], [-1, 1, 1, 1, 0, -1, -1, 1]], np.int8)
    runs = run_lengths(signs)
    assert runs["n_runs"] == 7
    assert runs["mean"] == pytest.approx((2 + 3 + 2 + 1 + 3 + 2 + 1) / 7)
    trans = transition_frequencies(signs)
    # row1 nonzero seq: + + - - - + + ; row2: - + + + - - +
    assert trans["counts_up_down"] == 2
    assert trans["counts_down_down"] == 3
    assert trans["counts_down_up"] == 3
    assert trans["counts_up_up"] == 4
    assert trans["p_up_given_up"] == pytest.approx(4.0 / 6.0)
