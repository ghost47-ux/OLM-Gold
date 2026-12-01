"""Proper scoring rules for the normalized candle mixture.

The model is a density over z = (m - mean) / std, where m is the four
encoded candle coordinates (g, b, inv_softplus(u + eps),
inv_softplus(d + eps)).  Two Jacobians are therefore required for an honest
NLL: the affine normalizer and the positive-support wick transform.

CRPS below is the exact closed form for a one-dimensional Gaussian mixture.
It is computed coordinate-wise in the same normalized model space used by the
NLL.  Price-space CRPS remains a separate, sample-based evaluation metric;
the two are never mixed silently.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from olm.multitask.model import sequence_log_prob

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def _phi(x: torch.Tensor) -> torch.Tensor:
    return torch.exp(-0.5 * x * x) / _SQRT2PI


def _Phi(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def _expected_abs_normal(mu: torch.Tensor, sigma: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """E|X-value| for X ~ N(mu, sigma), stable at both tails."""
    sigma = sigma.clamp_min(1e-8)
    delta = (value - mu) / sigma
    return sigma * (delta * (2.0 * _Phi(delta) - 1.0) + 2.0 * _phi(delta))


def _expected_abs_difference(mu_a: torch.Tensor, sigma_a: torch.Tensor,
                             mu_b: torch.Tensor, sigma_b: torch.Tensor) -> torch.Tensor:
    """E|A-B| for independent A~N(mu_a,sigma_a), B~N(mu_b,sigma_b)."""
    sigma = torch.sqrt(sigma_a.square() + sigma_b.square()).clamp_min(1e-8)
    mean = mu_a - mu_b
    z = mean / sigma
    return sigma * math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * z * z) + mean * (2.0 * _Phi(z) - 1.0)


def gaussian_mixture_crps(output, target: torch.Tensor) -> torch.Tensor:
    """Exact coordinate-wise CRPS of a Gaussian mixture, shape (..., 4).

    CRPS(F, y) = E|X-y| - 0.5 E|X-Xprime|.  Both terms have closed forms for
    Gaussian components; the pair term is O(K^2), with K normally 4.
    """
    if output.family != "gaussian":
        raise ValueError("closed-form mixture CRPS is implemented for Gaussian components")
    weights = output.component_probs()
    loc = output.loc
    std = torch.linalg.vector_norm(output.scale_tril, dim=-1).clamp_min(1e-8)
    target = target.unsqueeze(-2)
    first = (_expected_abs_normal(loc, std, target) * weights.unsqueeze(-1)).sum(dim=-2)
    pair = _expected_abs_difference(
        loc.unsqueeze(-3), std.unsqueeze(-3), loc.unsqueeze(-2), std.unsqueeze(-2)
    )
    pair_weights = weights.unsqueeze(-1) * weights.unsqueeze(-2)
    second = (pair * pair_weights.unsqueeze(-1)).sum(dim=(-3, -2))
    return first - 0.5 * second


def masked_mean(values: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Mean over true positions of a (batch, time) tensor."""
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(eps)


def encoded_candle_nll_values(output, target_z: torch.Tensor, normalizer) -> torch.Tensor:
    """Per-position NLL in encoded (g,b,u,d) space after both Jacobians."""
    mean = torch.as_tensor(normalizer.mean, dtype=target_z.dtype, device=target_z.device)
    std = torch.as_tensor(normalizer.std, dtype=target_z.dtype, device=target_z.device)
    model_coords = target_z * std + mean
    if hasattr(output, "log_prob_candle"):
        # The structured head models positive u,d directly.  The stored model
        # coordinates are a_u,a_d; map them back before evaluating its density.
        positive = model_coords.clone()
        positive[..., 2:4] = F.softplus(model_coords[..., 2:4]) - 1e-8
        log_prob_z = output.log_prob_candle(positive)
        # The head already returns a density on u,d; there is no normalizer or
        # softplus Jacobian left to apply.
        return -log_prob_z
    log_prob_z = sequence_log_prob(output, target_z)
    # p(u) = p(a_u) / sigmoid(a_u), so the encoded-space correction is
    # -log sigmoid, not +log sigmoid.  The latter is the price-space Jacobian.
    log_jacobian = -F.logsigmoid(model_coords[..., 2:4]).sum(dim=-1) - torch.log(std).sum()
    return -(log_prob_z + log_jacobian)


def encoded_candle_nll(output, target_z: torch.Tensor, mask: torch.Tensor, normalizer) -> torch.Tensor:
    """NLL per position in encoded (g,b,u,d) space after both Jacobians."""
    return masked_mean(encoded_candle_nll_values(output, target_z, normalizer), mask)


def price_space_nll_values(output, target_z: torch.Tensor, target_prices: torch.Tensor,
                            normalizer) -> torch.Tensor:
    """Raw OHLC price-space NLL per position (all Jacobian terms included).

    The encoded-to-price map has absolute log determinant
        log O + log H + log L + log C
        + log sigmoid(a_u) + log sigmoid(a_d).
    The output is a density per (price unit)^4, so it is not numerically
    interchangeable with the encoded NLL; it is reported as a completeness
    check and is never used as the optimization objective.
    """
    mean = torch.as_tensor(normalizer.mean, dtype=target_z.dtype, device=target_z.device)
    std = torch.as_tensor(normalizer.std, dtype=target_z.dtype, device=target_z.device)
    model_coords = target_z * std + mean
    if hasattr(output, "log_prob_candle"):
        positive = model_coords.clone()
        positive[..., 2:4] = F.softplus(model_coords[..., 2:4]) - 1e-8
        log_prob_z = output.log_prob_candle(positive)
    else:
        log_prob_z = sequence_log_prob(output, target_z)
    prices = target_prices.clamp_min(1e-12)
    logdet_prices = torch.log(prices).sum(dim=-1)
    # The structured head is a density on raw u,d, so its price-space map has
    # no softplus wick correction.  The Gaussian reference models a_u,a_d.
    logdet_wicks = (torch.zeros_like(logdet_prices) if hasattr(output, "log_prob_candle")
                    else F.logsigmoid(model_coords[..., 2:4]).sum(dim=-1))
    logdet_normalizer = (torch.zeros_like(logdet_prices) if hasattr(output, "log_prob_candle")
                         else -torch.log(std).sum())
    return -(log_prob_z + logdet_prices + logdet_wicks + logdet_normalizer)


def price_space_nll(output, target_z: torch.Tensor, target_prices: torch.Tensor,
                    mask: torch.Tensor, normalizer) -> torch.Tensor:
    """Mean raw OHLC price-space NLL over valid positions."""
    return masked_mean(price_space_nll_values(output, target_z, target_prices, normalizer), mask)


def masked_crps(output, target_z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean coordinate-wise CRPS over valid positions."""
    if hasattr(output, "log_prob_candle"):
        raise ValueError("structured CRPS needs raw candle coordinates; use marginal_crps in evaluation")
    crps = gaussian_mixture_crps(output, target_z).mean(dim=-1)
    return masked_mean(crps, mask)
