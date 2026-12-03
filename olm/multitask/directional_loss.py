"""Differentiable directional Brier objective for the structured signed mixture.

Definition (matches DIRECTIONAL_REPORT.md exactly):

  g = ln(O_t / C_{t-1}),  b = ln(C_t / O_t)

  candle polarity:  bullish  iff b >  +tol
                    bearish  iff b <  -tol
                    flat     otherwise
  close-to-close:   up        iff g + b >  +tol
                    down      iff g + b <  -tol
                    flat      otherwise
  tol = 2e-4 (~0.02% of price), identical to the directional evaluation.

For one bivariate-normal signed component with location mu and lower Cholesky
L, a projected score s = a . (g, b) is normal with mean a . mu and standard
deviation ||L^T a||. The three class probabilities of a component are read off
the normal CDF; the mixture probabilities are the weight-weighted combination.
The whole quantity is differentiable with respect to mu and L — no detach, no
point-mean shortcut, no reparameterisation of the existing distribution.

The per-position loss is the mean of the two three-class Brier scores,

    Brier(p, y) = sum_c (p_c - y_c)^2 ,      L_dir = 0.5 (B_b + B_cc),

which rewards calibrated class probabilities rather than any single class.
"""
from __future__ import annotations

import math

import torch

DIRECTIONAL_TOL = 2.0e-4  # ~0.02% of price; documented flat tolerance

_SQRT2 = math.sqrt(2.0)


def _Phi(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def _three_class(mean: torch.Tensor, sd: torch.Tensor, tol: float) -> torch.Tensor:
    """(N, K) -> (N, K, 3) component probabilities for classes (-1, 0, +1)."""
    z_hi = (tol - mean) / sd
    z_lo = (-tol - mean) / sd
    p_up = 1.0 - _Phi(z_hi)
    p_down = _Phi(z_lo)
    p_flat = (_Phi(z_hi) - _Phi(z_lo)).clamp_min(0.0)
    total = (p_up + p_down + p_flat).unsqueeze(-1)
    return torch.stack([p_down, p_flat, p_up], dim=-1) / total


def _marginal_sd(tril: torch.Tensor, alpha: tuple[float, float]) -> torch.Tensor:
    """Standard deviation of alpha^T x under Cov = L L^T, per (N, K) component."""
    l11, l21, l22 = tril[..., 0, 0], tril[..., 1, 0], tril[..., 1, 1]
    if alpha == (0.0, 1.0):
        return torch.sqrt(l21.square() + l22.square())
    if alpha == (1.0, 1.0):
        return torch.sqrt((l11 + l21).square() + l22.square())
    raise ValueError(f"unsupported projection {alpha}")


def directional_class_probabilities(output, tol: float = DIRECTIONAL_TOL) -> dict[str, torch.Tensor]:
    """Mixed three-class probabilities (N, 3) for polarity and close-to-close.

    Differentiable with respect to the signed mixture parameters. Works with
    both flattened (N, K, ...) and windowed (B, W, K, ...) mixture tensors;
    returns flattened probabilities (N, 3).
    """
    logits = output.signed_logits.reshape(-1, output.signed_logits.shape[-1])
    mu = output.signed_loc.reshape(logits.shape[0], *output.signed_loc.shape[-2:])
    tril = output.signed_tril.reshape(logits.shape[0], *output.signed_tril.shape[-3:])
    weights = torch.softmax(logits, dim=-1)  # (N, K)
    sd_b = _marginal_sd(tril, (0.0, 1.0))
    sd_cc = _marginal_sd(tril, (1.0, 1.0))
    p_body = (weights.unsqueeze(-1) * _three_class(mu[..., 1], sd_b, tol)).sum(dim=1)
    p_cc = (weights.unsqueeze(-1) * _three_class(mu[..., 0] + mu[..., 1], sd_cc, tol)).sum(dim=1)
    return {"body": p_body, "cc": p_cc}


def directional_brier_values(output, target_z: torch.Tensor, normalizer,
                             tol: float = DIRECTIONAL_TOL) -> torch.Tensor:
    """Per-position directional Brier, shape = output leading dims.

    `target_z` holds normalized model coordinates; the raw (g, b) used for the
    labels is recovered with the same frozen normalizer the likelihood uses.
    """
    probs = directional_class_probabilities(output, tol)
    std = torch.as_tensor(normalizer.std, dtype=target_z.dtype, device=target_z.device)
    mean = torch.as_tensor(normalizer.mean, dtype=target_z.dtype, device=target_z.device)
    raw = target_z.reshape(-1, 4) * std + mean
    b_raw = raw[..., 1]
    body_label = torch.where(b_raw > tol, 2.0, torch.where(b_raw < -tol, 0.0, 1.0))
    cc_raw = raw[..., 0] + b_raw
    cc_label = torch.where(cc_raw > tol, 2.0, torch.where(cc_raw < -tol, 0.0, 1.0))

    def brier(prob: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        onehot = torch.nn.functional.one_hot(label.long(), 3).to(prob.dtype)
        return ((prob - onehot) ** 2).sum(dim=-1)

    values = 0.5 * (brier(probs["body"], body_label) + brier(probs["cc"], cc_label))
    leading = output.signed_logits.shape[:-1]
    return values.reshape(leading)


def masked_directional_brier(output, target_z: torch.Tensor, mask: torch.Tensor, normalizer,
                             tol: float = DIRECTIONAL_TOL) -> torch.Tensor:
    """Mean per-position directional Brier over valid target positions."""
    values = directional_brier_values(output, target_z, normalizer, tol)
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1e-8)
