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

from olm.models.structured_head import _hurdle_log_prob, _signed_log_prob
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

    The map from model coordinates to raw prices has absolute determinant
        O * C * H * L * sigmoid(a_u) * sigmoid(a_d),
    so the price-space NLL ADDS those log terms to the model-coordinate NLL.
    The output is a density per (price unit)^4 and is not numerically
    interchangeable with the encoded NLL; it is a completeness check and is
    never used as the optimization objective.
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
    # The map from (g,b,u,d) to raw (O,C,H,L) has absolute determinant O*C*H*L.
    # Therefore p_price = p_coord / (O*C*H*L), and the NLL ADDS the log prices.
    # The Gaussian head additionally models a_u,a_d, whose transform to u,d
    # contributes |da/du| = 1/sigmoid(a), and its standardized output adds
    # log(std).  This function previously subtracted the Jacobian; the finite-
    # difference audit in scripts/audit_likelihood.py pins the sign.
    nll = -log_prob_z + torch.log(prices).sum(dim=-1)
    if not hasattr(output, "log_prob_candle"):
        nll = nll + F.logsigmoid(model_coords[..., 2:4]).sum(dim=-1) + torch.log(std).sum()
    return nll


def price_space_nll(output, target_z: torch.Tensor, target_prices: torch.Tensor,
                    mask: torch.Tensor, normalizer) -> torch.Tensor:
    """Mean raw OHLC price-space NLL over valid positions."""
    return masked_mean(price_space_nll_values(output, target_z, target_prices, normalizer), mask)


# ---------------------------------------------------------------------------
# Common-measure likelihood
# ---------------------------------------------------------------------------
# A continuous Gaussian density at an exact zero wick and a hurdle point mass
# at that same zero live on different dominating measures.  Comparing those
# numbers directly is invalid.  This section puts both heads on one declared
# measure: the body is continuous on (g,b), and each wick is the event
# U <= EPS plus a conditional density on U > EPS.  The Gaussian has no atom,
# so its zero-event probability is its integrated mass below EPS.  The
# structured head uses its atom plus the Gamma mass below EPS.

COMMON_ZERO_EPS = 1e-7


def _inv_softplus_scalar(value: float) -> float:
    return math.log(math.expm1(float(value)))


def _normal_logpdf(x: torch.Tensor, loc: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
    z = (x - loc) / sd.clamp_min(1e-12)
    return -0.5 * z * z - torch.log(sd.clamp_min(1e-12)) - 0.5 * math.log(2.0 * math.pi)


def _gaussian_conditional(weights, loc, tril, x_obs, obs, target):
    """Conditional Gaussian mixture parameters for a coordinate subset."""
    cov = tril @ tril.transpose(-1, -2)
    def sel(matrix, first, second):
        return matrix.index_select(
            2, torch.tensor(first, dtype=torch.long, device=matrix.device)
        ).index_select(3, torch.tensor(second, dtype=torch.long, device=matrix.device))
    def vec(matrix, first):
        return matrix.index_select(2, torch.tensor(first, dtype=torch.long, device=matrix.device))
    oo = sel(cov, obs, obs)
    ot = sel(cov, obs, target)
    tt = sel(cov, target, target)
    to = sel(cov, target, obs)
    a = torch.linalg.solve(oo, ot)
    sigma = (tt - to @ a).clamp_min(1e-24)
    diff = x_obs.unsqueeze(1) - vec(loc, obs)
    n, k, o = diff.shape
    a_flat = a.reshape(n * k, o, -1)
    mean = vec(loc, target) + torch.bmm(
        diff.reshape(n * k, 1, o), a_flat
    ).reshape(n, k, -1)
    sd = sigma.diagonal(dim1=-2, dim2=-1).sqrt().clamp_min(1e-12).reshape(
        *sigma.shape[:-2], sigma.shape[-1]
    )
    solved = torch.linalg.solve(oo, diff.unsqueeze(-1)).squeeze(-1)
    maha = (diff * solved).sum(dim=-1)
    chol_obs = sel(tril, obs, obs)
    logdet = torch.log(torch.diagonal(chol_obs, dim1=-2, dim2=-1)).sum(-1)
    logp_obs = -0.5 * (len(obs) * math.log(2.0 * math.pi) + 2.0 * logdet + maha)
    return torch.log_softmax(torch.log(weights) + logp_obs, dim=-1), mean, sd, logp_obs


def _gaussian_wick_common(output, g, b, u, d, eps, normalizer_mean, normalizer_std):
    """Signed density and common-event wick likelihood for the Gaussian."""
    weights = torch.softmax(output.logits, dim=-1)
    # The Gaussian head predicts standardized model coordinates z.  Convert
    # its location and Cholesky factor to raw (g,b,a_u,a_d) before evaluating
    # any established common-measure density.
    loc = output.loc * normalizer_std.view(1, 1, 4) + normalizer_mean.view(1, 1, 4)
    tril = output.scale_tril * normalizer_std.view(1, 1, 4, 1)
    a_eps = _inv_softplus_scalar(eps)
    _, _, _, logp_gb = _gaussian_conditional(
        weights, loc, tril, torch.stack([g, b], dim=-1), [0, 1], []
    )
    log_p_gb = torch.logsumexp(torch.log(weights) + logp_gb, dim=-1)
    a_u = torch.log(torch.expm1(u.clamp_min(1e-12)))
    lw_u, mean_u, sd_u, _ = _gaussian_conditional(
        weights, loc, tril, torch.stack([g, b], dim=-1), [0, 1], [2]
    )
    p_u0 = (torch.softmax(lw_u, -1) * 0.5 * (
        1.0 + torch.erf((a_eps - mean_u[..., 0]) / sd_u[..., 0] / _SQRT2)
    )).sum(-1)
    lp_u_pos = torch.logsumexp(lw_u + _normal_logpdf(a_u[:, None, None], mean_u, sd_u)[..., 0], dim=-1) - F.logsigmoid(a_u)
    a_u_cond = torch.where(u <= eps, torch.full_like(a_u, a_eps), a_u)
    lw_d, mean_d, sd_d, _ = _gaussian_conditional(
        weights, loc, tril, torch.stack([g, b, a_u_cond], dim=-1), [0, 1, 2], [3]
    )
    a_d = torch.log(torch.expm1(d.clamp_min(1e-12)))
    p_d0 = (torch.softmax(lw_d, -1) * 0.5 * (
        1.0 + torch.erf((a_eps - mean_d[..., 0]) / sd_d[..., 0] / _SQRT2)
    )).sum(-1)
    lp_d_pos = torch.logsumexp(lw_d + _normal_logpdf(a_d[:, None, None], mean_d, sd_d)[..., 0], dim=-1) - F.logsigmoid(a_d)
    return log_p_gb, p_u0, lp_u_pos, p_d0, lp_d_pos


def _structured_wick_common(output, g, b, u, d, eps) -> tuple[torch.Tensor, ...]:
    """Signed density, event masses, and positive densities for structured."""
    flat = output._flattened()
    logits_u, shape_u, rate_u = flat._u_params(g, b)
    probs_u = torch.softmax(logits_u, -1)
    cdf_u = torch.distributions.Gamma(shape_u, rate_u).cdf(
        torch.full_like(u.unsqueeze(-1), eps)
    )
    event_u = probs_u[..., 0] + (1.0 - probs_u[..., 0]) * (probs_u[..., 1:] * cdf_u).sum(-1)
    lp_u = _hurdle_log_prob(u, logits_u, shape_u, rate_u)
    logits_d, shape_d, rate_d = flat._d_params(g, b, u)
    probs_d = torch.softmax(logits_d, -1)
    cdf_d = torch.distributions.Gamma(shape_d, rate_d).cdf(
        torch.full_like(u.unsqueeze(-1), eps)
    )
    event_d = probs_d[..., 0] + (1.0 - probs_d[..., 0]) * (probs_d[..., 1:] * cdf_d).sum(-1)
    lp_d = _hurdle_log_prob(d, logits_d, shape_d, rate_d)
    signed = _signed_log_prob(
        torch.stack([g, b], -1), flat.signed_logits, flat.signed_loc, flat.signed_tril
    )
    return signed, event_u, lp_u, event_d, lp_d


def _flatten_output(output):
    if hasattr(output, "log_prob_candle"):
        return output._flattened()
    from olm.models.probability_head import MixtureOutput
    k = output.logits.shape[-1]
    return MixtureOutput(
        logits=output.logits.reshape(-1, k),
        loc=output.loc.reshape(-1, output.loc.shape[-2], output.loc.shape[-1]),
        scale_tril=output.scale_tril.reshape(-1, k, output.scale_tril.shape[-2], output.scale_tril.shape[-1]),
        family=output.family,
        df=output.df.reshape(-1, k) if output.df is not None else None,
    )


def common_candle_nll_values(output, target_z, normalizer, eps=COMMON_ZERO_EPS):
    """Per-position NLL on one common raw-(g,b,u,d) hurdle measure."""
    leading = target_z.shape[:-1]
    flat = _flatten_output(output)
    z = target_z.reshape(-1, 4)
    mean = torch.as_tensor(normalizer.mean, dtype=z.dtype, device=z.device)
    std = torch.as_tensor(normalizer.std, dtype=z.dtype, device=z.device)
    raw = z * std + mean
    g, b = raw[..., 0], raw[..., 1]
    u = F.softplus(raw[..., 2]) - 1e-8
    d = F.softplus(raw[..., 3]) - 1e-8
    if hasattr(flat, "log_prob_candle"):
        signed, eu, lpu, ed, lpd = _structured_wick_common(flat, g, b, u, d, eps)
    else:
        signed, eu, lpu, ed, lpd = _gaussian_wick_common(flat, g, b, u, d, eps, mean, std)
    zu, zd = u <= eps, d <= eps
    # On the common measure the wick is an atom at the event U <= eps plus the
    # ORIGINAL continuous positive density above eps.  That density already
    # integrates to 1-event, so it must not be multiplied or divided by
    # (1-event) again.  Adding log1p(-event) here would silently change the
    # measure and make both models look better than their true densities.
    ll = signed
    ll = ll + torch.where(zu, torch.log(eu.clamp_min(1e-30)), lpu)
    ll = ll + torch.where(zd, torch.log(ed.clamp_min(1e-30)), lpd)
    return (-ll).reshape(leading)


def common_candle_nll(output, target_z, mask, normalizer, eps=COMMON_ZERO_EPS):
    return masked_mean(common_candle_nll_values(output, target_z, normalizer, eps), mask)

def masked_crps(output, target_z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean coordinate-wise CRPS over valid positions."""
    if hasattr(output, "log_prob_candle"):
        raise ValueError("structured CRPS needs raw candle coordinates; use marginal_crps in evaluation")
    crps = gaussian_mixture_crps(output, target_z).mean(dim=-1)
    return masked_mean(crps, mask)