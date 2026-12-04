"""Structured conditional density for one OHLC candle.

The four encoded coordinates are modelled with the factorization

    p(g, b) * p(u | g, b) * p(d | g, b, u)

where g=log(O/prev_close) and b=log(C/O) are signed, while
u=log(H/max(O,C)) and d=log(min(O,C)/L) are non-negative.  The signed
pair uses a full-covariance bivariate Gaussian mixture.  Each wick uses a
hurdle-Gamma mixture: one point mass at exactly zero plus K positive Gamma
components.  The hurdle is required by the data (roughly 7-16% of wicks are
exactly zero), not added speculatively.

This module deliberately exposes the same small output protocol used by the
existing Gaussian mixture: mean, dominant_mean, sample_many and
log_prob_candle.  The scorer treats log_prob_candle as a density with
respect to raw encoded (g,b,u,d), so no wick softplus Jacobian is applied by the
caller.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

DIM = 4
SIGNED_DIM = 2
EPS_WICK = 1e-8
# Numerical zero resolution for positive wick density evaluation.  Wicks below
# this floor are indistinguishable from the encoding quantum and are assigned
# to the hurdle point mass, which keeps the Gamma score finite at the lower
# support boundary.  This is a lower numerical floor, not an upper price cap.
WICK_FLOOR = 1e-7
_EPS = 1e-12


def _to_model_wicks(value: torch.Tensor) -> torch.Tensor:
    """Map positive wicks to the unconstrained a_u,a_d model coordinates.

    The upper clamp is a generation-time numerical guard, added after the
    2026-12-04 free-run root-cause analysis: a degenerate Gamma rate (which
    occurred on the 90-minute continuation checkpoint when fed out-of-support
    generated context) produced an astronomical raw wick whose ``expm1``
    overflowed to ``inf`` and then NaN-poisoned the autoregressive rollout.
    The cap corresponds to a model wick coordinate of ~3.0 versus a data
    maximum of ~1.8/2.1, so it never bites on realistic draws; it only bounds
    the pathological tail. The likelihood path does not use this mapping.
    """
    raw_max = math.log1p(math.exp(3.0))
    return torch.log(torch.expm1(value.clamp(0.0, raw_max) + EPS_WICK).clamp_min(_EPS))


def _gamma_log_prob(value: torch.Tensor, shape: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    """Stable Gamma log density for strictly positive value."""
    value = value.clamp_min(WICK_FLOOR)
    return (
        (shape - 1.0) * torch.log(value)
        - rate * value
        + shape * torch.log(rate)
        - torch.lgamma(shape)
    )


def _gamma_mean(shape: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    return shape / rate.clamp_min(1e-30)


def _hurdle_log_prob(value: torch.Tensor, logits: torch.Tensor,
                     shape: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    """log p(value) for a hurdle-Gamma mixture.

    logits[..., 0] is the exact-zero probability; logits[..., 1:] are the
    positive Gamma components.  At an exact zero only the point mass is
    evaluated.  For a positive value the Gamma components are evaluated with
    the positive mixture weights (never renormalised silently).
    """
    if torch.any(value < -1e-10):
        raise ValueError("wick coordinates must be non-negative")
    log_weights = torch.log_softmax(logits, dim=-1)
    positive = _gamma_log_prob(value.unsqueeze(-1), shape, rate)
    log_positive = torch.logsumexp(log_weights[..., 1:] + positive, dim=-1)
    zero = value <= WICK_FLOOR
    return torch.where(zero, log_weights[..., 0], log_positive)


def _hurdle_mean(logits: torch.Tensor, shape: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
    weights = torch.softmax(logits, dim=-1)[..., 1:]
    return (weights * _gamma_mean(shape, rate)).sum(dim=-1)


def _inv_softplus(value: float) -> float:
    """Inverse of softplus for a positive initialization target."""
    return math.log(math.expm1(max(float(value), 1e-8)))


def _wick_params(net: nn.Module, features: torch.Tensor, wick_components: int,
                 wick_mean_init: float, min_shape: float,
                 mean_multiplier: torch.Tensor | None = None,
                 shape_offset: torch.Tensor | None = None,
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    raw = net(features)
    n = wick_components
    logits = raw[..., : n + 1]
    log_mean = math.log(wick_mean_init) + raw[..., n + 1 : 1 + 2 * n].clamp(-8.0, 8.0)
    if mean_multiplier is not None:
        log_mean = log_mean + mean_multiplier.log()
    shape_raw = raw[..., 1 + 2 * n :]
    if shape_offset is not None:
        shape_raw = shape_raw + shape_offset
    shape = min_shape + F.softplus(shape_raw)
    rate = shape / log_mean.exp().clamp_min(1e-12)
    return logits, shape, rate


def _gamma_icdf(uniform: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """Vectorized inverse regularized lower incomplete Gamma.

    PyTorch does not implement Gamma.icdf on CPU.  A stable Newton iteration on
    gammainc is sufficient here because samples are used only for evaluation,
    not for the differentiable training objective.  The initializer is the
    small-x inverse (x ~ (u*Gamma(k+1))**(1/k)), which also handles the shape
    below one that is common for positive wicks.
    """
    u = uniform.clamp(1e-8, 1.0 - 1e-8)
    log_gamma1 = torch.lgamma(shape + 1.0)
    x = torch.exp((torch.log(u) + log_gamma1) / shape).clamp(1e-12, 1e12)
    log_gamma = torch.lgamma(shape)
    for _ in range(12):
        cdf = torch.special.gammainc(shape, x)
        log_pdf = (shape - 1.0) * torch.log(x.clamp_min(1e-30)) - x - log_gamma
        pdf = torch.exp(log_pdf).clamp_min(1e-30)
        step = (cdf - u) / pdf
        x = (x - step).clamp_min(1e-12)
    return x


def _hurdle_sample(logits: torch.Tensor, shape: torch.Tensor, rate: torch.Tensor,
                   generator: torch.Generator | None) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    index = torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1,
                              generator=generator).reshape(probs.shape[:-1])
    uniform = torch.rand(shape.shape, generator=generator, dtype=shape.dtype, device=shape.device)
    draws = _gamma_icdf(uniform, shape) / rate.clamp_min(1e-30)
    selected = draws.gather(-1, (index - 1).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    draws = torch.where(index == 0, torch.zeros_like(selected), selected)
    return draws.clamp_min(0.0)


def _bivariate_log_prob(x: torch.Tensor, loc: torch.Tensor, tril: torch.Tensor) -> torch.Tensor:
    diff = x.unsqueeze(-2) - loc
    solved = torch.linalg.solve_triangular(tril, diff.unsqueeze(-1), upper=False).squeeze(-1)
    maha = (solved * solved).sum(dim=-1)
    logdet = torch.log(torch.diagonal(tril, dim1=-2, dim2=-1)).sum(dim=-1)
    return -math.log(2.0 * math.pi) - logdet - 0.5 * maha


def _signed_log_prob(x: torch.Tensor, logits: torch.Tensor, loc: torch.Tensor,
                     tril: torch.Tensor) -> torch.Tensor:
    log_weights = torch.log_softmax(logits, dim=-1)
    component = _bivariate_log_prob(x, loc, tril)
    return torch.logsumexp(log_weights + component, dim=-1)


def _crps_gaussian_mixture_1d(value: torch.Tensor, weights: torch.Tensor,
                              loc: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Exact 1-D CRPS for a Gaussian mixture, vectorized over rows."""
    z = (value.unsqueeze(-1) - loc) / std.clamp_min(1e-12)
    phi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    first = (weights * (std * (z * (2.0 * cdf - 1.0) + 2.0 * phi))).sum(dim=-1)
    sigma = torch.sqrt(std.unsqueeze(-1).square() + std.unsqueeze(-2).square()).clamp_min(1e-12)
    mean_diff = loc.unsqueeze(-1) - loc.unsqueeze(-2)
    zz = mean_diff / sigma
    pair = sigma * math.sqrt(2.0 / math.pi) * torch.exp(-0.5 * zz * zz) + mean_diff * (
        2.0 * (0.5 * (1.0 + torch.erf(zz / math.sqrt(2.0)))) - 1.0
    )
    pair_weights = weights.unsqueeze(-1) * weights.unsqueeze(-2)
    second = (pair * pair_weights).sum(dim=(-1, -2))
    return first - 0.5 * second


def _crps_hurdle_mixture(value: torch.Tensor, logits: torch.Tensor,
                         shape: torch.Tensor, rate: torch.Tensor,
                         n_grid: int = 320) -> torch.Tensor:
    """Quadrature CRPS for a hurdle-Gamma mixture.

    CRPS(F,y) = integral_0^inf (F(t) - 1[y<=t])^2 dt.  The CDF is a point mass
    plus a Gamma mixture.  A per-row squared grid concentrates points near zero,
    where the positive-wick density lives, and extends to twenty prior means so
    the tail contribution is small.  The point mass itself has zero width, so
    the integral starts just above zero.
    """
    probs = torch.softmax(logits, dim=-1)
    p_zero = probs[..., 0]
    weights = probs[..., 1:]
    mean = _hurdle_mean(logits, shape, rate)
    upper = torch.maximum(value * 2.0 + mean, mean * 20.0).clamp_min(1e-12)
    fractions = torch.linspace(0.0, 1.0, n_grid, dtype=value.dtype, device=value.device).square()
    fractions = fractions[1:]
    grid = upper.unsqueeze(-1) * fractions.reshape(1, -1)
    gamma_cdf = torch.distributions.Gamma(shape.unsqueeze(-2), rate.unsqueeze(-2)).cdf(grid.unsqueeze(-1))
    cdf = p_zero.unsqueeze(-1) + (weights.unsqueeze(-2) * gamma_cdf).sum(dim=-1)
    indicator = (grid >= value.unsqueeze(-1)).to(value.dtype)
    integrand = (cdf - indicator).square()
    dx = grid[..., 1:] - grid[..., :-1]
    return (0.5 * (integrand[..., 1:] + integrand[..., :-1]) * dx).sum(dim=-1)


class StructuredCandleHead(nn.Module):
    def __init__(self, d_model: int, signed_components: int = 4,
                 wick_components: int = 2, signed_init_g: float = 2.5e-4,
                 signed_init_b: float = 8.0e-4, signed_min_scale: float = 1e-4,
                 wick_mean_init: float = 2.0e-4, min_shape: float = 0.05,
                 dropout: float = 0.0, zero_prob_init: float = 0.12,
                 wick_ladder: bool = False) -> None:
        super().__init__()
        if signed_components < 1 or wick_components < 1:
            raise ValueError("component counts must be positive")
        if zero_prob_init <= 0.0 or zero_prob_init >= 1.0:
            raise ValueError("zero_prob_init must be in (0,1)")
        self.d_model = int(d_model)
        self.signed_components = int(signed_components)
        self.wick_components = int(wick_components)
        # Raw signed coordinates are O(1e-4).  A floor below ~1e-4 lets a
        # conditional component collapse and makes d(log density)/d(scale)
        # explode like 1/scale; 1e-4 bounds that derivative without putting a
        # cap on prices or wick size.  This is a numerical support floor.
        self.signed_min_scale = float(signed_min_scale)
        self.wick_mean_init = float(wick_mean_init)
        self.min_shape = float(min_shape)
        self.zero_prob_init = float(zero_prob_init)
        self.wick_ladder = bool(wick_ladder)
        if self.wick_ladder and self.wick_components > 1:
            mean_multiplier = torch.logspace(
                math.log10(0.45), math.log10(3.0), self.wick_components
            )
            shape_targets = torch.logspace(
                math.log10(0.30), math.log10(2.8), self.wick_components
            )
            shape_offset = torch.tensor(
                [_inv_softplus(float(value) - self.min_shape) for value in shape_targets]
            )
        else:
            mean_multiplier = torch.ones(self.wick_components)
            shape_offset = torch.zeros(self.wick_components)
        self.register_buffer("wick_mean_multiplier", mean_multiplier, persistent=False)
        self.register_buffer("wick_shape_offset", shape_offset, persistent=False)
        self.register_buffer("signed_scale_init", torch.tensor([signed_init_g, signed_init_b]))
        # A geometric ladder gives the initial mixture both a typical scale and
        # broad components for genuine gap/outlier returns.  Without it, a rare
        # 0.7% M5 gap is dozens of initial standard deviations away and the first
        # likelihood is numerically catastrophic.
        self.register_buffer(
            "component_scale_multiplier",
            torch.pow(torch.tensor(2.0), torch.arange(signed_components).float()),
        )
        self.register_buffer("tril_index", torch.tril_indices(SIGNED_DIM, SIGNED_DIM), persistent=False)
        self.register_buffer("diag_index", torch.arange(SIGNED_DIM), persistent=False)

        n_signed = signed_components * (1 + SIGNED_DIM + 3)
        self.signed_net = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, n_signed),
        )
        n_wick = wick_components + 1 + 2 * wick_components
        self.u_net = nn.Sequential(
            nn.Linear(d_model + 2, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, n_wick),
        )
        self.d_net = nn.Sequential(
            nn.Linear(d_model + 3, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, n_wick),
        )
        self._init_output(self.signed_net[-1], n_signed, wick=False)
        self._init_output(self.u_net[-1], n_wick, wick=True)
        self._init_output(self.d_net[-1], n_wick, wick=True)

    def _init_output(self, layer: nn.Linear, width: int, wick: bool) -> None:
        nn.init.normal_(layer.weight, mean=0.0, std=0.02)
        nn.init.zeros_(layer.bias)
        if wick:
            with torch.no_grad():
                layer.bias[: self.wick_components + 1] = 0.0
                p0 = self.zero_prob_init
                layer.bias[0] = math.log(p0 / (1.0 - p0))
                layer.bias[1 : self.wick_components + 1] = math.log(
                    (1.0 - p0) / self.wick_components
                )

    def _signed_params(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        leading = hidden.shape[:-1]
        raw = self.signed_net(hidden).view(*leading, self.signed_components, 6)
        logits = raw[..., 0]
        # Signed coordinates are O(1e-4..1e-3).  Scaling the raw location keeps
        # the random initial head near the data scale instead of producing a
        # spurious 0.1-sized jump at step zero.
        loc = raw[..., 1:3] * 1e-3
        tril = torch.zeros(*leading, self.signed_components, SIGNED_DIM, SIGNED_DIM,
                           dtype=hidden.dtype, device=hidden.device)
        raw_tril = raw[..., 3:6]
        init = self.signed_scale_init.to(dtype=hidden.dtype, device=hidden.device)
        mult = self.component_scale_multiplier.to(dtype=hidden.dtype, device=hidden.device)
        init = init.unsqueeze(0) * mult.unsqueeze(-1)
        offset = torch.log(torch.expm1(init - self.signed_min_scale).clamp_min(1e-12))
        diag_raw = raw_tril[..., self.diag_index]
        tril[..., self.diag_index, self.diag_index] = (
            F.softplus(diag_raw + offset) + self.signed_min_scale
        )
        tril[..., 1, 0] = raw_tril[..., 2] * init[..., 0]
        return logits, loc, tril

    def forward(self, hidden: torch.Tensor) -> "StructuredMixtureOutput":
        logits, loc, tril = self._signed_params(hidden)
        return StructuredMixtureOutput(
            hidden=hidden, signed_logits=logits, signed_loc=loc, signed_tril=tril,
            u_net=self.u_net, d_net=self.d_net, wick_components=self.wick_components,
            wick_mean_init=self.wick_mean_init, min_shape=self.min_shape,
            wick_mean_multiplier=self.wick_mean_multiplier,
            wick_shape_offset=self.wick_shape_offset,
        )


@dataclass
class StructuredMixtureOutput:
    hidden: torch.Tensor
    signed_logits: torch.Tensor
    signed_loc: torch.Tensor
    signed_tril: torch.Tensor
    u_net: nn.Module
    d_net: nn.Module
    wick_components: int
    wick_mean_init: float
    min_shape: float
    wick_mean_multiplier: torch.Tensor | None = None
    wick_shape_offset: torch.Tensor | None = None
    family: str = "structured"
    df: None = None
    coordinate_scales: torch.Tensor | None = None

    def __post_init__(self) -> None:
        self.family = "structured"
        self.df = None

    def _flattened(self) -> "StructuredMixtureOutput":
        leading = self.hidden.shape[:-1]
        n = 1
        for dim in leading:
            n *= int(dim)
        tril = self.signed_tril.reshape(
            n, self.signed_tril.shape[-3], SIGNED_DIM, SIGNED_DIM
        )
        if self.coordinate_scales is not None:
            s = self.coordinate_scales.to(dtype=tril.dtype, device=tril.device)
            tril = tril * s[:2].reshape(1, 1, 2, 1)
        return StructuredMixtureOutput(
            hidden=self.hidden.reshape(n, self.hidden.shape[-1]),
            signed_logits=self.signed_logits.reshape(n, self.signed_logits.shape[-1]),
            signed_loc=self.signed_loc.reshape(n, self.signed_loc.shape[-2], SIGNED_DIM),
            signed_tril=tril,
            u_net=self.u_net, d_net=self.d_net, wick_components=self.wick_components,
            wick_mean_init=self.wick_mean_init, min_shape=self.min_shape,
            wick_mean_multiplier=self.wick_mean_multiplier,
            wick_shape_offset=self.wick_shape_offset,
            coordinate_scales=self.coordinate_scales,
        )

    def component_probs(self) -> torch.Tensor:
        return torch.softmax(self.signed_logits, dim=-1)

    def _original_u(self, u: torch.Tensor) -> torch.Tensor:
        # Calibration is a post-hoc, mean-preserving variance adjustment, not a
        # change of variable.  The d-network therefore continues to receive the
        # observed raw u exactly as it did during training.
        return u

    def _u_params(self, g: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = torch.cat([self.hidden, g.unsqueeze(-1), b.unsqueeze(-1)], dim=-1)
        logits, shape, rate = _wick_params(
            self.u_net, features, self.wick_components, self.wick_mean_init, self.min_shape,
            self.wick_mean_multiplier, self.wick_shape_offset,
        )
        if self.coordinate_scales is not None:
            # Gamma variance is mean^2 / shape.  Scaling only the rate would
            # move the mean; scaling shape by 1/s^2 changes the spread while
            # preserving the learned conditional mean exactly.
            s = self.coordinate_scales[2].to(shape.device)
            mean = shape / rate.clamp_min(1e-30)
            shape = (shape / s.square()).clamp_min(self.min_shape)
            rate = shape / mean.clamp_min(1e-30)
        return logits, shape, rate

    def _d_params(self, g: torch.Tensor, b: torch.Tensor, u: torch.Tensor
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = torch.cat([self.hidden, g.unsqueeze(-1), b.unsqueeze(-1), u.unsqueeze(-1)], dim=-1)
        logits, shape, rate = _wick_params(
            self.d_net, features, self.wick_components, self.wick_mean_init, self.min_shape,
            self.wick_mean_multiplier, self.wick_shape_offset,
        )
        if self.coordinate_scales is not None:
            s = self.coordinate_scales[3].to(shape.device)
            mean = shape / rate.clamp_min(1e-30)
            shape = (shape / s.square()).clamp_min(self.min_shape)
            rate = shape / mean.clamp_min(1e-30)
        return logits, shape, rate

    def log_prob_candle(self, coords: torch.Tensor) -> torch.Tensor:
        """Joint log density with respect to raw (g,b,u,d), shape (...)."""
        leading = tuple(coords.shape[:-1])
        flat = self._flattened()
        x = coords.reshape(-1, DIM)
        g, b, u, d = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        lp_signed = _signed_log_prob(x[:, :2], flat.signed_logits, flat.signed_loc, flat.signed_tril)
        u_logits, u_shape, u_rate = flat._u_params(g, b)
        d_logits, d_shape, d_rate = flat._d_params(g, b, flat._original_u(u))
        lp_u = _hurdle_log_prob(u, u_logits, u_shape, u_rate)
        lp_d = _hurdle_log_prob(d, d_logits, d_shape, d_rate)
        return (lp_signed + lp_u + lp_d).reshape(leading)

    def mean(self) -> torch.Tensor:
        """Plugin conditional mean: signed mixture mean, then conditional wick means."""
        flat = self._flattened()
        weights = torch.softmax(flat.signed_logits, dim=-1)
        gb = (weights.unsqueeze(-1) * flat.signed_loc).sum(dim=-2)
        g, b = gb[:, 0], gb[:, 1]
        u_logits, u_shape, u_rate = flat._u_params(g, b)
        u = _hurdle_mean(u_logits, u_shape, u_rate)
        d_logits, d_shape, d_rate = flat._d_params(g, b, flat._original_u(u))
        d = _hurdle_mean(d_logits, d_shape, d_rate)
        value = torch.stack([g, b, u, d], dim=-1)
        value[..., 2:4] = _to_model_wicks(value[..., 2:4])
        return value.reshape(*self.hidden.shape[:-1], DIM)

    def dominant_mean(self) -> torch.Tensor:
        flat = self._flattened()
        index = flat.component_probs().argmax(dim=-1)
        rows = torch.arange(flat.signed_loc.shape[0], device=flat.signed_loc.device)
        gb = flat.signed_loc[rows, index]
        g, b = gb[:, 0], gb[:, 1]
        u_logits, u_shape, u_rate = flat._u_params(g, b)
        u = _hurdle_mean(u_logits, u_shape, u_rate)
        d_logits, d_shape, d_rate = flat._d_params(g, b, flat._original_u(u))
        d = _hurdle_mean(d_logits, d_shape, d_rate)
        value = torch.stack([g, b, u, d], dim=-1)
        value[..., 2:4] = _to_model_wicks(value[..., 2:4])
        return value.reshape(*self.hidden.shape[:-1], DIM)

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        flat = self._flattened()
        probs = torch.softmax(flat.signed_logits, dim=-1)
        index = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        rows = torch.arange(flat.signed_loc.shape[0], device=flat.signed_loc.device)
        loc = flat.signed_loc[rows, index]
        tril = flat.signed_tril[rows, index]
        noise = torch.randn(loc.shape, generator=generator, dtype=loc.dtype, device=loc.device)
        gb = loc + torch.einsum("bij,bj->bi", tril, noise)
        g, b = gb[:, 0], gb[:, 1]
        u_logits, u_shape, u_rate = flat._u_params(g, b)
        u = _hurdle_sample(u_logits, u_shape, u_rate, generator)
        d_logits, d_shape, d_rate = flat._d_params(g, b, flat._original_u(u))
        d = _hurdle_sample(d_logits, d_shape, d_rate, generator)
        value = torch.stack([g, b, u, d], dim=-1)
        value[..., 2:4] = _to_model_wicks(value[..., 2:4])
        return value.reshape(*self.hidden.shape[:-1], DIM)

    def sample_many(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        return torch.stack([self.sample(generator) for _ in range(n)], dim=-2)

    def diagnostics(self) -> dict[str, float]:
        probs = self.component_probs()
        entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1).mean()
        return {
            "signed_max_weight": float(probs.max(dim=-1).values.mean().item()),
            "signed_entropy": float(entropy.item()),
            "signed_mean_scale": float(torch.diagonal(self.signed_tril, dim1=-2, dim2=-1).mean().item()),
        }

    def marginal_crps(self, coords: torch.Tensor) -> torch.Tensor:
        """Coordinate-wise CRPS conditioned on the actual preceding coordinates."""
        flat = self._flattened()
        x = coords.reshape(-1, DIM)
        g, b, u, d = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        weights = torch.softmax(flat.signed_logits, dim=-1)
        std = torch.linalg.vector_norm(flat.signed_tril, dim=-1)
        crps_g = _crps_gaussian_mixture_1d(g, weights, flat.signed_loc[..., 0], std[..., 0])
        crps_b = _crps_gaussian_mixture_1d(b, weights, flat.signed_loc[..., 1], std[..., 1])
        u_logits, u_shape, u_rate = flat._u_params(g, b)
        d_logits, d_shape, d_rate = flat._d_params(g, b, flat._original_u(u))
        crps_u = _crps_hurdle_mixture(u, u_logits, u_shape, u_rate)
        crps_d = _crps_hurdle_mixture(d, d_logits, d_shape, d_rate)
        return torch.stack([crps_g, crps_b, crps_u, crps_d], dim=-1).reshape(*coords.shape[:-1], DIM)
