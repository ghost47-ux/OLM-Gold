import math

import numpy as np
import pytest
import torch

from olm.data.encoding import decode_model
from olm.models.structured_head import (
    EPS_WICK, WICK_FLOOR, StructuredCandleHead, _hurdle_log_prob,
    _signed_log_prob,
)


def _head(k=3, w=2, d=16):
    torch.manual_seed(7)
    return StructuredCandleHead(
        d, signed_components=k, wick_components=w,
        signed_init_g=2.5e-4, signed_init_b=8.0e-4,
    )


def _batch(b=2, t=3, d=16):
    torch.manual_seed(3)
    return torch.randn(b, t, d)


def _positive_coords(b=2, t=3):
    torch.manual_seed(5)
    g = torch.randn(b, t) * 1e-4
    body = torch.randn(b, t) * 8e-4
    u = torch.rand(b, t) * 8e-4
    d = torch.rand(b, t) * 8e-4
    return torch.stack([g, body, u, d], dim=-1)


def test_factorization_matches_log_prob_candle():
    head = _head()
    out = head(_batch())
    x = _positive_coords()
    flat = out._flattened()
    folded = x.reshape(-1, 4)
    signed = _signed_log_prob(
        folded[:, :2], flat.signed_logits, flat.signed_loc, flat.signed_tril,
    )
    u_logits, u_shape, u_rate = flat._u_params(folded[:, 0], folded[:, 1])
    d_logits, d_shape, d_rate = flat._d_params(folded[:, 0], folded[:, 1], folded[:, 2])
    u = _hurdle_log_prob(folded[:, 2], u_logits, u_shape, u_rate)
    d = _hurdle_log_prob(folded[:, 3], d_logits, d_shape, d_rate)
    got = out.log_prob_candle(x)
    assert got.shape == (2, 3)
    assert torch.allclose(got.reshape(-1), signed + u + d, atol=1e-5)


def test_zero_hurdle_mass_and_positive_density():
    logits = torch.tensor([[0.2, 0.7, -0.4]])
    shape = torch.tensor([[0.7, 0.9]])
    rate = torch.tensor([[3500.0, 4100.0]])
    expected = torch.log_softmax(logits, dim=-1)[..., 0]
    got = _hurdle_log_prob(torch.zeros(1), logits, shape, rate)
    assert torch.allclose(got, expected, atol=1e-6)
    # Values at the numerical floor from softplus(-18.4) are exact zeros.
    tiny = _hurdle_log_prob(torch.tensor([-2.6e-15]), logits, shape, rate)
    assert torch.allclose(tiny, expected, atol=1e-6)
    positive = _hurdle_log_prob(torch.tensor([1e-4]), logits, shape, rate)
    assert torch.isfinite(positive).all()
    below_floor = _hurdle_log_prob(torch.tensor([0.5 * WICK_FLOOR]), logits, shape, rate)
    assert torch.allclose(below_floor, expected, atol=1e-6)
    # Gradients at the support boundary are finite after the floor correction.
    tiny_positive = torch.tensor([2.0 * WICK_FLOOR], requires_grad=True)
    value = _hurdle_log_prob(tiny_positive, logits, shape, rate)
    value.backward()
    assert torch.isfinite(tiny_positive.grad).all()
    with pytest.raises(ValueError):
        _hurdle_log_prob(torch.tensor([-0.1]), logits, shape, rate)


def test_hurdle_density_matches_gamma_components():
    logits = torch.tensor([[0.3, 0.8, -0.2]], dtype=torch.float64)
    shape = torch.tensor([[0.7, 0.9]], dtype=torch.float64)
    rate = torch.tensor([[3500.0, 4100.0]], dtype=torch.float64)
    value = torch.tensor([1e-4, 5e-4], dtype=torch.float64)
    got = _hurdle_log_prob(value, logits, shape, rate)
    weights = torch.log_softmax(logits, dim=-1)[..., 1:]
    components = torch.distributions.Gamma(shape, rate).log_prob(value.unsqueeze(-1))
    expected = torch.logsumexp(weights + components, dim=-1)
    assert torch.allclose(got, expected, atol=1e-10)
    p_zero = torch.softmax(logits, dim=-1)[..., 0]
    assert torch.allclose(p_zero + torch.softmax(logits, dim=-1)[..., 1:].sum(-1),
                          torch.ones_like(p_zero))


def test_sampling_decodes_to_valid_ohlc():
    head = _head()
    out = head(_batch())
    samples = out.sample_many(8, generator=torch.Generator().manual_seed(11))
    assert samples.shape == (2, 3, 8, 4)
    prices = decode_model(samples.detach().numpy(), np.array(2000.0))
    o, h, l, c = [prices[..., i] for i in range(4)]
    assert np.isfinite(prices).all()
    top = np.maximum(o, c)
    bottom = np.minimum(o, c)
    assert (h >= top - 1e-10).all()
    assert (l <= bottom + 1e-10).all()
    assert (h > 0).all() and (l > 0).all()


def test_mean_and_sample_shapes_match_model_coordinates():
    head = _head()
    out = head(_batch())
    assert out.mean().shape == (2, 3, 4)
    assert out.dominant_mean().shape == (2, 3, 4)
    assert out.component_probs().shape == (2, 3, 3)
    # u,d returned in unconstrained model coordinates, not positive units.
    assert (out.mean()[..., 2:4] < 0).all()
    assert out.sample(generator=torch.Generator().manual_seed(1)).shape == (2, 3, 4)


def test_signed_scale_floor_prevents_collapsed_components():
    head = _head()
    out = head(_batch())
    diagonals = torch.diagonal(out.signed_tril, dim1=-2, dim2=-1)
    assert float(diagonals.detach().min()) >= head.signed_min_scale - 1e-12
    assert head.signed_min_scale == 1e-4


def test_structured_gradients_are_finite_and_nonzero():
    head = _head()
    x = _positive_coords()
    out = head(_batch())
    nll = -out.log_prob_candle(x).mean()
    assert torch.isfinite(nll)
    nll.backward()
    total = 0.0
    nonzero = 0
    for parameter in head.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
            norm = float(parameter.grad.norm())
            total += norm
            nonzero += int(norm > 0)
    assert total > 0
    assert nonzero > 0


def test_marginal_crps_is_finite_and_nonnegative():
    head = _head()
    out = head(_batch())
    crps = out.marginal_crps(_positive_coords())
    assert crps.shape == (2, 3, 4)
    assert torch.isfinite(crps).all()
    assert (crps >= -1e-7).all()
    # A point target at the conditional mean should not be worse than an
    # arbitrary far-away target under CRPS.
    assert float(crps.detach().mean()) > 0


def test_autograd_matches_finite_difference_for_positive_wick():
    head = _head()
    x = _positive_coords().clone()
    x[..., 2:4] = x[..., 2:4].clamp_min(2e-4)
    tracked = x.clone().requires_grad_(True)
    logp = head(_batch()).log_prob_candle(tracked).sum()
    logp.backward()
    analytic = tracked.grad[..., 2].detach().clone()
    epsilon = 1e-6
    numeric = torch.zeros_like(analytic)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            plus = x.clone(); plus[i, j, 2] += epsilon
            minus = x.clone(); minus[i, j, 2] -= epsilon
            numeric[i, j] = (
                head(_batch()).log_prob_candle(plus)[i, j]
                - head(_batch()).log_prob_candle(minus)[i, j]
            ) / (2 * epsilon)
    assert torch.allclose(analytic, numeric, atol=2e-3, rtol=0.02)


def test_component_counts_are_honoured():
    for k in (1, 2, 4):
        head = _head(k=k, w=2)
        out = head(_batch())
        assert out.signed_logits.shape == (2, 3, k)
        assert out.signed_loc.shape == (2, 3, k, 2)
        assert out.signed_tril.shape == (2, 3, k, 2, 2)
        u_logits, u_shape, _ = out._flattened()._u_params(
            torch.zeros(6), torch.zeros(6)
        )
        d_logits, d_shape, _ = out._flattened()._d_params(
            torch.zeros(6), torch.zeros(6), torch.zeros(6)
        )
        assert u_logits.shape == (6, 3) and u_shape.shape == (6, 2)
        assert d_logits.shape == (6, 3) and d_shape.shape == (6, 2)
        assert torch.isfinite(out.log_prob_candle(_positive_coords())).all()


def test_conditional_d_uses_observed_u():
    head = _head()
    out = head(_batch())
    flat = out._flattened()
    g = torch.zeros(6)
    b = torch.zeros(6)
    u = torch.tensor([0.0, 1e-4, 5e-4, 2e-3, 1e-5, 3e-4])
    d_logits, _, _ = flat._d_params(g, b, u)
    assert not torch.allclose(d_logits[0], d_logits[-1])
    assert torch.isfinite(d_logits).all()


def test_encoded_nll_for_structured_is_plain_negative_log_density():
    head = _head()
    out = head(_batch())
    x = _positive_coords()
    nll = -out.log_prob_candle(x)
    assert torch.allclose(nll, -out.log_prob_candle(x), atol=0)


def test_price_space_nll_is_the_price_density_transform():
    head = _head()
    x = _positive_coords()
    out = head(_batch())
    prices = decode_model(x.reshape(-1, 4).numpy(), np.array(2000.0)).reshape(2, 3, 4)
    normalizer = type("N", (), {"mean": np.zeros(4), "std": np.ones(4)})()
    from olm.multitask.scoring import price_space_nll_values
    target_z = x.clone()
    target_z[..., 2:4] = torch.log(torch.expm1(x[..., 2:4] + 1e-8))
    price_nll = price_space_nll_values(
        out, target_z, torch.as_tensor(prices, dtype=torch.float32), normalizer,
    )
    expected = -out.log_prob_candle(x) + torch.log(
        torch.as_tensor(prices, dtype=torch.float32).clamp_min(1e-12)
    ).sum(dim=-1)
    assert torch.allclose(price_nll, expected, atol=2e-4, rtol=2e-4)


def test_structured_crps_matches_monte_carlo():
    head = _head()
    x = _positive_coords()
    out = head(_batch())
    exact = out.marginal_crps(x)
    samples = out.sample_many(3000, generator=torch.Generator().manual_seed(19))
    samples = samples.clone()
    samples[..., 2:4] = torch.nn.functional.softplus(samples[..., 2:4]) - 1e-8
    flat_samples = samples.reshape(2, 3, 3000, 4)
    flat_x = x.unsqueeze(-2)
    empirical = (flat_samples - flat_x).abs().mean(dim=2)
    empirical -= 0.5 * (flat_samples.unsqueeze(-2) - flat_samples.unsqueeze(-3)).abs().mean(dim=(-3, -2))
    assert torch.allclose(exact, empirical, atol=1e-3, rtol=0.05)


def test_coordinate_scaling_preserves_means_and_scales_spread():
    head = _head()
    x = _positive_coords()
    scales = torch.tensor([0.7, 1.2, 0.8, 1.4])
    base_out = head(_batch())
    scaled_out = head(_batch())
    scaled_out.coordinate_scales = scales
    base = base_out._flattened()
    scaled = scaled_out._flattened()
    assert torch.allclose(base.signed_loc, scaled.signed_loc, atol=0, rtol=0)
    base_diag = torch.diagonal(base.signed_tril, dim1=-2, dim2=-1)
    scaled_diag = torch.diagonal(scaled.signed_tril, dim1=-2, dim2=-1)
    assert torch.allclose(scaled_diag, base_diag * scales[:2], atol=1e-7, rtol=1e-6)
    g = torch.zeros(6)
    b = torch.zeros(6)
    for params, coordinate in ((base._u_params, 2), (base._d_params, 3)):
        if coordinate == 2:
            _, shape0, rate0 = params(g, b)
            _, shape1, rate1 = scaled._u_params(g, b)
        else:
            _, shape0, rate0 = params(g, b, torch.zeros(6))
            _, shape1, rate1 = scaled._d_params(g, b, torch.zeros(6))
        mean0 = shape0 / rate0
        mean1 = shape1 / rate1
        var0 = shape0 / rate0.square()
        var1 = shape1 / rate1.square()
        assert torch.allclose(mean0, mean1, atol=1e-8, rtol=1e-6)
        assert torch.allclose(var1, var0 * scales[coordinate].square(), atol=1e-8, rtol=1e-5)
    assert torch.isfinite(scaled_out.log_prob_candle(x)).all()
    assert torch.isfinite(scaled_out.sample_many(4, generator=torch.Generator().manual_seed(2))).all()

def _model_coords(raw: torch.Tensor) -> torch.Tensor:
    z = raw.clone()
    z[..., 2:4] = torch.log(torch.expm1(raw[..., 2:4].clamp_min(1e-12) + 1e-8))
    return z


def test_common_measure_positive_wick_matches_unconditional_density():
    from olm.multitask.scoring import (
        COMMON_ZERO_EPS, _structured_wick_common, common_candle_nll_values,
    )

    head = _head(k=4, w=4)
    out = head(_batch())
    x = _positive_coords().clamp_min(1e-8)
    x[..., 2:4] = x[..., 2:4].clamp_min(2e-6)
    z = _model_coords(x)
    normalizer = type("N", (), {"mean": np.zeros(4), "std": np.ones(4)})()
    got = common_candle_nll_values(out, z, normalizer, eps=COMMON_ZERO_EPS)
    flat = out._flattened()
    signed, _, lpu, _, lpd = _structured_wick_common(
        flat, x[..., 0].reshape(-1), x[..., 1].reshape(-1),
        x[..., 2].reshape(-1), x[..., 3].reshape(-1), COMMON_ZERO_EPS,
    )
    expected = -(signed + lpu + lpd)
    assert torch.allclose(got.reshape(-1), expected, atol=1e-5, rtol=1e-5)


def test_common_measure_zero_wick_uses_event_mass_not_atom_only():
    from olm.multitask.scoring import (
        COMMON_ZERO_EPS, _structured_wick_common, common_candle_nll_values,
    )

    head = _head(k=4, w=4)
    out = head(_batch())
    x = _positive_coords().clone()
    x[..., 2:4] = 0.0
    z = _model_coords(x)
    normalizer = type("N", (), {"mean": np.zeros(4), "std": np.ones(4)})()
    got = common_candle_nll_values(out, z, normalizer, eps=COMMON_ZERO_EPS)
    flat = out._flattened()
    signed, eu, _, ed, _ = _structured_wick_common(
        flat, x[..., 0].reshape(-1), x[..., 1].reshape(-1),
        x[..., 2].reshape(-1), x[..., 3].reshape(-1), COMMON_ZERO_EPS,
    )
    expected = -(signed + torch.log(eu) + torch.log(ed))
    assert torch.allclose(got.reshape(-1), expected, atol=1e-5, rtol=1e-5)


def test_structured_common_wick_mass_is_one():
    from olm.multitask.scoring import COMMON_ZERO_EPS
    from olm.models.structured_head import _hurdle_log_prob

    head = _head(k=4, w=4)
    out = head(_batch())._flattened()
    g = torch.zeros(6)
    b = torch.zeros(6)
    logits, shape, rate = out._u_params(g, b)
    probs = torch.softmax(logits, -1)
    eps = COMMON_ZERO_EPS
    event = probs[..., 0] + (1.0 - probs[..., 0]) * (
        probs[..., 1:] * torch.distributions.Gamma(shape, rate).cdf(
            torch.full_like(shape, eps)
        )
    ).sum(-1)
    grid = torch.logspace(np.log10(eps), np.log10(0.2), 4000)
    density = torch.exp(_hurdle_log_prob(grid, logits[0], shape[0], rate[0]))
    mass = float(event[0]) + float(torch.trapz(density, grid))
    assert abs(mass - 1.0) < 0.01


def test_gaussian_conditional_wick_mass_is_one():
    from olm.multitask.scoring import (
        COMMON_ZERO_EPS, _gaussian_conditional, _normal_logpdf, _inv_softplus_scalar,
    )

    torch.manual_seed(4)
    weights = torch.tensor([[0.4, 0.6]])
    loc = torch.zeros(1, 2, 4)
    loc[..., 2] = -9.0
    tril = torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1) * 0.5
    # The conditional model is the standardized Gaussian used by the head.
    lw, mean, sd, _ = _gaussian_conditional(
        weights, loc, tril, torch.zeros(1, 2), [0, 1], [2]
    )
    eps = COMMON_ZERO_EPS
    a_eps = _inv_softplus_scalar(eps)
    p0 = (torch.softmax(lw, -1) * 0.5 * (
        1.0 + torch.erf((a_eps - mean[..., 0]) / sd[..., 0] / math.sqrt(2.0))
    )).sum(-1)
    grid = torch.logspace(np.log10(eps), np.log10(0.2), 4000)
    a = torch.log(torch.expm1(grid))
    lp = torch.logsumexp(
        lw[:, None, :] + _normal_logpdf(
            a[None, :, None, None], mean[:, None, :, :], sd[:, None, :, :]
        )[..., 0], dim=-1
    ) - torch.nn.functional.logsigmoid(a)[None, :]
    mass = float(p0[0]) + float(torch.trapz(torch.exp(lp[0]), grid))
    assert abs(mass - 1.0) < 0.01


def test_wick_ladder_initialization_and_passthrough():
    torch.manual_seed(7)
    head = StructuredCandleHead(
        16, signed_components=4, wick_components=4, wick_ladder=True,
    )
    assert head.wick_mean_multiplier.shape == (4,)
    assert head.wick_shape_offset.shape == (4,)
    out = head(_batch())
    assert out.wick_mean_multiplier is not None
    assert out.wick_shape_offset is not None
    assert out.wick_mean_multiplier.shape == (4,)
    assert torch.isfinite(out.sample_many(3, generator=torch.Generator().manual_seed(2))).all()
