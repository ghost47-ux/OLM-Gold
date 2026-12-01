"""Architecture and leakage tests for independent M5/M15 multi-task OLM."""

from __future__ import annotations

import numpy as np
import torch

from olm.data.datasets import ResolutionArrays
from olm.data.encoding import Normalizer
from olm.models.probability_head import MixtureOutput
from olm.multitask.calibration import _chronological_split, _coordinate_factors
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import WindowDataset, _dense_blocks, _weekday
from olm.multitask.evaluation import _apply_coordinate_scales, _moving_block_bootstrap_delta
from olm.multitask.model import build_multitask_model, sequence_log_prob
from olm.multitask.scoring import encoded_candle_nll, gaussian_mixture_crps
from olm.multitask.trainer import BalancedBatchSampler


def _tiny_series(rows: int = 40, freq_minutes: int = 5, seed: int = 3):
    rng = np.random.default_rng(seed)
    coords = rng.normal(size=(rows, 4)).astype(np.float64)
    prices = 2000.0 + np.cumsum(rng.normal(size=(rows, 4)), axis=0)
    prev = np.concatenate([[prices[0, 3]], prices[:-1, 3]])
    offsets = (np.arange(rows, dtype=np.int64) * int(freq_minutes)).astype("timedelta64[m]")
    ts = offsets + np.datetime64("2026-01-05T00:00:00")
    temporal = rng.normal(size=(rows, 14)).astype(np.float64)
    return ResolutionArrays(ts=ts, coords=coords, prices=prices, prev_close=prev, temporal=temporal)


def test_balanced_sampler_covers_each_example_once():
    sampler = BalancedBatchSampler(size=53, num_batches=17, seed=11)
    batches = list(sampler)
    assert len(batches) == 17
    flat = [index for batch in batches for index in batch]
    assert len(flat) == 53
    assert sorted(flat) == list(range(53))
    assert max(len(batch) for batch in batches) - min(len(batch) for batch in batches) <= 1
    # A second epoch is a fresh permutation, not a replay of the first.
    assert list(sampler) != batches


def _tiny_batch(batch_size: int = 2, window: int = 4, temporal_dim: int = 14) -> dict:
    return {
        "x": torch.randn(batch_size, window, 4),
        "x_temporal": torch.randn(batch_size, window, temporal_dim),
        "target": torch.randn(batch_size, window, 4),
        "target_prices": torch.rand(batch_size, window, 4) + 1900.0,
        "target_prev_close": torch.rand(batch_size, window) + 1900.0,
        "target_ts": torch.arange(window).unsqueeze(0).repeat(batch_size, 1),
        "h1": torch.randn(batch_size, 8, 4),
        "h1_temporal": torch.randn(batch_size, 8, temporal_dim),
        "h4": torch.randn(batch_size, 4, 4),
        "h4_temporal": torch.randn(batch_size, 4, temporal_dim),
    }


def _config(family: str = "student_t") -> MultiTaskConfig:
    return MultiTaskConfig(
        d_model=32, n_layers=1, n_heads=2, d_ff=64, n_components=2, family=family,
        min_scale=0.01, init_df=6.0, dropout=0.0,
    )


def test_coordinate_calibration_scales_covariance_without_moving_component_means():
    loc = torch.tensor([[[[1.0, 2.0, 3.0, 4.0], [3.0, 4.0, 5.0, 6.0]]]])
    tril = torch.eye(4).repeat(1, 2, 1, 1)
    logits = torch.zeros(1, 1, 2)
    out = MixtureOutput(logits=logits, loc=loc, scale_tril=tril)
    center = out.mean().clone()
    _apply_coordinate_scales(out, [2.0, 0.5, 1.0, 1.5])
    assert torch.allclose(out.mean(), center)
    assert torch.allclose(out.loc, loc)
    assert torch.allclose(torch.diagonal(out.scale_tril, dim1=-2, dim2=-1)[..., 1],
                          0.5 * torch.ones(1, 1, 2))
    # Covariance becomes D Sigma D; component locations are unchanged and
    # correlations change by design, so we assert the exact transformation.
    factor = torch.tensor([2.0, 0.5, 1.0, 1.5])
    cov_before = tril[0, 0] @ tril[0, 0].T
    cov_after = out.scale_tril[0, 0] @ out.scale_tril[0, 0].T
    assert torch.allclose(cov_after, factor[:, None] * cov_before * factor[None, :])


def test_paired_bootstrap_delta_tracks_consistent_improvement():
    model = np.ones(120, dtype=np.float64)
    baseline = np.full(120, 2.0, dtype=np.float64)
    result = _moving_block_bootstrap_delta(model, baseline, block=12, seed=3, resamples=100)
    assert abs(result["estimate"] + 1.0) < 1e-12
    assert abs(result["low"] + 1.0) < 1e-12
    assert abs(result["high"] + 1.0) < 1e-12


def test_window_target_is_exactly_next_candle_and_has_no_parent_key():
    own = _tiny_series(rows=40)
    h1 = _tiny_series(rows=40, freq_minutes=60)
    h4 = _tiny_series(rows=40, freq_minutes=240)
    n = len(own.ts)
    series = {
        "own": own, "h1": h1, "h4": h4,
        "h1_index": np.full(n, len(h1.ts) - 1),
        "h4_index": np.full(n, len(h4.ts) - 1),
    }
    ds = WindowDataset(series, starts=np.array([10]), window=4, h1_context=8, h4_context=4, split="train", task="m5")
    batch = ds[0]
    assert not {"parent", "m15", "children", "parent_prices"} & set(batch)
    assert torch.allclose(batch["target"][:-1], batch["x"][1:])
    assert batch["target_prices"].shape == (4, 4)
    assert batch["h1"].shape == (8, 4)
    assert batch["h4"].shape == (4, 4)


def test_weekday_filter_is_utc_weekday_only():
    ts = np.array(["2026-01-05T00:00", "2026-01-10T00:00", "2026-01-11T00:00", "2026-01-12T00:00"], dtype="datetime64[m]")
    mask = _weekday(ts)
    assert mask.tolist() == [True, False, False, True]


def test_student_t_mixture_is_finite_and_samples_have_expected_shape():
    model = build_multitask_model(_config("student_t"), 14)
    batch = _tiny_batch()
    out = model.forward_task(batch, "m5")
    logp = sequence_log_prob(out, batch["target"])
    assert torch.isfinite(logp).all()
    assert out.df is not None and torch.isfinite(out.df).all()
    samples = out.sample_many(5)
    assert samples.shape == (2, 4, 5, 4)
    assert torch.isfinite(samples).all()


def test_gaussian_and_student_t_have_same_interface():
    batch = _tiny_batch()
    for family in ("gaussian", "student_t"):
        model = build_multitask_model(_config(family), 14)
        out = model.forward_task(batch, "m15")
        assert out.loc.shape == (2, 4, 2, 4)
        assert torch.isfinite(sequence_log_prob(out, batch["target"])).all()
        assert model.config_dict()["family"] == family


def test_target_is_never_used_by_forward_pass():
    model = build_multitask_model(_config(), 14)
    batch = _tiny_batch()
    out_a = model.forward_task(batch, "m5")
    changed = dict(batch)
    changed["target"] = torch.randn_like(batch["target"]) * 100.0
    changed["target_prices"] = torch.rand_like(batch["target_prices"]) * 1e6
    out_b = model.forward_task(changed, "m5")
    assert torch.equal(out_a.logits, out_b.logits)
    assert torch.equal(out_a.loc, out_b.loc)
    assert torch.equal(out_a.scale_tril, out_b.scale_tril)


def test_causal_prefix_cannot_see_later_inputs():
    model = build_multitask_model(_config(), 14)
    model.eval()
    batch = _tiny_batch()
    out_a = model.forward_task(batch, "m5")
    changed = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    changed["x"][:, 1:] = changed["x"][:, 1:] + 50.0
    out_b = model.forward_task(changed, "m5")
    # Position zero may only see x[:, 0] plus the frozen context prefix.
    assert torch.allclose(out_a.logits[:, 0], out_b.logits[:, 0], atol=1e-6)
    assert torch.allclose(out_a.loc[:, 0], out_b.loc[:, 0], atol=1e-6)
    assert not torch.allclose(out_a.loc[:, 1], out_b.loc[:, 1])


def test_each_loss_updates_only_its_own_head_and_both_update_shared_params():
    model = build_multitask_model(_config(), 14)
    batch = _tiny_batch()
    for task, other_task in (("m5", "m15"), ("m15", "m5")):
        model.zero_grad(set_to_none=True)
        out = model.forward_task(batch, task)
        loss = -sequence_log_prob(out, batch["target"]).mean()
        loss.backward()
        own = sum(float(p.grad.abs().sum()) for p in model.task_parameters(task) if p.grad is not None)
        other = sum(float(p.grad.abs().sum()) for p in model.task_parameters(other_task) if p.grad is not None)
        shared = sum(float(p.grad.abs().sum()) for p in model.shared_parameters() if p.grad is not None)
        assert own > 0.0
        assert other == 0.0
        assert shared > 0.0


def test_one_optimizer_updates_shared_trunk_and_both_heads():
    model = build_multitask_model(_config(), 14)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    batch = _tiny_batch()
    loss5 = -sequence_log_prob(model.forward_task(batch, "m5"), batch["target"]).mean()
    loss15 = -sequence_log_prob(model.forward_task(batch, "m15"), batch["target"]).mean()
    (loss5 + loss15).backward()
    optimizer.step()
    changed = [name for name, p in model.named_parameters() if not torch.equal(p, before[name])]
    assert any(name.startswith("trunk.") for name in changed)
    assert any(name.startswith("m5_head.") for name in changed)
    assert any(name.startswith("m15_head.") for name in changed)

def test_checkpoint_config_restores_probability_family():
    stored = MultiTaskConfig(family="gaussian", min_scale=0.05, n_components=4)
    restored = config_from_checkpoint({"model_config": stored.to_dict()}, MultiTaskConfig(family="student_t"))
    assert restored.family == "gaussian"
    assert restored.min_scale == 0.05
    assert restored.n_components == 4


def test_coordinate_factors_widen_underdispersed_intervals():
    rng = np.random.default_rng(11)
    center = np.zeros((4000, 4))
    sample = rng.normal(scale=0.5, size=(4000, 32, 4))
    actual = rng.normal(scale=1.8, size=(4000, 4))
    factors = _coordinate_factors(center, sample, actual)
    assert len(factors) == 4
    assert all(factor > 1.5 for factor in factors)


def test_dense_blocks_cover_each_eligible_target_once_and_shift_by_one():
    n = 12
    ts = np.datetime64("2026-01-05T00:00:00") + np.arange(n).astype("timedelta64[m]") * 5
    h1_index = np.full(n, 2, dtype=np.int64)
    h4_index = np.full(n, 1, dtype=np.int64)
    starts, lengths, stats = _dense_blocks(
        ts, h1_index, h4_index, window=4,
        split_start=ts[0], split_end=ts[-1] + np.timedelta64(1, "m"),
        minutes=5, weekday_only=False, h1_context=2, h4_context=1,
    )
    assert starts.tolist() == [0, 4, 8]
    assert lengths.tolist() == [4, 4, 3]
    assert stats["total_unique_supervised_targets"] == 11
    assert stats["duplicate_targets"] == 0
    assert stats["targets_excluded_insufficient_context"] == 1
    covered = np.concatenate([np.arange(s + 1, s + 1 + length) for s, length in zip(starts, lengths)])
    assert sorted(covered.tolist()) == list(range(1, 12))


def test_partial_block_mask_and_input_shift_are_exact():
    own = _tiny_series(rows=30)
    h1 = _tiny_series(rows=30, freq_minutes=60)
    h4 = _tiny_series(rows=30, freq_minutes=240)
    series = {
        "own": own, "h1": h1, "h4": h4,
        "h1_index": np.full(len(own.ts), len(h1.ts) - 1),
        "h4_index": np.full(len(own.ts), len(h4.ts) - 1),
    }
    ds = WindowDataset(series, starts=np.array([4]), window=6, h1_context=4, h4_context=2,
                       split="train", task="m5", target_lengths=np.array([3]))
    batch = ds[0]
    assert batch["target_mask"].tolist() == [True, True, True, False, False, False]
    assert torch.allclose(batch["target"][:3], torch.from_numpy(own.coords[5:8]).float())
    assert torch.allclose(batch["x"][:3], torch.from_numpy(own.coords[4:7]).float())
    assert torch.allclose(batch["target"][:2], batch["x"][1:3])
    assert torch.equal(batch["x"][3:], torch.zeros(3, 4))
    assert torch.equal(batch["target"][3:], torch.zeros(3, 4))


def test_gaussian_mixture_crps_matches_closed_form():
    sigma = torch.tensor([0.7, 1.1, 0.5, 1.3], dtype=torch.float64)
    value = torch.tensor([0.4, -0.2, 1.0, 0.3], dtype=torch.float64)
    output = MixtureOutput(
        logits=torch.zeros(1, 1, dtype=torch.float64),
        loc=torch.zeros(1, 1, 4, dtype=torch.float64),
        scale_tril=torch.diag(sigma).reshape(1, 1, 4, 4),
    )
    target = value.reshape(1, 1, 4)
    got = gaussian_mixture_crps(output, target)[0, 0]
    z = value / sigma
    phi = torch.exp(-0.5 * z.square()) / np.sqrt(2.0 * np.pi)
    expected = sigma * (z * (2.0 * 0.5 * (1.0 + torch.erf(z / np.sqrt(2.0))) - 1.0)
                        + 2.0 * phi - 1.0 / np.sqrt(np.pi))
    assert torch.allclose(got, expected, atol=1e-7, rtol=1e-7)


def test_encoded_nll_contains_normalizer_and_wick_jacobians():
    normalizer = Normalizer(mean=np.zeros(4), std=np.ones(4))
    output = MixtureOutput(
        logits=torch.zeros(1, 1),
        loc=torch.zeros(1, 1, 4),
        scale_tril=torch.eye(4).reshape(1, 1, 4, 4),
    )
    target = torch.zeros(1, 1, 4)
    got = encoded_candle_nll(output, target, torch.ones(1, 1, dtype=torch.bool), normalizer)
    logp = sequence_log_prob(output, target)
    expected = -logp + (torch.log(torch.sigmoid(torch.tensor(0.0))) * 2.0)
    assert torch.allclose(got, expected, atol=1e-6)


def test_diagonal_covariance_has_no_offdiagonal_terms():
    config = _config("gaussian")
    config.covariance = "diagonal"
    model = build_multitask_model(config, 14)
    out = model.forward_task(_tiny_batch(), "m5")
    offdiag = out.scale_tril - torch.diag_embed(torch.diagonal(out.scale_tril, dim1=-2, dim2=-1))
    assert torch.equal(offdiag, torch.zeros_like(offdiag))
    assert torch.isfinite(sequence_log_prob(out, _tiny_batch()["target"])).all()


def test_masked_loss_ignores_padded_target_values():
    normalizer = Normalizer(mean=np.zeros(4), std=np.ones(4))
    output = MixtureOutput(
        logits=torch.zeros(1, 2, 1),
        loc=torch.zeros(1, 2, 1, 4),
        scale_tril=torch.eye(4).reshape(1, 1, 1, 4, 4).repeat(1, 2, 1, 1, 1),
    )
    target = torch.zeros(1, 2, 4)
    mask = torch.tensor([[True, False]])
    first = encoded_candle_nll(output, target, mask, normalizer)
    changed = target.clone()
    changed[:, 1] = 1000.0
    second = encoded_candle_nll(output, changed, mask, normalizer)
    assert torch.allclose(first, second)


def test_calibration_split_is_chronological_and_target_disjoint():
    class Dummy:
        target_lengths = np.array([2, 3, 4, 5, 6])
        def __len__(self):
            return 5
        def __getitem__(self, item):
            return item

    fit, assess, meta = _chronological_split(Dummy(), fraction=0.6)
    assert list(fit.indices) == [0, 1, 2]
    assert list(assess.indices) == [3, 4]
    assert meta["fit_targets"] == 9
    assert meta["assessment_targets"] == 11
    assert meta["target_overlap"] == 0
