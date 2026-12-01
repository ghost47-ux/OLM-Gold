"""Evaluation for the independent M5/M15 multi-task model."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from olm.data.encoding import decode_model
from olm.evaluation.baselines import fit_ar1_pairs, predict_ar1
from olm.multitask.scoring import (
    common_candle_nll_values, encoded_candle_nll_values, gaussian_mixture_crps,
    masked_crps, masked_mean, price_space_nll_values,
)


def _moving_block_bootstrap(values: np.ndarray, block: int, seed: int = 7,
                             resamples: int = 400) -> dict:
    """Circular moving-block bootstrap CI for a chronological mean."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    n = len(values)
    if n < 2:
        return {"estimate": float(values.mean()) if n else float("nan"),
                "low": float("nan"), "high": float("nan"), "resamples": 0}
    block = max(1, min(int(block), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(resamples, n_blocks))
    offsets = np.arange(block)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    means = values[indices.reshape(resamples, -1)[:, :n]].mean(axis=1)
    return {
        "estimate": float(values.mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "block": int(block),
        "resamples": int(resamples),
    }


def _moving_block_bootstrap_delta(left: np.ndarray, right: np.ndarray, block: int,
                                    seed: int = 7, resamples: int = 400) -> dict:
    """Paired circular moving-block CI for mean(left - right)."""
    left = np.asarray(left, dtype=np.float64).reshape(-1)
    right = np.asarray(right, dtype=np.float64).reshape(-1)
    if len(left) != len(right):
        raise ValueError("paired bootstrap arrays must have equal length")
    n = len(left)
    if n < 2:
        return {"estimate": float("nan"), "low": float("nan"),
                "high": float("nan"), "resamples": 0}
    block = max(1, min(int(block), n))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(resamples, n_blocks))
    offsets = np.arange(block)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    sampled = indices.reshape(resamples, -1)[:, :n]
    means = (left[sampled] - right[sampled]).mean(axis=1)
    return {
        "estimate": float((left - right).mean()),
        "low": float(np.quantile(means, 0.025)),
        "high": float(np.quantile(means, 0.975)),
        "block": int(block),
        "resamples": int(resamples),
    }


def _variogram_rows(x: np.ndarray) -> np.ndarray:
    """Six pairwise absolute log-price contrasts for an (N,4) array.

    Price levels are non-stationary; log-price contrasts keep the score in
    comparable units across instruments and prevent a few large levels from
    dominating the mean.
    """
    log_x = np.log(np.maximum(x, 1e-12))
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    return np.stack([np.abs(log_x[:, i] - log_x[:, j]) for i, j in pairs], axis=-1)

COORDS = ("open", "high", "low", "close")


def decode_coords(normalizer, coords: np.ndarray, prev_close: np.ndarray,
                  normalized: bool = True) -> np.ndarray:
    values = np.asarray(coords, dtype=np.float64)
    raw = normalizer.inverse(values) if normalized else values
    return decode_model(raw, np.asarray(prev_close, dtype=np.float64))


def _positive_wicks(coords: torch.Tensor) -> torch.Tensor:
    positive = coords.clone()
    positive[..., 2:4] = F.softplus(coords[..., 2:4]) - 1e-8
    return positive


def _apply_coordinate_scales(out, factors) -> None:
    """Apply mean-preserving per-coordinate covariance calibration.

    Component locations and wick means are left unchanged; each Cholesky row is
    multiplied by its coordinate factor. The resulting covariance is D Sigma D,
    which keeps every component's mean and positive-definite Cholesky structure
    but intentionally changes marginal scales and correlations. For the
    structured head, Gamma shape is divided by s^2 and the rate is recomputed
    from the unchanged mean, so the wick mean is preserved and only its spread
    changes. This is a variance/interval calibration, not a refit of locations
    and not a change of variable, so no log-Jacobian is applied. An earlier
    experiment also scaled loc - mean; it degraded held-out NLL more than
    scale-only calibration without improving coverage, so it is not used.
    """
    if hasattr(out, "signed_tril"):
        out.coordinate_scales = torch.as_tensor(
            factors, dtype=out.signed_tril.dtype, device=out.signed_tril.device
        )
        return
    factor_tril = torch.as_tensor(factors, dtype=out.scale_tril.dtype, device=out.scale_tril.device)
    factor_tril = factor_tril.view(*([1] * (out.scale_tril.ndim - 2)), 4, 1)
    out.scale_tril = out.scale_tril * factor_tril


def fit_task_ar1(data, task: str) -> tuple[np.ndarray, np.ndarray]:
    """Fit one predeclared AR(1) per task on contiguous training target pairs."""
    own = data.arrays["5min" if task == "m5" else "15min"]
    boundary = np.datetime64(str(data.meta["boundaries"]["train_end"]).replace("+00:00", ""))
    minutes = 5 if task == "m5" else 15
    contiguous = (own.ts[1:] - own.ts[:-1]) == np.timedelta64(minutes, "m")
    mask = contiguous & (own.ts[1:] < boundary)
    if data.meta.get("weekday_only"):
        ts = own.ts.astype("datetime64[s]")
        dow = (ts.astype("datetime64[D]").astype(np.int64) + 3) % 7
        mask &= (dow[:-1] < 5) & (dow[1:] < 5)
    if int(mask.sum()) < 2:
        raise ValueError(f"not enough contiguous {task} training pairs for AR1")
    return fit_ar1_pairs(own.coords[:-1][mask], own.coords[1:][mask])


def _empty_accumulator() -> dict:
    return {
        "count": 0,
        "batches": 0,
        "nll_sum": 0.0,
        "nll_common_sum": 0.0,
        "nll_price_sum": 0.0,
        "mae_sum": 0.0,
        "mae_dom_sum": 0.0,
        "mae_persist_sum": 0.0,
        "mae_ar1_sum": 0.0,
        "crps_sum": 0.0,
        "crps_median_sum": 0.0,
        "crps_encoded_sum": 0.0,
        "energy_sum": 0.0,
        "variogram_sum": 0.0,
        "cov50_sum": 0.0,
        "cov90_sum": 0.0,
        "joint50_sum": 0.0,
        "joint90_sum": 0.0,
        "width50_sum": 0.0,
        "width90_sum": 0.0,
        "width50_median_sum": 0.0,
        "width90_median_sum": 0.0,
        "pit_sum": 0.0,
        "scale_sum": 0.0,
        "scale_min": float("inf"),
        "scale_max": 0.0,
        "weight_min": 1.0,
        "weight_max": 0.0,
        "condition_max": 0.0,
        "entropy_sum": 0.0,
        "df_sum": 0.0,
    }


def evaluate_task(model, loader: Iterable, normalizer, task: str, ar1,
                  samples: int = 64, device: str = "cpu", seed: int = 7,
                  covariance_scale: float = 1.0,
                  coordinate_scales: list[float] | None = None,
                  return_per_observation: bool = False) -> dict:
    """Evaluate one task after the normalizer and wick Jacobians are applied.

    All metrics are weighted by valid targets, not by windows.  This matters
    because the final dense block of a chronological run can be partial.
    """
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    acc = _empty_accumulator()
    per_coord_cov50 = np.zeros(4, dtype=np.float64)
    per_coord_cov90 = np.zeros(4, dtype=np.float64)
    per_coord_pit = np.zeros(4, dtype=np.float64)
    crps_values: list[np.ndarray] = []
    nll_rows: list[np.ndarray] = []
    nll_common_rows: list[np.ndarray] = []
    mae_rows: list[np.ndarray] = []
    mae_persist_rows: list[np.ndarray] = []
    mae_ar1_rows: list[np.ndarray] = []
    cov50_rows: list[np.ndarray] = []
    cov90_rows: list[np.ndarray] = []
    crps_rows: list[np.ndarray] = []
    crps_encoded_rows: list[np.ndarray] = []
    energy_rows: list[np.ndarray] = []
    variogram_score_rows: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            target = batch["target"].to(device)
            b, t = target.shape[:2]
            mask = batch.get("target_mask")
            if mask is None:
                mask = torch.ones((b, t), dtype=torch.bool)
            mask = mask.reshape(b * t).to(dtype=torch.bool)
            mask_bt = mask.reshape(b, t)
            mask_device = mask_bt.to(device)
            valid = mask.cpu().numpy().astype(bool)
            n_valid = int(valid.sum())
            if n_valid == 0:
                continue
            out = model.forward_task(batch, task)
            if coordinate_scales is not None:
                _apply_coordinate_scales(out, coordinate_scales)
            elif covariance_scale != 1.0 and hasattr(out, "scale_tril"):
                # Scalar covariance diagnostic; coordinate calibration below is
                # the mean-preserving transform used for reports.
                out.scale_tril = out.scale_tril * float(covariance_scale)
            nll_values = encoded_candle_nll_values(out, target, normalizer)
            nll_encoded = masked_mean(nll_values, mask_device)
            nll_common_values = common_candle_nll_values(out, target, normalizer)
            nll_common = masked_mean(nll_common_values, mask_device)
            if hasattr(out, "marginal_crps"):
                raw_for_crps = target * torch.as_tensor(
                    normalizer.std, dtype=target.dtype, device=target.device
                ) + torch.as_tensor(normalizer.mean, dtype=target.dtype, device=target.device)
                crps_encoded = masked_mean(
                    out.marginal_crps(_positive_wicks(raw_for_crps)).mean(dim=-1), mask_device
                )
            else:
                crps_encoded = masked_crps(out, target, mask_device)
            nll_price = masked_mean(
                price_space_nll_values(out, target, batch["target_prices"].to(device), normalizer),
                mask_device,
            )
            mean = out.mean().reshape(b * t, 4)
            dominant = out.dominant_mean().reshape(b * t, 4)
            sam = out.sample_many(samples, generator=generator).reshape(b * t, samples, 4)
            flat_prev = batch["target_prev_close"].reshape(b * t).to(device)
            actual_all = batch["target_prices"].reshape(b * t, 4).cpu().numpy()
            prev_all = flat_prev.cpu().numpy()
            structured = hasattr(out, "signed_tril")
            mean_all = decode_coords(normalizer, mean.cpu().numpy(), prev_all,
                                     normalized=not structured)
            dom_all = decode_coords(normalizer, dominant.cpu().numpy(), prev_all,
                                    normalized=not structured)
            sample_all = decode_coords(normalizer, sam.cpu().numpy(), prev_all[:, None],
                                       normalized=not structured)
            prev_coords_all = batch["x"].reshape(b * t, 4).cpu().numpy()
            ar1_all = decode_coords(normalizer, predict_ar1(ar1, prev_coords_all), prev_all)
            actual = actual_all[valid]
            prev = prev_all[valid]
            mean_prices = mean_all[valid]
            dom_prices = dom_all[valid]
            sample_prices = sample_all[valid]
            ar1_prices = ar1_all[valid]
            persist = np.repeat(prev[:, None], 4, axis=1)
            acc["count"] += n_valid
            acc["batches"] += 1
            acc["nll_sum"] += float(nll_encoded.item()) * n_valid
            acc["nll_common_sum"] += float(nll_common.item()) * n_valid
            acc["nll_price_sum"] += float(nll_price.item()) * n_valid
            acc["crps_encoded_sum"] += float(crps_encoded.item()) * n_valid
            mae_row = np.abs(mean_prices - actual).mean(axis=1)
            mae_persist_row = np.abs(persist - actual).mean(axis=1)
            mae_ar1_row = np.abs(ar1_prices - actual).mean(axis=1)
            acc["mae_sum"] += float(mae_row.sum())
            mae_rows.append(mae_row)
            mae_persist_rows.append(mae_persist_row)
            mae_ar1_rows.append(mae_ar1_row)
            nll_rows.append(nll_values[mask_device].detach().cpu().numpy())
            nll_common_rows.append(nll_common_values[mask_device].detach().cpu().numpy())
            if hasattr(out, "marginal_crps"):
                raw_coords = target * torch.as_tensor(
                    normalizer.std, dtype=target.dtype, device=target.device
                ) + torch.as_tensor(normalizer.mean, dtype=target.dtype, device=target.device)
                crps_encoded_rows.append(
                    out.marginal_crps(_positive_wicks(raw_coords)).mean(dim=-1).reshape(-1)[valid]
                )
            else:
                crps_encoded_rows.append(
                    gaussian_mixture_crps(out, target).mean(dim=-1).reshape(-1)[valid]
                )
            acc["mae_dom_sum"] += float(np.abs(dom_prices - actual).mean(axis=1).sum())
            acc["mae_persist_sum"] += float(np.abs(persist - actual).mean(axis=1).sum())
            acc["mae_ar1_sum"] += float(np.abs(ar1_prices - actual).mean(axis=1).sum())
            lo50, hi50 = np.quantile(sample_prices, [0.25, 0.75], axis=1)
            lo90, hi90 = np.quantile(sample_prices, [0.05, 0.95], axis=1)
            inside50 = (actual >= lo50) & (actual <= hi50)
            inside90 = (actual >= lo90) & (actual <= hi90)
            # Marginal coverage and width are averaged over the four OHLC
            # coordinates, then accumulated over targets.
            acc["cov50_sum"] += float(inside50.mean(axis=1).sum())
            acc["cov90_sum"] += float(inside90.mean(axis=1).sum())
            acc["joint50_sum"] += float(inside50.all(axis=1).sum())
            acc["joint90_sum"] += float(inside90.all(axis=1).sum())
            acc["width50_sum"] += float((hi50 - lo50).mean(axis=1).sum())
            acc["width90_sum"] += float((hi90 - lo90).mean(axis=1).sum())
            acc["width50_median_sum"] += float(np.median(hi50 - lo50))
            acc["width90_median_sum"] += float(np.median(hi90 - lo90))
            cov50_rows.append(inside50.mean(axis=1))
            cov90_rows.append(inside90.mean(axis=1))
            per_coord_cov50 += inside50.sum(axis=0)
            per_coord_cov90 += inside90.sum(axis=0)
            pit = (sample_prices < actual[:, None, :]).mean(axis=1)
            per_coord_pit += pit.sum(axis=0)
            acc["pit_sum"] += float(pit.mean(axis=1).sum())
            sorted_s = np.sort(sample_prices, axis=1)
            n_s = sorted_s.shape[1]
            coeff = (2.0 * np.arange(n_s) - n_s + 1.0)
            pair_sum = (sorted_s * coeff[None, :, None]).sum(axis=1)
            crps = np.abs(sample_prices - actual[:, None, :]).mean(axis=1) - pair_sum / (n_s * n_s)
            crps_values.append(crps.reshape(-1))
            crps_rows.append(crps.mean(axis=1))
            acc["crps_sum"] += float(crps.mean(axis=1).sum())
            acc["crps_median_sum"] += float(np.median(crps))
            # Joint proper scores in price space, using the same fixed sample set.
            sample_t = torch.as_tensor(sample_prices, dtype=torch.float64)
            actual_t = torch.as_tensor(actual, dtype=torch.float64)
            energy = torch.linalg.vector_norm(sample_t - actual_t[:, None, :], dim=-1).mean(dim=1)
            # Exclude self-pairs from E||X-X'|| so the energy score is the
            # unbiased finite-sample proper score rather than a downward-biased
            # version that includes S zero diagonal distances.
            n_sample = sample_t.shape[1]
            pair_distance = torch.cdist(sample_t, sample_t).sum(dim=(1, 2)) / (n_sample * (n_sample - 1))
            energy -= 0.5 * pair_distance
            acc["energy_sum"] += float(energy.sum())
            energy_rows.append(energy.numpy())
            variogram_actual = _variogram_rows(actual)
            variogram_sample = np.stack(
                [_variogram_rows(sample_prices[:, i, :]) for i in range(sample_prices.shape[1])],
                axis=1,
            ).mean(axis=1)
            variogram = ((variogram_sample - variogram_actual) ** 2).mean(axis=1)
            acc["variogram_sum"] += float(variogram.sum())
            variogram_score_rows.append(variogram)
            probs_all = out.component_probs().reshape(b * t, -1)
            tril = out.signed_tril if hasattr(out, "signed_tril") else out.scale_tril
            scales_all = torch.diagonal(tril, dim1=-2, dim2=-1).reshape(b * t, -1)
            probs = probs_all[mask_device.reshape(-1)]
            scales = scales_all[mask_device.reshape(-1)]
            acc["scale_sum"] += float(scales.mean().item()) * n_valid
            acc["scale_min"] = min(acc["scale_min"], float(scales.min().item()))
            acc["scale_max"] = max(acc["scale_max"], float(scales.max().item()))
            acc["weight_min"] = min(acc["weight_min"], float(probs.min().item()))
            acc["weight_max"] = max(acc["weight_max"], float(probs.max().item()))
            condition = torch.linalg.cond(
                tril.reshape(b * t, -1, tril.shape[-2], tril.shape[-1])[mask_device.reshape(-1)]
            )
            acc["condition_max"] = max(acc["condition_max"], float(condition.max().item()))
            acc["entropy_sum"] += float((-(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)).sum().item())
            if out.df is not None:
                acc["df_sum"] += float(out.df.reshape(b * t)[mask_device.reshape(-1)].sum().item())
    n = max(1, acc["count"])
    block_length = 32 if task == "m5" else 16
    mae_values = np.concatenate(mae_rows) if mae_rows else np.empty(0)
    mae_persist_values = np.concatenate(mae_persist_rows) if mae_persist_rows else np.empty(0)
    mae_ar1_values = np.concatenate(mae_ar1_rows) if mae_ar1_rows else np.empty(0)
    result = {
        "task": task,
        "covariance_scale": float(covariance_scale),
        "coordinate_scales": coordinate_scales,
        "count": int(acc["count"]),
        "batches": int(acc["batches"]),
        "nll": acc["nll_sum"] / n,
        "nll_encoded_candle": acc["nll_sum"] / n,
        "nll_common": acc["nll_common_sum"] / n,
        "nll_price_space": acc["nll_price_sum"] / n,
        "mae": acc["mae_sum"] / n,
        "mae_dominant": acc["mae_dom_sum"] / n,
        "mae_persistence": acc["mae_persist_sum"] / n,
        "mae_ar1": acc["mae_ar1_sum"] / n,
        "crps": acc["crps_sum"] / n,
        "crps_median": float(np.median(np.concatenate(crps_values))) if crps_values else float("nan"),
        "crps_mean": acc["crps_sum"] / n,
        "crps_encoded": acc["crps_encoded_sum"] / n,
        "energy_score": acc["energy_sum"] / n,
        "variogram_score": acc["variogram_sum"] / n,
        "bootstrap_95": {
            name: _moving_block_bootstrap(
                np.concatenate(rows), block, seed=seed + 97, resamples=400,
            )
            for name, rows, block in (
                ("nll", nll_rows, block_length),
                ("nll_common", nll_common_rows, block_length),
                ("crps", crps_rows, block_length),
                ("crps_encoded", crps_encoded_rows, block_length),
                ("mae", mae_rows, block_length),
                ("coverage_50", cov50_rows, block_length),
                ("coverage_90", cov90_rows, block_length),
                ("energy", energy_rows, block_length),
                ("variogram", variogram_score_rows, block_length),
            )
        },
        "bootstrap_mae_delta_95": {
            "model_minus_persistence": _moving_block_bootstrap_delta(
                mae_values, mae_persist_values, block_length, seed=seed + 197, resamples=400,
            ),
            "model_minus_ar1": _moving_block_bootstrap_delta(
                mae_values, mae_ar1_values, block_length, seed=seed + 197, resamples=400,
            ),
        },
        "coverage_50": acc["cov50_sum"] / n,
        "coverage_90": acc["cov90_sum"] / n,
        "joint_coverage_50": acc["joint50_sum"] / n,
        "joint_coverage_90": acc["joint90_sum"] / n,
        "width_50": acc["width50_median_sum"] / max(1, acc["batches"]),
        "width_90": acc["width90_median_sum"] / max(1, acc["batches"]),
        "width_50_mean": acc["width50_sum"] / n,
        "width_90_mean": acc["width90_sum"] / n,
        "pit_mean": acc["pit_sum"] / n,
        "mean_scale": acc["scale_sum"] / n,
        "min_scale": acc["scale_min"],
        "max_scale": acc["scale_max"],
        "min_component_weight": acc["weight_min"],
        "max_component_weight": acc["weight_max"],
        "max_condition_number": acc["condition_max"],
        "component_entropy": acc["entropy_sum"] / n,
        "mean_df": acc["df_sum"] / n if acc["df_sum"] else None,
        "per_coordinate": {
            "coverage_50": (per_coord_cov50 / n).tolist(),
            "coverage_90": (per_coord_cov90 / n).tolist(),
            "pit": (per_coord_pit / n).tolist(),
            "names": list(COORDS),
        },
    }
    if return_per_observation:
        # Chronological, target-weighted arrays for paired model comparisons.
        # Every valid target appears exactly once, in loader order.
        result["per_observation"] = {
            "nll": np.concatenate(nll_rows) if nll_rows else np.empty(0),
            "nll_common": np.concatenate(nll_common_rows) if nll_common_rows else np.empty(0),
            "crps": np.concatenate(crps_rows) if crps_rows else np.empty(0),
            "crps_encoded": np.concatenate(crps_encoded_rows) if crps_encoded_rows else np.empty(0),
            "mae": mae_values,
            "mae_persistence": mae_persist_values,
            "mae_ar1": mae_ar1_values,
            "coverage_50": np.concatenate(cov50_rows) if cov50_rows else np.empty(0),
            "coverage_90": np.concatenate(cov90_rows) if cov90_rows else np.empty(0),
            "energy": np.concatenate(energy_rows) if energy_rows else np.empty(0),
            "variogram": np.concatenate(variogram_score_rows) if variogram_score_rows else np.empty(0),
        }
    return result