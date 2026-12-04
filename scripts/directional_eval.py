"""Directional intelligence and free-running autoregressive evaluation.

Measures what the frozen structured model actually learned about conditional
price-action relationships:

  teacher  - teacher-forced one-step directional evaluation on the validation
             selection partition (exact analytic probabilities from the signed
             mixture), with persistence/majority/AR(1) baselines.
  freerun  - free-running autoregressive generation: only actual candles up to
             the forecast origin enter the context; generated candles are fed
             back recursively. Horizon-wise directional accuracy, path
             structure, whole-path distributional metrics, and causal
             baselines at exactly matched origins.
  charts   - representative fan charts and probability-evolution plots with a
             reproducible regime-based selection rule (successes and failures).

No training, no architecture change, no test-partition access, no calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from olm.config import Config
from olm.data.calendar import TemporalFeatures
from olm.data.encoding import decode_model
from olm.evaluation.class_baselines import majority_class, majority_class_accuracy
from olm.models.structured_head import StructuredMixtureOutput
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.directional import (
    DIRECTIONAL_TOL,
    actual_direction_labels,
    binary_scores,
    classification_metrics,
    directional_probabilities,
    origin_regime_labels,
    path_energy_score,
    path_variogram_score,
    run_lengths,
    summarize_paths,
    transition_frequencies,
    wick_structure_metrics,
)

OUT_DIR = Path("artifacts/reports/directional")
CHECKPOINT_DEFAULT = (
    "artifacts/multitask_continuation/runs/cont_s4w4_seed7_resume-20261203T092159Z/"
    "checkpoints/best_continued.pt"
)
HORIZONS = {"m5": [1, 2, 3, 6, 12, 24], "m15": [1, 2, 4, 8, 16]}
H_MAX = {"m5": 24, "m15": 16}
SCENARIOS = 128
CHART_SCENARIOS = 256
N_ORIGINS = 96
SEED = 11
TASKS = ("m5", "m15")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("teacher", "freerun", "baselines", "charts"))
    parser.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--scenarios", type=int, default=SCENARIOS)
    parser.add_argument("--origins", type=int, default=N_ORIGINS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    return parser.parse_args(argv)


def load_model_and_data(checkpoint: str, threads: int):
    torch.set_num_threads(max(1, threads))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    source = Path(checkpoint).resolve()
    payload = torch.load(source, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(
        payload,
        base=MultiTaskConfig(data_root="data"),
        data_root="data",
        out_root="artifacts/reports/directional",
        run_name="directional_eval",
        threads=threads,
        eval_samples=8,
        epochs=10_000,
        max_steps=0,
        log_every=1,
        checkpoint_every_steps=1,
        patience=10_000,
    )
    from olm.multitask.model import build_multitask_model

    data = load_multitask_data(config)
    model = build_multitask_model(config, data.meta["temporal_dim"])
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, data, source, payload


# ---------------------------------------------------------------------------
# Teacher-forced directional evaluation
# ---------------------------------------------------------------------------

def run_teacher(model, data, out_dir: Path, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for task in TASKS:
        started = time.perf_counter()
        dataset = data.datasets["val"][task]
        # The table covers ALL validation targets so the free-running matched
        # reference can look up any origin+horizon pair; summary statistics are
        # restricted to the selection partition (established protocol).
        loader = DataLoader(dataset, batch_size=16, shuffle=False, drop_last=False, num_workers=0)
        own = data.arrays["5min" if task == "m5" else "15min"]
        block_starts = dataset.starts
        selection_blocks = int(data.meta["validation_partitions"]["val"][task]["selection_blocks"])
        rows = {
            "p_body_bull": [], "p_body_bear": [], "p_body_flat": [],
            "p_cc_up": [], "p_cc_down": [], "p_cc_flat": [],
            "mean_cc": [], "sd_cc": [],
            "body_actual": [], "cc_actual": [], "body_log": [], "cc_log": [],
            "target_ts": [], "prev_close": [], "origin_close": [], "block_id": [],
        }
        batch_id = 0
        with torch.no_grad():
            for batch in loader:
                target = batch["target"]
                b, w = target.shape[:2]
                mask = batch["target_mask"].reshape(b, w).cpu().numpy().astype(bool)
                out = model.forward_task(batch, task)
                flat = out._flattened()
                probs = directional_probabilities(flat)
                prices = batch["target_prices"].reshape(b * w, 4).cpu().numpy()
                prev = batch["target_prev_close"].reshape(b * w).cpu().numpy()
                ts = batch["target_ts"].reshape(b * w).cpu().numpy()
                labels = actual_direction_labels(prices, prev)
                for key in ("p_body_bull", "p_body_bear", "p_body_flat",
                            "p_cc_up", "p_cc_down", "p_cc_flat", "mean_cc", "sd_cc"):
                    values = probs.__dict__[key].detach().cpu().numpy().reshape(b, w)
                    rows[key].append(values[mask])
                for key in ("body", "cc", "body_log", "cc_log"):
                    rows[f"{key}_actual" if key in ("body", "cc") else key].append(
                        labels[key].reshape(b, w)[mask]
                    )
                rows["target_ts"].append(ts.reshape(b, w)[mask])
                rows["prev_close"].append(prev.reshape(b, w)[mask])
                rows["origin_close"].append(prev.reshape(b, w)[mask])  # origin close == previous close
                rows["block_id"].append(
                    np.broadcast_to(np.arange(batch_id * 16, batch_id * 16 + b)[:, None], (b, w))[mask]
                )
                batch_id += 1
        stacked = {k: np.concatenate(v) for k, v in rows.items()}
        stacked["in_selection"] = (stacked["block_id"] < selection_blocks).astype(np.int8)
        # Absolute candle indices via timestamp lookup. The dataset stores
        # target timestamps as epoch SECONDS (datetime64[s]); own.ts is
        # datetime64[ns], so convert to the same seconds resolution first.
        ts_seconds = own.ts.astype("datetime64[s]").astype(np.int64)
        order = np.argsort(ts_seconds)
        sorted_ts = ts_seconds[order]
        candle_index = order[np.searchsorted(sorted_ts, stacked["target_ts"])]
        if not np.all(own.ts.astype("datetime64[s]").astype(np.int64)[candle_index] == stacked["target_ts"]):
            raise RuntimeError("teacher target timestamp lookup failed")
        stacked["candle_index"] = candle_index
        stacked["close_actual"] = own.prices[candle_index, 3]
        np.savez_compressed(out_dir / f"teacher_{task}.npz", **stacked)

        # Class labels and baselines on exactly the same targets.
        tol = DIRECTIONAL_TOL
        pred_body = np.where(
            stacked["p_body_bull"] > np.maximum(stacked["p_body_bear"], stacked["p_body_flat"]), 1,
            np.where(stacked["p_body_bear"] > stacked["p_body_flat"], -1, 0),
        ).astype(np.int8)
        pred_cc = np.where(
            stacked["p_cc_up"] > np.maximum(stacked["p_cc_down"], stacked["p_cc_flat"]), 1,
            np.where(stacked["p_cc_down"] > stacked["p_cc_flat"], -1, 0),
        ).astype(np.int8)
        body_actual = stacked["body_actual"].astype(np.int8)
        cc_actual = stacked["cc_actual"].astype(np.int8)

        prev_prices = own.prices[candle_index - 1]
        prev2_prices = own.prices[candle_index - 2]
        prev_body = np.log(prev_prices[:, 3] / prev_prices[:, 0])
        persist_body = np.where(prev_body > tol, 1, np.where(prev_body < -tol, -1, 0))
        prev_cc = np.log(prev_prices[:, 3] / prev2_prices[:, 3])
        persist_cc = np.where(prev_cc > tol, 1, np.where(prev_cc < -tol, -1, 0))

        train_mask = own.ts < np.datetime64(
            str(data.meta["boundaries"]["train_end"]).replace("+00:00", "")
        )
        train_labels = actual_direction_labels(own.prices[train_mask], own.prev_close[train_mask])
        majority_body = int(np.bincount(train_labels["body"] + 1, minlength=3).argmax()) - 1
        majority_cc = int(np.bincount(train_labels["cc"] + 1, minlength=3).argmax()) - 1
        # Distribution-level no-skill reference: the majority class of the
        # ACTUAL evaluation labels. This is the honest ceiling for a
        # class-frequency argument (audit 2026-12: the train majority was
        # 'flat', but flat is under-represented on the selection partition,
        # so the causal constant baseline understates the no-skill level).

        # AR(1) fitted on the training partition only; the forecast for target
        # t uses the actual observed value at t-1 (all an AR(1) may know).
        ar1_cc = fit_scalar_ar1(own, data, polarity=False)
        ar1_body = fit_scalar_ar1(own, data, polarity=True)
        prev_cc_series = np.log(own.prices[candle_index - 1, 3] / own.prices[candle_index - 2, 3])
        prev_body_series = np.log(own.prices[candle_index - 1, 3] / own.prices[candle_index - 1, 0])
        ar1_cc_pred = ar1_cc["intercept"] + ar1_cc["slope"] * prev_cc_series
        ar1_body_pred = ar1_body["intercept"] + ar1_body["slope"] * prev_body_series
        ar1_cc_lab = np.where(ar1_cc_pred > tol, 1, np.where(ar1_cc_pred < -tol, -1, 0)).astype(np.int8)
        ar1_body_lab = np.where(ar1_body_pred > tol, 1, np.where(ar1_body_pred < -tol, -1, 0)).astype(np.int8)

        def metrics(predicted, actual):
            return classification_metrics(predicted, actual)

        elapsed = time.perf_counter() - started
        sel = stacked["in_selection"].astype(bool)
        results[task] = {
            "n_targets": int(sel.sum()),
            "n_val_targets_total": int(len(body_actual)),
            "n_blocks": int(len(block_starts)),
            "tolerance_log": tol,
            "tolerance_note": "|log return| <= 2e-4 (~0.02% of price)",
            "body": {
                "model": metrics(pred_body[sel], body_actual[sel]),
                "persistence": metrics(persist_body.astype(np.int8)[sel], body_actual[sel]),
                "majority": metrics(np.full(int(sel.sum()), majority_body, np.int8), body_actual[sel]),
                "ar1": metrics(ar1_body_lab.astype(np.int8)[sel], body_actual[sel]),
                "train_class_distribution": {str(k): int(v) for k, v in
                                             zip((-1, 0, 1), np.bincount(train_labels["body"] + 1, minlength=3))},
            },
            "cc": {
                "model": metrics(pred_cc[sel], cc_actual[sel]),
                "persistence": metrics(persist_cc.astype(np.int8)[sel], cc_actual[sel]),
                "majority": metrics(np.full(int(sel.sum()), majority_cc, np.int8), cc_actual[sel]),
                "ar1": metrics(ar1_cc_lab[sel], cc_actual[sel]),
                "train_class_distribution": {str(k): int(v) for k, v in
                                             zip((-1, 0, 1), np.bincount(train_labels["cc"] + 1, minlength=3))},
            },
            "probability_scores": {
                "cc_up": binary_scores(stacked["p_cc_up"][sel], (cc_actual[sel] == 1).astype(float)),
                "cc_down": binary_scores(stacked["p_cc_down"][sel], (cc_actual[sel] == -1).astype(float)),
                "body_bull": binary_scores(stacked["p_body_bull"][sel], (body_actual[sel] == 1).astype(float)),
                "ternary_log_loss_body": float(ternary_log_loss_sel(stacked, "p_body", body_actual, sel)),
                "ternary_log_loss_cc": float(ternary_log_loss_sel(stacked, "p_cc", cc_actual, sel)),
            },
            "magnitude": magnitude_metrics(stacked, sel),
            "runtime_seconds": elapsed,
        }
        print(f"[teacher] {task}: n={results[task]['n_targets']} "
              f"body_acc={results[task]['body']['model']['accuracy']:.4f} "
              f"cc_acc={results[task]['cc']['model']['accuracy']:.4f} "
              f"({elapsed:.0f}s)", flush=True)
    (out_dir / "teacher_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def ternary_log_loss_sel(stacked: dict, prefix: str, actual: np.ndarray, sel: np.ndarray) -> float:
    # prefix 'p_body' -> p_body_bull/bear/flat; prefix 'p_cc' -> p_cc_up/down/flat
    names = {"p_body": ("bull", "bear", "flat"), "p_cc": ("up", "down", "flat")}[prefix]
    p = {1: stacked[f"{prefix}_{names[0]}"][sel], -1: stacked[f"{prefix}_{names[1]}"][sel],
         0: stacked[f"{prefix}_{names[2]}"][sel]}
    y = actual[sel]
    total = np.zeros(len(y))
    for cls, prob in p.items():
        pp = np.clip(prob, 1e-12, 1.0)
        total += (y == cls) * (-np.log(pp))
    return float(total.mean())


def magnitude_metrics(stacked: dict, sel: np.ndarray) -> dict:
    """Signed close-to-close return error and USD displacement error."""
    pred_close = stacked["prev_close"][sel] * np.exp(stacked["mean_cc"][sel])
    actual_close = stacked["close_actual"][sel]
    error = pred_close - actual_close
    actual_cc = stacked["cc_log"][sel]
    correct_sign = np.sign(stacked["mean_cc"][sel]) == np.sign(actual_cc)
    nonzero = actual_cc != 0
    return {
        "n": int(len(error)),
        "mae_usd": float(np.abs(error).mean()),
        "mean_signed_error_usd": float(error.mean()),
        "mae_log_return": float(np.abs(stacked["mean_cc"][sel] - actual_cc).mean()),
        "persistence_mae_usd": float(np.abs(stacked["prev_close"][sel] - actual_close).mean()),
        "mae_when_direction_correct": float(np.abs(error[correct_sign & nonzero]).mean()) if (correct_sign & nonzero).any() else float("nan"),
        "mae_when_direction_wrong": float(np.abs(error[~correct_sign & nonzero]).mean()) if (~correct_sign & nonzero).any() else float("nan"),
        "direction_correct_rate": float(correct_sign[nonzero].mean()) if nonzero.any() else float("nan"),
    }


def fit_scalar_ar1(own, data, polarity: bool) -> dict:
    """Scalar AR(1) fitted on contiguous weekday training pairs only.

    Returns the fitted intercept/slope. The forecast for any target t is
    intercept + slope * series[t-1], where series[t-1] is the actual observed
    value at t-1 (all an AR(1) may know). For returns, series[t] =
    ln(C_t / C_{t-1}) (length N-1, aligned to candles 1..N-1); for bodies,
    series[t] = ln(C_t / O_t) (length N, aligned to all candles).
    """
    ts = own.ts.astype("datetime64[s]")
    diffs = np.diff(ts).astype("timedelta64[s]").astype(np.int64)
    minutes = int(np.median(diffs)) // 60
    expected = minutes * 60
    boundary = np.datetime64(str(data.meta["boundaries"]["train_end"]).replace("+00:00", ""))
    dow = (ts.astype("datetime64[D]").astype(np.int64) + 3) % 7
    weekday = dow < 5
    prices = own.prices
    if polarity:
        series = np.log(prices[:, 3] / prices[:, 0])  # body of candle t
        contig = diffs == expected  # candle t-1 -> t contiguous, length N-1
        mask = contig & weekday[:-1] & weekday[1:] & (ts[1:] < boundary)
        x_prev, x_next = series[:-1][mask], series[1:][mask]
    else:
        series = np.log(prices[1:, 3] / prices[:-1, 3])  # return of candle t (len N-1)
        contig = (ts[2:] - ts[1:-1]).astype("timedelta64[s]").astype(np.int64) == expected
        mask = contig & weekday[1:-1] & weekday[2:] & (ts[2:] < boundary)
        x_prev, x_next = series[:-1][mask], series[1:][mask]
    if len(x_prev) < 2:
        raise ValueError("not enough contiguous training pairs for scalar AR(1)")
    design = np.stack([np.ones(len(x_prev)), x_prev], axis=1)
    coef, *_ = np.linalg.lstsq(design, x_next, rcond=None)
    return {"intercept": float(coef[0]), "slope": float(coef[1]), "n_train": int(mask.sum())}


# ---------------------------------------------------------------------------
# Free-running autoregressive generation
# ---------------------------------------------------------------------------

def last_position_output(out) -> StructuredMixtureOutput:
    """StructuredMixtureOutput for the final window position (B rows)."""
    return StructuredMixtureOutput(
        hidden=out.hidden[:, -1],
        signed_logits=out.signed_logits[:, -1],
        signed_loc=out.signed_loc[:, -1],
        signed_tril=out.signed_tril[:, -1],
        u_net=out.u_net, d_net=out.d_net,
        wick_components=out.wick_components,
        wick_mean_init=out.wick_mean_init,
        min_shape=out.min_shape,
        wick_mean_multiplier=out.wick_mean_multiplier,
        wick_shape_offset=out.wick_shape_offset,
    )


def contiguous_future_mask(own_ts: np.ndarray, origins: np.ndarray, horizon: int,
                           minutes: int, val_end: np.datetime64) -> np.ndarray:
    """Origins whose next `horizon` candles are contiguous actuals within val."""
    expected = np.timedelta64(minutes * 60, "s")
    ok = np.ones(len(origins), dtype=bool)
    for k in range(1, horizon + 1):
        idx = origins + k
        ok &= idx < len(own_ts)
        ok &= (own_ts[np.minimum(idx, len(own_ts) - 1)] - own_ts[np.minimum(idx - 1, len(own_ts) - 1)]) == expected
        ok &= own_ts[np.minimum(idx, len(own_ts) - 1)] < val_end
    return ok


def build_scenario_batch(own, h1_arr, h4_arr, h1_index, h4_index, t0: int,
                         window: int, h1c: int, h4c: int, scenarios: int,
                         temporal: TemporalFeatures):
    x = torch.from_numpy(own.coords[t0 - window + 1: t0 + 1]).float()
    xt = torch.from_numpy(own.temporal[t0 - window + 1: t0 + 1]).float()
    j1 = int(h1_index[t0])
    j4 = int(h4_index[t0])
    h1x = torch.from_numpy(h1_arr.coords[j1 - h1c + 1: j1 + 1]).float()
    h1t = torch.from_numpy(h1_arr.temporal[j1 - h1c + 1: j1 + 1]).float()
    h4x = torch.from_numpy(h4_arr.coords[j4 - h4c + 1: j4 + 1]).float()
    h4t = torch.from_numpy(h4_arr.temporal[j4 - h4c + 1: j4 + 1]).float()
    batch = {
        "x": x.unsqueeze(0).expand(scenarios, -1, -1),
        "x_temporal": xt.unsqueeze(0).expand(scenarios, -1, -1),
        "h1": h1x.unsqueeze(0).expand(scenarios, -1, -1),
        "h1_temporal": h1t.unsqueeze(0).expand(scenarios, -1, -1),
        "h4": h4x.unsqueeze(0).expand(scenarios, -1, -1),
        "h4_temporal": h4t.unsqueeze(0).expand(scenarios, -1, -1),
    }
    return batch


WICK_CONTEXT_LIMITS = (-2.5, 3.0)


def clamp_wick_context(normalized: torch.Tensor, mean_t: torch.Tensor, std_t: torch.Tensor,
                       limits: tuple[float, float] = WICK_CONTEXT_LIMITS) -> torch.Tensor:
    """Clamp appended generated-context wick coordinates into training support.

    See the comment block in ``run_freerun`` for the full rationale. Only the
    generated-context features are clamped (rollout time); the likelihood and
    the sampler are untouched.
    """
    lo, hi = limits
    wick_lo = (torch.tensor([lo, lo], dtype=normalized.dtype) - mean_t[2:4]) / std_t[2:4]
    wick_hi = (torch.tensor([hi, hi], dtype=normalized.dtype) - mean_t[2:4]) / std_t[2:4]
    out = normalized.clone()
    out[:, :, 2:4] = out[:, :, 2:4].clamp(min=wick_lo, max=wick_hi)
    return out


def run_freerun(model, data, out_dir: Path, scenarios: int, n_origins: int, seed: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    temporal = TemporalFeatures(Config().temporal)
    # Generation-time support guard for the generated CONTEXT.
    #
    # A sampled hurdle-zero wick encodes to u_model = log(EPS_WICK) ~ -18.4,
    # but the smallest wick coordinate anywhere in the real 5-minute/15-minute
    # training data is ~ -2.2 (the provider feed never prints an exactly-zero
    # wick). Appending the raw sampled value therefore feeds the model context
    # that is 16 units outside its training support, which can drive the wick
    # head's Gamma rate to a degenerate value and produce inf -> NaN
    # (observed and root-caused on the 90-minute continuation checkpoint at
    # origin 2026-03-20T21:20Z). The guard clamps the WICK coordinates of
    # generated context rows back into the support the model was trained on,
    # with a 0.3 margin. It is applied at rollout time only: the likelihood,
    # the density and the sampler itself are untouched, and the decoded candle
    # in price space keeps its sampled value. The guard is applied identically
    # to every checkpoint evaluated with this script.
    wick_lo, wick_hi = WICK_CONTEXT_LIMITS
    if temporal.dim != data.meta["temporal_dim"]:
        raise RuntimeError(
            f"temporal feature dim mismatch: rebuilt {temporal.dim} vs data {data.meta['temporal_dim']}"
        )
    results = {}
    for task in TASKS:
        started = time.perf_counter()
        minutes = 5 if task == "m5" else 15
        window = 32 if task == "m5" else 16
        own = data.arrays["5min" if task == "m5" else "15min"]
        h1_arr, h4_arr = data.arrays["1h"], data.arrays["4h"]
        cfg = data.meta["config"]
        h1c, h4c = int(cfg["h1_context"]), int(cfg["h4_context"])
        h1_index = _completed_index_for(own.ts, h1_arr.ts, 60)
        h4_index = _completed_index_for(own.ts, h4_arr.ts, 240)
        val_end = np.datetime64(str(data.meta["boundaries"]["val_end"]).replace("+00:00", ""))
        dataset = data.datasets["val"][task]
        part = data.validation_partitions(task)["selection"]
        sel_starts = dataset.starts[part.indices]
        eligible = sel_starts[contiguous_future_mask(own.ts, sel_starts, H_MAX[task], minutes, val_end)]
        if len(eligible) < n_origins:
            raise RuntimeError(f"{task}: only {len(eligible)} eligible origins")
        picks = np.linspace(0, len(eligible) - 1, n_origins).astype(np.int64)
        origins = np.sort(eligible[picks])
        print(f"[freerun] {task}: {len(eligible)} eligible origins, using {len(origins)} "
              f"(contiguous {H_MAX[task]}-step futures inside validation)", flush=True)

        mean_t = torch.as_tensor(data.normalizer_for(task).mean, dtype=torch.float32)
        std_t = torch.as_tensor(data.normalizer_for(task).std, dtype=torch.float32)
        step_ns = np.int64(minutes * 60 * 1_000_000_000)

        per_origin = {
            "origin_index": origins,
            "origin_ts": own.ts[origins].astype("int64"),
            "origin_close": own.prices[origins, 3].astype(np.float64),
            "actual_prices": np.stack([own.prices[a + 1: a + 1 + H_MAX[task]] for a in origins]),
            "gen_prices": np.zeros((len(origins), scenarios, H_MAX[task], 4), dtype=np.float64),
            "gen_probs_body_bull": np.zeros((len(origins), scenarios, H_MAX[task]), dtype=np.float32),
            "gen_probs_body_bear": np.zeros((len(origins), scenarios, H_MAX[task]), dtype=np.float32),
            "gen_probs_cc_up": np.zeros((len(origins), scenarios, H_MAX[task]), dtype=np.float32),
            "gen_probs_cc_down": np.zeros((len(origins), scenarios, H_MAX[task]), dtype=np.float32),
            "actual_body": np.zeros((len(origins), H_MAX[task]), dtype=np.int8),
            "actual_cc": np.zeros((len(origins), H_MAX[task]), dtype=np.int8),
        }
        for oi, t0 in enumerate(origins):
            generator = torch.Generator().manual_seed(seed + 1000 * oi + (0 if task == "m5" else 1))
            batch = build_scenario_batch(own, h1_arr, h4_arr, h1_index, h4_index,
                                         int(t0), window, h1c, h4c, scenarios, temporal)
            prev_close = np.full(scenarios, own.prices[t0, 3], dtype=np.float64)
            origin_close = float(own.prices[t0, 3])
            step_minutes = np.timedelta64(minutes * 60, "s")
            with torch.no_grad():
                for h in range(1, H_MAX[task] + 1):
                    out = model.forward_task(batch, task)
                    last = last_position_output(out)
                    probs = directional_probabilities(last)
                    samples = last.sample(generator=generator)  # (S, 4) model coords
                    prices = decode_model(samples.cpu().numpy().astype(np.float64), prev_close)
                    per_origin["gen_prices"][oi, :, h - 1] = prices
                    per_origin["gen_probs_body_bull"][oi, :, h - 1] = probs.p_body_bull.cpu().numpy()
                    per_origin["gen_probs_body_bear"][oi, :, h - 1] = probs.p_body_bear.cpu().numpy()
                    per_origin["gen_probs_cc_up"][oi, :, h - 1] = probs.p_cc_up.cpu().numpy()
                    per_origin["gen_probs_cc_down"][oi, :, h - 1] = probs.p_cc_down.cpu().numpy()
                    normalized = ((samples.cpu() - mean_t) / std_t).unsqueeze(1)
                    normalized = clamp_wick_context(normalized, mean_t, std_t)
                    ts_h = (np.datetime64(own.ts[t0].astype("datetime64[ns]"), "ns")
                            + h * step_ns.astype("timedelta64[ns]"))
                    feats = temporal.compute_one(ts_h)
                    batch["x"] = torch.cat([batch["x"][:, 1:], normalized], dim=1)
                    new_temporal = torch.from_numpy(feats).float().view(1, 1, -1).expand(scenarios, 1, -1)
                    batch["x_temporal"] = torch.cat([batch["x_temporal"][:, 1:], new_temporal], dim=1)
                    prev_close = prices[:, 3]
            if oi % 16 == 0:
                print(f"[freerun] {task}: origin {oi + 1}/{len(origins)} "
                      f"(t={own.ts[t0]}) elapsed {time.perf_counter() - started:.0f}s", flush=True)

        labels = actual_direction_labels(
            per_origin["actual_prices"].reshape(-1, 4),
            np.repeat(per_origin["origin_close"][:, None], H_MAX[task], axis=1).reshape(-1),
        )
        per_origin["actual_body"] = labels["body"].reshape(len(origins), H_MAX[task])
        per_origin["actual_cc"] = labels["cc"].reshape(len(origins), H_MAX[task])
        # Actual labels for verification. The cumulative cc label compares
        # close_{t+h} with the ORIGIN close (path view); step-level
        # candle-to-candle directions are derived from consecutive closes in
        # the aggregation below.
        labels = actual_direction_labels(
            per_origin["actual_prices"].reshape(-1, 4),
            np.repeat(per_origin["origin_close"][:, None], H_MAX[task], axis=1).reshape(-1),
        )
        per_origin["actual_body"] = labels["body"].reshape(len(origins), H_MAX[task])
        per_origin["actual_cc"] = labels["cc"].reshape(len(origins), H_MAX[task])
        np.savez_compressed(out_dir / f"freerun_{task}.npz", **per_origin)
        summary = aggregate_freerun(per_origin, task, scenarios, H_MAX[task], DIRECTIONAL_TOL)
        summary["runtime_seconds"] = time.perf_counter() - started
        summary["n_origins"] = int(len(origins))
        summary["scenarios_per_origin"] = scenarios
        summary["seed"] = seed
        summary["h1_h4_note"] = "H1/H4 prefix frozen at the forecast origin (no future information)"
        results[task] = summary
        print(f"[freerun] {task}: done in {summary['runtime_seconds']:.0f}s", flush=True)
    (out_dir / "freerun_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def _completed_index_for(target_ts: np.ndarray, source_ts: np.ndarray, minutes: int) -> np.ndarray:
    closes = source_ts + np.timedelta64(minutes, "m")
    return np.searchsorted(closes, target_ts.astype("datetime64[ns]"), side="right") - 1


def aggregate_freerun(per_origin: dict, task: str, scenarios: int, h_max: int, tol: float) -> dict:
    """Horizon-wise directional, path-structure, and whole-path metrics."""
    gen_prices = per_origin["gen_prices"]  # (O, S, H, 4)
    actual_prices = per_origin["actual_prices"]  # (O, H, 4)
    origin_close = per_origin["origin_close"]  # (O,)
    n_origins = gen_prices.shape[0]
    summary = {"horizons": {}}
    # ---- A. individual candle direction + B. close-vs-origin movement ----
    gen_close = gen_prices[..., 3]  # (O, S, H)
    cum_move = np.log(np.maximum(gen_close, 1e-12) / origin_close[:, None, None])
    actual_close = actual_prices[..., 3]
    act_cum = np.log(np.maximum(actual_close, 1e-12) / origin_close[:, None])
    for h_idx, h in enumerate(range(1, h_max + 1)):
        p_bull = per_origin["gen_probs_body_bull"][:, :, h_idx].mean(axis=1)  # (O,)
        p_bear = per_origin["gen_probs_body_bear"][:, :, h_idx].mean(axis=1)
        p_flat = np.clip(1.0 - p_bull - p_bear, 0.0, 1.0)
        p_up = per_origin["gen_probs_cc_up"][:, :, h_idx].mean(axis=1)
        p_down = per_origin["gen_probs_cc_down"][:, :, h_idx].mean(axis=1)
        # per-scenario realized cumulative movement from the sampled closes:
        sc_up = (cum_move[:, :, h_idx] > tol).mean(axis=1)
        actual_body = per_origin["actual_body"][:, h_idx]
        actual_cc_label = np.where(act_cum[:, h_idx] > tol, 1,
                                   np.where(act_cum[:, h_idx] < -tol, -1, 0))
        # step-level (candle-to-candle) generated polarity vs actual polarity:
        gen_body = np.log(gen_prices[:, :, h_idx, 3] / gen_prices[:, :, h_idx, 0])
        gen_body_label = np.where(gen_body > tol, 1, np.where(gen_body < -tol, -1, 0))
        sc_body_match = (gen_body_label == actual_body[:, None]).mean()
        stack_body = np.stack([p_flat, p_bull, p_bear], axis=0)  # classes 0,+1,-1
        pred_body_ens = np.choose(stack_body.argmax(axis=0), [0, 1, -1]).astype(np.int8)
        stack_cc = np.stack([1.0 - p_up - p_down, p_up, p_down], axis=0)
        pred_cc_ens = np.choose(stack_cc.argmax(axis=0), [0, 1, -1]).astype(np.int8)
        metrics = {
            "actual_body_distribution": {
                "bull": float((actual_body == 1).mean()),
                "bear": float((actual_body == -1).mean()),
                "flat": float((actual_body == 0).mean()),
            },
            "ensemble_mean_p_bull": float(p_bull.mean()),
            "ensemble_mean_p_bear": float(p_bear.mean()),
            "ensemble_mean_p_body_flat": float(p_flat.mean()),
            "scenario_polarity_match": float(sc_body_match),
            "body_ensemble_prediction": classification_metrics(pred_body_ens, actual_body),
            "cc_up_probability": {
                "ensemble_mean_p_up": float(p_up.mean()),
                "scenario_fraction_up": float(sc_up.mean()),
                "brier": float(((sc_up - (act_cum[:, h_idx] > tol).astype(float)) ** 2).mean()),
                "scenario_se": float(np.sqrt(np.clip(sc_up.mean() * (1 - sc_up.mean()), 0, 1) / (scenarios * n_origins))),
            },
            "cc_ensemble_prediction": classification_metrics(pred_cc_ens, actual_cc_label),
            "actual_cum_up_rate": float((act_cum[:, h_idx] > tol).mean()),
            "actual_cum_down_rate": float((act_cum[:, h_idx] < -tol).mean()),
            "actual_within_flat_band": float((np.abs(act_cum[:, h_idx]) <= tol).mean()),
            "generated_within_flat_band": float((np.abs(cum_move[:, :, h_idx]) <= tol).mean()),
            "abs_displacement_error_usd": float(np.abs(
                gen_close[:, :, h_idx] - actual_close[:, h_idx][:, None]).mean()),
        }
        summary["horizons"][h] = metrics
    # ---- whole-path quality (pooled over all steps ≤ H_MAX) ----
    summary["path_quality"] = summarize_paths(gen_close, actual_close, origin_close, tol)
    gen_o = gen_prices.reshape(n_origins, scenarios, h_max, 4)
    summary["structure"] = wick_structure_metrics(gen_o, actual_prices)
    # path-level proper scores per origin, averaged
    energy = [path_energy_score(gen_close[i], actual_close[i]) for i in range(n_origins)]
    variogram = [path_variogram_score(gen_close[i], actual_close[i]) for i in range(n_origins)]
    summary["path_scores"] = {
        "energy_mean": float(np.nanmean(energy)),
        "energy_p50": float(np.nanmedian(energy)),
        "variogram_mean": float(np.nanmean(variogram)),
        "n_origins": n_origins,
    }
    # invalid OHLC rate
    o, hi, lo, c = gen_prices[..., 0], gen_prices[..., 1], gen_prices[..., 2], gen_prices[..., 3]
    invalid = (hi < np.maximum(o, c) - 1e-6) | (lo > np.minimum(o, c) + 1e-6) | (o <= 0) | (c <= 0)
    summary["invalid_ohlc_rate"] = float(invalid.mean())
    summary["path_diversity"] = path_diversity(gen_close)
    summary["vol_explosion"] = {
        "gen_close_range_p50_usd": float(np.quantile(
            gen_close.max(axis=2) - gen_close.min(axis=2), 0.5)),
        "gen_close_range_p99_usd": float(np.quantile(
            gen_close.max(axis=2) - gen_close.min(axis=2), 0.99)),
        "gen_close_range_max_usd": float((gen_close.max(axis=2) - gen_close.min(axis=2)).max()),
        "actual_close_range_p50_usd": float(np.quantile(
            actual_close.max(axis=1) - actual_close.min(axis=1), 0.5)),
        "actual_close_range_max_usd": float((actual_close.max(axis=1) - actual_close.min(axis=1)).max()),
    }
    return summary


def path_diversity(gen_close: np.ndarray) -> dict:
    """Mean pairwise scenario close distance (USD) at selected horizons.

    `gen_close` is (O, S, H).
    """
    out = {}
    O, S, H = gen_close.shape
    iu = np.triu_indices(S, k=1)
    for h in (0, H // 2, H - 1):
        x = gen_close[:, :, h]  # (O, S)
        dist = np.abs(x[:, :, None] - x[:, None, :])
        out[f"horizon_{h + 1}_mean_pairwise_abs_usd"] = float(dist[:, iu[0], iu[1]].mean())
    return out


# ---------------------------------------------------------------------------
# Matched-origin baselines for the free-running targets
# ---------------------------------------------------------------------------

def run_matched_baselines(out_dir: Path) -> dict:
    """Persistence / majority / AR(1) / teacher-forced metrics on exactly the
    free-running origins and horizons. All baselines are causal: they may use
    only candles up to the forecast origin.

    The teacher-forced reference for (origin a, horizon h) is the model's own
    one-step prediction of candle a+h with actual context up to a+h-1, taken
    from the teacher table by absolute candle index.
    """
    out = {}
    for task in TASKS:
        npz = np.load(out_dir / f"freerun_{task}.npz")
        teacher = np.load(out_dir / f"teacher_{task}.npz")
        own = _OWN_ARRAYS[task]
        minutes = 5 if task == "m5" else 15
        h_max = H_MAX[task]
        tol = DIRECTIONAL_TOL
        origins = npz["origin_index"].astype(np.int64)
        origin_close = npz["origin_close"]
        actual_close = npz["actual_prices"][..., 3]  # (O, H)
        prev_close_origin = own.prices[origins - 1, 3]
        act_cum = np.log(np.maximum(actual_close, 1e-12) / origin_close[:, None])
        actual_cc_label = np.where(act_cum > tol, 1, np.where(act_cum < -tol, -1, 0))

        # persistence: momentum continuation from the last observed move
        persistence_sign = np.sign(origin_close - prev_close_origin).astype(np.int8)
        persistence_pred = np.repeat(persistence_sign[:, None], h_max, axis=1)
        # majority: the train-partition sign with the larger up/down frequency
        boundary = np.datetime64(str(_DATA_META["boundaries"]["train_end"]).replace("+00:00", ""))
        train_weekday = _weekday_flags(own.ts)
        contiguous_pairs = np.zeros(len(own.ts) - 1, dtype=bool)
        contiguous_pairs[1:] = np.diff(own.ts.astype("datetime64[s]").astype(np.int64))[:-1] == minutes * 60
        valid_pairs = contiguous_pairs & train_weekday[:-1] & train_weekday[1:] & (own.ts[1:] < boundary)
        cc_series = np.log(own.prices[1:, 3] / own.prices[:-1, 3])
        n_up = int((cc_series[valid_pairs] > tol).sum())
        n_down = int((cc_series[valid_pairs] < -tol).sum())
        majority_sign = 1 if n_up >= n_down else -1
        majority_pred = np.full_like(actual_cc_label, majority_sign, dtype=np.int8)

        # AR(1): iterate the scalar return AR(1) from the origin state
        ar1 = fit_scalar_ar1(own, _DATA_BUNDLE, polarity=False)
        ar1_pred = np.zeros_like(act_cum)
        for oi in range(len(origins)):
            r = float(np.log(origin_close[oi] / prev_close_origin[oi]))
            for h in range(1, h_max + 1):
                r = ar1["intercept"] + ar1["slope"] * r
                ar1_pred[oi, h - 1] = r
        ar1_lab = np.where(ar1_pred > tol, 1, np.where(ar1_pred < -tol, -1, 0)).astype(np.int8)

        # teacher-forced matched reference; some horizon candles are not
        # supervised targets in any val block (context-excluded boundaries),
        # so those pairs are marked NaN and excluded from tf metrics only.
        tf_p_up = np.full(act_cum.shape, np.nan)
        index_to_row = {int(ts): i for i, ts in enumerate(teacher["target_ts"])}
        origin_ts = own.ts.astype("datetime64[s]").astype(np.int64)[origins]
        for oi in range(len(origins)):
            for h in range(1, h_max + 1):
                ts_h = int(origin_ts[oi]) + h * minutes * 60
                row = index_to_row.get(ts_h)
                if row is not None:
                    tf_p_up[oi, h - 1] = teacher["p_cc_up"][row]
        tf_lab = np.where(tf_p_up > 0.5, 1, np.where(tf_p_up < 0.5, -1, 0)).astype(np.int8)
        tf_valid = np.isfinite(tf_p_up)

        # free-run ensemble predictions already stored: rebuild from npz probs
        gen_close = npz["gen_prices"][..., 3]
        gen_cum = np.log(np.maximum(gen_close, 1e-12) / origin_close[:, None, None])
        fr_sc_up = (gen_cum > tol).mean(axis=1)  # (O, H)
        fr_p_up = npz["gen_probs_cc_up"].mean(axis=1)
        fr_p_down = npz["gen_probs_cc_down"].mean(axis=1)
        fr_lab = np.where(fr_p_up > fr_p_down, 1, np.where(fr_p_down > fr_p_up, -1, 0)).astype(np.int8)

        per_h = {}
        for h in range(1, h_max + 1):
            col = h - 1
            actual = actual_cc_label[:, col]
            entry = {
                "n_origins": int(len(origins)),
                "actual_up_rate": float((actual == 1).mean()),
                "actual_down_rate": float((actual == -1).mean()),
                "freerun": {
                    "accuracy": classification_metrics(fr_lab[:, col], actual)["accuracy"],
                    "balanced_accuracy": classification_metrics(fr_lab[:, col], actual)["balanced_accuracy"],
                    "brier": float(((fr_sc_up[:, col] - (actual == 1).astype(float)) ** 2).mean()),
                },
                "teacher_matched": _tf_entry(tf_lab, tf_p_up, tf_valid, actual, col),
                "persistence": {
                    "accuracy": classification_metrics(persistence_pred[:, col], actual)["accuracy"],
                    "balanced_accuracy": classification_metrics(persistence_pred[:, col], actual)["balanced_accuracy"],
                },
                "majority": {
                    "accuracy": classification_metrics(majority_pred[:, col], actual)["accuracy"],
                },
                "ar1": {
                    "accuracy": classification_metrics(ar1_lab[:, col], actual)["accuracy"],
                    "balanced_accuracy": classification_metrics(ar1_lab[:, col], actual)["balanced_accuracy"],
                },
            }
            per_h[h] = entry
        # constant-probability reference: predict the train up-rate (among
        # non-flat moves) for every origin and horizon; no features used.
        p_hat = n_up / max(1, n_up + n_down)
        for h in range(1, h_max + 1):
            y = (actual_cc_label[:, h - 1] == 1).astype(float)
            per_h[h]["constant_p_brier"] = float(((p_hat - y) ** 2).mean())
            per_h[h]["constant_p"] = float(p_hat)
        out[task] = {
            "majority_sign": int(majority_sign),
            "train_up": n_up, "train_down": n_down,
            "train_up_rate": float(p_hat),
            "horizons": per_h,
        }
        print(f"[baselines] {task}: computed on {len(origins)} matched origins", flush=True)
    path = out_dir / "matched_baselines.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing.update(out)
    path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return out


def _tf_entry(tf_lab, tf_p_up, tf_valid, actual, col):
    mask = tf_valid[:, col]
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "accuracy": float("nan"), "balanced_accuracy": float("nan"), "brier": float("nan")}
    pred, act = tf_lab[mask, col], actual[mask]
    prob = tf_p_up[mask, col]
    m = classification_metrics(pred, act)
    return {
        "n": n,
        "accuracy": m["accuracy"],
        "balanced_accuracy": m["balanced_accuracy"],
        "brier": float(((prob - (act == 1).astype(float)) ** 2).mean()),
    }


def _weekday_flags(ts: np.ndarray) -> np.ndarray:
    ts = np.asarray(ts).astype("datetime64[s]")
    dow = (ts.astype("datetime64[D]").astype(np.int64) + 3) % 7
    return dow < 5


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def run_charts(out_dir: Path, scenarios: int, seed: int) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in TASKS:
        npz = np.load(out_dir / f"freerun_{task}.npz")
        h_max = H_MAX[task]
        minutes = 5 if task == "m5" else 15
        gen_close = npz["gen_prices"][..., 3]  # (O, S, H)
        actual = npz["actual_prices"]  # (O, H, 4)
        origin_close = npz["origin_close"]
        # the close immediately before each origin, for the regime definition
        prev_closes = _OWN_ARRAYS[task].prices[npz["origin_index"] - 1, 3]
        labels = origin_regime_labels(actual[..., 3], origin_close, prev_closes)
        chosen = {}
        for regime in ("continuation", "reversal", "consolidation", "high_volatility"):
            idx = np.where(np.array(labels) == regime)[0]
            if len(idx):
                chosen[regime] = int(idx[0])
        # worst case by ensemble Brier at horizon 3 (or nearest available)
        cum = np.log(np.maximum(gen_close, 1e-12) / origin_close[:, None, None])
        act_cum = np.log(np.maximum(actual[..., 3], 1e-12) / origin_close[:, None])
        h_brier = 2
        sc_up = (cum[:, :, h_brier] > DIRECTIONAL_TOL).mean(axis=1)
        brier = ((sc_up - (act_cum[:, h_brier] > DIRECTIONAL_TOL).astype(float)) ** 2)
        chosen["worst_brier"] = int(np.argmax(brier))
        summary[task] = {k: int(v) for k, v in chosen.items()}
        for name, oi in chosen.items():
            fig, ax = plt.subplots(figsize=(10, 5.2))
            context = _context_path(task, int(npz["origin_index"][oi]),
                                    count=24 if task == "m5" else 16)
            ctx_x = np.arange(-len(context) + 1, 1)
            fut_x = np.arange(1, h_max + 1)
            ax.plot(ctx_x, context, color="black", lw=1.4, label="actual context")
            ax.plot(fut_x, actual[oi, :, 3], color="tab:orange", lw=2.0, label="actual future")
            for s in range(min(gen_close.shape[1], scenarios)):
                ax.plot(fut_x, gen_close[oi, s], color="tab:blue", alpha=0.06, lw=0.7)
            med = np.median(gen_close[oi], axis=0)
            q25, q75 = np.quantile(gen_close[oi], [0.25, 0.75], axis=0)
            ax.plot(fut_x, med, color="tab:blue", lw=2.0, label="generated median")
            ax.fill_between(fut_x, q25, q75, color="tab:blue", alpha=0.18, label="IQR")
            ax.axvline(0, color="gray", ls="--", lw=1)
            origin_time = str(np.datetime64(int(npz["origin_ts"][oi]), "ns"))[:16]
            ax.set_title(f"{task.upper()} {name} (origin {oi}, t={origin_time}Z)")
            ax.set_xlabel(f"candles from origin ({minutes}-min)")
            ax.set_ylabel("close (USD)")
            ax.legend(fontsize=8, loc="best")
            fig.tight_layout()
            fig.savefig(out_dir / f"fan_{task}_{name}.png", dpi=110)
            plt.close(fig)
        # probability evolution for the worst-Brier origin
        oi = chosen["worst_brier"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        steps = np.arange(1, h_max + 1)
        pb = npz["gen_probs_body_bull"][oi].mean(axis=0)
        pu = (cum[oi] > DIRECTIONAL_TOL).mean(axis=0)
        axes[0].plot(steps, pb, marker="o", ms=3, label="ensemble P(bullish candle)")
        axes[0].plot(steps, pu, marker="s", ms=3, color="tab:red", label="ensemble P(close > origin)")
        actual_bull = (npz["actual_body"][oi] == 1).astype(float)
        actual_up = (act_cum[oi] > DIRECTIONAL_TOL).astype(float)
        axes[0].scatter(steps, actual_bull, marker="x", color="black", label="actual bull")
        axes[0].scatter(steps, actual_up, marker="+", color="tab:red", label="actual up")
        for ax in axes:
            ax.axhline(0.5, color="gray", lw=0.8, ls=":")
        axes[1].plot(steps, npz["gen_probs_cc_up"][oi].mean(axis=0), marker="o", ms=3,
                     color="tab:green", label="model P(cc up) per generated step")
        axes[0].set_title(f"{task.upper()} directional probabilities (worst-Brier origin {oi})")
        axes[0].set_xlabel(f"steps ahead ({minutes}-min candles)")
        axes[0].set_ylabel("probability")
        axes[0].legend(fontsize=8)
        axes[1].set_ylabel("probability")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"prob_evolution_{task}.png", dpi=110)
        plt.close(fig)
        # accuracy vs horizon
        fr = json.loads((out_dir / "freerun_summary.json").read_text())
        te = json.loads((out_dir / "teacher_summary.json").read_text())
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        hs = sorted(int(h) for h in fr[task]["horizons"])
        body_match = [fr[task]["horizons"][str(h)]["scenario_polarity_match"] for h in hs]
        cc_acc = [fr[task]["horizons"][str(h)]["cc_ensemble_prediction"]["accuracy"] for h in hs]
        ax.plot(hs, body_match, marker="o", label="free-run candle-polarity match")
        ax.plot(hs, cc_acc, marker="s", label="free-run cc-direction accuracy")
        ax.axhline(te[task]["body"]["model"]["accuracy"], color="tab:blue", ls="--", lw=1,
                   label=f"teacher-forced body acc = {te[task]['body']['model']['accuracy']:.3f}")
        ax.axhline(te[task]["cc"]["model"]["accuracy"], color="tab:red", ls="--", lw=1,
                   label=f"teacher-forced cc acc = {te[task]['cc']['model']['accuracy']:.3f}")
        ax.axhline(max(te[task]["body"]["persistence"]["accuracy"], te[task]["cc"]["persistence"]["accuracy"]),
                   color="gray", ls=":", lw=1, label="persistence (best)")
        ax.set_title(f"{task.upper()} directional accuracy vs horizon")
        ax.set_xlabel(f"horizon ({minutes}-min candles)")
        ax.set_ylabel("accuracy / match rate")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out_dir / f"accuracy_vs_horizon_{task}.png", dpi=110)
        plt.close(fig)
    (out_dir / "charts_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _context_path(task: str, origin_index: int, count: int) -> np.ndarray:
    """Actual context closes ending at the origin, for fan charts."""
    own = _OWN_ARRAYS[task]
    lo = max(0, origin_index - (count - 1))
    return own.prices[lo: origin_index + 1, 3]


_OWN_ARRAYS: dict[str, object] = {}


def stash_arrays(data) -> None:
    _OWN_ARRAYS["m5"] = data.arrays["5min"]
    _OWN_ARRAYS["m15"] = data.arrays["15min"]


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model, data, source, payload = load_model_and_data(args.checkpoint, args.threads)
    stash_arrays(data)
    manifest = {
        "checkpoint": str(source),
        "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "normalizer_hash": data.meta["normalizer_hash"],
        "boundaries": data.meta["boundaries"],
        "weekday_only": data.meta["weekday_only"],
        "tolerance": DIRECTIONAL_TOL,
        "threads": args.threads,
        "seed": args.seed,
        "scenarios": args.scenarios,
        "origins": args.origins,
    }
    (out_dir / "eval_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"checkpoint={source} sha={manifest['checkpoint_sha256'][:16]}.. commit={manifest['commit'][:8]}", flush=True)
    global _DATA_META, _DATA_BUNDLE
    _DATA_META = data.meta
    _DATA_BUNDLE = data
    if args.command == "teacher":
        run_teacher(model, data, out_dir, args.seed)
    elif args.command == "freerun":
        run_freerun(model, data, out_dir, args.scenarios, args.origins, args.seed)
    elif args.command == "baselines":
        run_matched_baselines(out_dir)
    elif args.command == "charts":
        run_charts(out_dir, args.scenarios, args.seed)
    print(f"[{args.command}] total {time.perf_counter() - started:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
