"""Directional intelligence metrics for the structured OLM heads.

Directional probabilities are derived from the model's actual structured
predictive distribution, analytically, from the signed mixture over
(g, b) = (ln(O/PC), ln(C/O)):

  * candle polarity is governed by b alone: bullish iff b > +tol, bearish iff
    b < -tol, doji/flat otherwise;
  * close-to-close direction is governed by g + b = ln(C/PC): up iff
    g + b > +tol, down iff g + b < -tol.

For one bivariate-normal signed component with location mu and Cholesky L,
a linear score s = alpha . (g, b) is normal with mean mu . alpha and standard
deviation ||L^T alpha||. Mixture probabilities follow by weighting the
component normal CDFs. No Monte Carlo is required for these marginal
directional probabilities; Monte Carlo is used only for path-level quantities
whose exact law is not closed-form.

Flat tolerance: |log return| <= DIRECTIONAL_TOL corresponds to a price change
of at most ~0.02 percent (ln(1.0002) ~= 2e-4), applied identically to polarity
and close-to-close definitions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

DIRECTIONAL_TOL = 2.0e-4  # ~0.02% of price (ln(1.0002)); documented tolerance
_SQRT2 = math.sqrt(2.0)


def _Phi(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / _SQRT2))


def _interval_prob(mean: torch.Tensor, sd: torch.Tensor, tol: float) -> torch.Tensor:
    """P(-tol < X < +tol) for X ~ N(mean, sd)."""
    hi = _Phi((torch.as_tensor(tol, dtype=mean.dtype, device=mean.device) - mean) / sd)
    lo = _Phi((torch.as_tensor(-tol, dtype=mean.dtype, device=mean.device) - mean) / sd)
    return hi - lo


@dataclass
class DirectionalProbabilities:
    """Per-row probabilities from the signed mixture (all tensors shape (N,))."""

    p_body_bull: torch.Tensor
    p_body_bear: torch.Tensor
    p_body_flat: torch.Tensor
    p_cc_up: torch.Tensor
    p_cc_down: torch.Tensor
    p_cc_flat: torch.Tensor
    mean_cc: torch.Tensor
    sd_cc: torch.Tensor

    def to_numpy(self) -> dict[str, np.ndarray]:
        return {k: v.detach().cpu().numpy() for k, v in self.__dict__.items()}


def directional_probabilities(output, tol: float = DIRECTIONAL_TOL) -> DirectionalProbabilities:
    """Exact directional probabilities from a structured head output.

    `output` must be a StructuredMixtureOutput whose leading dimensions have
    already been reduced to one row per forecast origin (e.g. the last window
    position of a free-running step, or a flattened teacher-forced table).
    """
    weights = torch.softmax(output.signed_logits, dim=-1)  # (N, K)
    mu_g = output.signed_loc[..., 0]  # (N, K)
    mu_b = output.signed_loc[..., 1]
    tril = output.signed_tril  # (N, K, 2, 2), lower Cholesky of Cov
    # Marginal standard deviations under Cov = L L^T for x = L z, z ~ N(0, I):
    #   Var(b)   = L21^2 + L22^2
    #   Var(g+b) = ||L^T (1, 1)||^2 = (L11 + L21)^2 + L22^2
    sd_b = torch.sqrt(tril[..., 1, 0].square() + tril[..., 1, 1].square())
    sd_cc = torch.sqrt(
        (tril[..., 0, 0] + tril[..., 1, 0]).square() + tril[..., 1, 1].square()
    )
    mu_cc = mu_g + mu_b
    p_bull = (weights * (1.0 - _Phi((tol - mu_b) / sd_b))).sum(dim=-1)
    p_bear = (weights * _Phi((-tol - mu_b) / sd_b)).sum(dim=-1)
    p_flat_body = (weights * _interval_prob(mu_b, sd_b, tol)).sum(dim=-1)
    p_up = (weights * (1.0 - _Phi((tol - mu_cc) / sd_cc))).sum(dim=-1)
    p_down = (weights * _Phi((-tol - mu_cc) / sd_cc)).sum(dim=-1)
    p_flat_cc = (weights * _interval_prob(mu_cc, sd_cc, tol)).sum(dim=-1)
    mean_cc = (weights * mu_cc).sum(dim=-1)
    var_cc = (weights * (sd_cc.square() + mu_cc.square())).sum(dim=-1) - mean_cc.square()
    return DirectionalProbabilities(
        p_body_bull=p_bull, p_body_bear=p_bear, p_body_flat=p_flat_body,
        p_cc_up=p_up, p_cc_down=p_down, p_cc_flat=p_flat_cc,
        mean_cc=mean_cc, sd_cc=var_cc.clamp_min(0.0).sqrt(),
    )


def actual_direction_labels(prices: np.ndarray, prev_close: np.ndarray,
                            tol: float = DIRECTIONAL_TOL) -> dict[str, np.ndarray]:
    """Actual candle polarity and close-to-close direction from raw OHLC.

    `prices` is (N, 4) as (open, high, low, close); `prev_close` is (N,).
    Labels: +1 direction, -1 opposite, 0 within tolerance.
    """
    prices = np.asarray(prices, dtype=np.float64)
    o, c = prices[..., 0], prices[..., 3]
    pc = np.asarray(prev_close, dtype=np.float64)
    body = np.log(np.maximum(c, 1e-12) / np.maximum(o, 1e-12))
    cc = np.log(np.maximum(c, 1e-12) / np.maximum(pc, 1e-12))
    return {
        "body": np.where(body > tol, 1, np.where(body < -tol, -1, 0)).astype(np.int8),
        "cc": np.where(cc > tol, 1, np.where(cc < -tol, -1, 0)).astype(np.int8),
        "body_log": body,
        "cc_log": cc,
    }


def predicted_class(probs: dict[str, np.ndarray], prefix: str) -> np.ndarray:
    """Argmax class from probability triples named f'{prefix}_bull/bear/flat'."""
    bull = probs[f"{prefix}_bull"]
    bear = probs[f"{prefix}_bear"]
    flat = probs[f"{prefix}_flat"]
    stack = np.stack([flat, bull, bear], axis=0)  # classes 0, +1, -1
    return np.choose(stack.argmax(axis=0), [0, 1, -1]).astype(np.int8)


def classification_metrics(predicted: np.ndarray, actual: np.ndarray) -> dict:
    """Accuracy, balanced accuracy, and confusion matrix for {-1, 0, +1} labels."""
    classes = (-1, 0, 1)
    predicted = np.asarray(predicted, dtype=np.int8)
    actual = np.asarray(actual, dtype=np.int8)
    n = len(actual)
    matrix = np.zeros((3, 3), dtype=np.int64)
    for i, a in enumerate(classes):
        for j, p in enumerate(classes):
            matrix[i, j] = int(((actual == a) & (predicted == p)).sum())
    support = matrix.sum(axis=1)
    recall = np.divide(np.diag(matrix), support, out=np.zeros(3), where=support > 0)
    predicted_support = matrix.sum(axis=0)
    precision = np.divide(np.diag(matrix), predicted_support, out=np.zeros(3), where=predicted_support > 0)
    present = support > 0
    return {
        "n": int(n),
        "accuracy": float((predicted == actual).mean()) if n else float("nan"),
        "balanced_accuracy": float(recall[present].mean()) if present.any() else float("nan"),
        "confusion_matrix": matrix.tolist(),
        "confusion_rows_actual_-1_0_1": classes,
        "class_distribution_actual": {str(c): int(support[i]) for i, c in enumerate(classes)},
        "class_distribution_predicted": {str(c): int(predicted_support[i]) for i, c in enumerate(classes)},
        "recall_per_class": {str(c): float(recall[i]) for i, c in enumerate(classes)},
        "precision_per_class": {str(c): float(precision[i]) for i, c in enumerate(classes)},
    }


def binary_scores(probability: np.ndarray, actual_positive: np.ndarray) -> dict:
    """Brier score and log loss for P(positive) against a 0/1 outcome."""
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    y = np.asarray(actual_positive, dtype=np.float64)
    return {
        "n": int(len(y)),
        "brier": float(((p - y) ** 2).mean()) if len(y) else float("nan"),
        "log_loss": float(-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)).mean()) if len(y) else float("nan"),
        "mean_predicted": float(p.mean()) if len(y) else float("nan"),
        "base_rate": float(y.mean()) if len(y) else float("nan"),
    }


def directional_autocorrelation(signs: np.ndarray, max_lag: int = 3) -> dict:
    """Autocorrelation of a ±1/0 sign sequence per sequence, then averaged.

    `signs` is (n_sequences, length). Lag-k autocorrelation is computed per
    sequence over valid pairs and averaged; sequences without pairs are skipped.
    """
    signs = np.asarray(signs, dtype=np.float64)
    out = {}
    for lag in range(1, max_lag + 1):
        a = signs[:, :-lag].ravel()
        b = signs[:, lag:].ravel()
        valid = (a != 0) & (b != 0)
        if valid.sum() < 3:
            out[f"lag_{lag}"] = float("nan")
            continue
        av, bv = a[valid], b[valid]
        if av.std() < 1e-12 or bv.std() < 1e-12:
            out[f"lag_{lag}"] = float("nan")
        else:
            out[f"lag_{lag}"] = float(np.corrcoef(av, bv)[0, 1])
    return out


def run_lengths(signs: np.ndarray) -> dict:
    """Run-length statistics for ±1 sequences (zeros break runs)."""
    runs: list[int] = []
    signs = np.asarray(signs, dtype=np.int8)
    for row in signs:
        current = 0
        current_sign = 0
        for value in row:
            if value == 0:
                if current:
                    runs.append(current)
                current, current_sign = 0, 0
                continue
            if value == current_sign:
                current += 1
            else:
                if current:
                    runs.append(current)
                current, current_sign = 1, int(value)
        if current:
            runs.append(current)
    runs_arr = np.asarray(runs, dtype=np.float64)
    if len(runs_arr) == 0:
        return {"n_runs": 0, "mean": float("nan"), "p50": float("nan"), "p90": float("nan")}
    return {
        "n_runs": int(len(runs_arr)),
        "mean": float(runs_arr.mean()),
        "p50": float(np.median(runs_arr)),
        "p90": float(np.quantile(runs_arr, 0.9)),
    }


def transition_frequencies(signs: np.ndarray) -> dict:
    """First-order transition frequencies between non-zero direction states."""
    counts = np.zeros((2, 2), dtype=np.int64)
    signs = np.asarray(signs, dtype=np.int8)
    for row in signs:
        prev = 0
        for value in row:
            if value == 0:
                continue
            if prev != 0:
                counts[0 if prev < 0 else 1, 0 if value < 0 else 1] += 1
            prev = int(value)
    row_sums = counts.sum(axis=1, keepdims=True)
    return {
        "counts_down_down": int(counts[0, 0]), "counts_down_up": int(counts[0, 1]),
        "counts_up_down": int(counts[1, 0]), "counts_up_up": int(counts[1, 1]),
        "p_up_given_up": float(counts[1, 1] / max(1, counts[1].sum())),
        "p_down_given_down": float(counts[0, 0] / max(1, counts[0].sum())),
        "p_up_given_down": float(counts[0, 1] / max(1, counts[0].sum())),
        "p_down_given_up": float(counts[1, 0] / max(1, counts[1].sum())),
        "matrix": counts.tolist(),
    }


def path_energy_score(sample_paths: np.ndarray, actual_path: np.ndarray) -> float:
    """Unbiased energy score for a joint path distribution.

    `sample_paths` is (S, D) draws of the whole path, `actual_path` is (D,).
    ES = E||X - y|| - 0.5 E||X - X'|| with the self-pairs excluded from the
    second term.
    """
    sample_paths = np.asarray(sample_paths, dtype=np.float64)
    actual = np.asarray(actual_path, dtype=np.float64)
    s = len(sample_paths)
    if s < 2:
        return float("nan")
    first = np.linalg.norm(sample_paths - actual[None, :], axis=1).mean()
    diffs = sample_paths[:, None, :] - sample_paths[None, :, :]
    norms = np.linalg.norm(diffs, axis=-1)
    second = norms.sum() / (s * (s - 1))
    return float(first - 0.5 * second)


def path_variogram_score(sample_paths: np.ndarray, actual_path: np.ndarray) -> float:
    """Variogram-style score on log-close contrasts along the path."""
    sample_paths = np.asarray(sample_paths, dtype=np.float64)
    actual = np.asarray(actual_path, dtype=np.float64)
    log_s = np.log(np.maximum(sample_paths, 1e-12))
    log_a = np.log(np.maximum(actual, 1e-12))
    d = sample_paths.shape[1]
    pairs = [(i, j) for i in range(d) for j in range(i + 1, d)]
    if not pairs:
        return float("nan")
    actual_terms = np.array([abs(log_a[i] - log_a[j]) for i, j in pairs])
    sample_terms = np.stack([
        np.abs(log_s[:, i] - log_s[:, j]) for i, j in pairs
    ], axis=1)
    return float(((sample_terms.mean(axis=0) - actual_terms) ** 2).mean())


def summarize_paths(generated_closes: np.ndarray, actual_closes: np.ndarray,
                    origin_close: np.ndarray, tol: float = DIRECTIONAL_TOL) -> dict:
    """Whole-path distributional comparison.

    `generated_closes` is (n_origins, S, H); `actual_closes` is (n_origins, H);
    `origin_close` is (n_origins,). Generated statistics pool all scenarios;
    actual statistics pool all origins. Both are reduced to the same
    origin-conditional quantities first so the comparison is matched.
    """
    gen = np.asarray(generated_closes, dtype=np.float64)
    act = np.asarray(actual_closes, dtype=np.float64)
    origin = np.asarray(origin_close, dtype=np.float64)
    gen_cc = np.log(np.maximum(gen, 1e-12) / origin[:, None, None])  # cumulative log move
    act_cc = np.log(np.maximum(act, 1e-12) / origin[:, None])
    step_cc_gen = np.diff(np.concatenate([np.zeros((gen.shape[0], gen.shape[1], 1)), gen_cc], axis=2), axis=2)
    step_cc_act = np.diff(np.concatenate([np.zeros((act.shape[0], 1)), act_cc], axis=1), axis=1)
    sign_gen = np.sign(step_cc_gen).astype(np.int8)
    sign_act = np.sign(step_cc_act).astype(np.int8)
    return {
        "cumulative_return_mean_gen": float(gen_cc.mean()),
        "cumulative_return_mean_act": float(act_cc.mean()),
        "cumulative_return_std_gen": float(gen_cc.std()),
        "cumulative_return_std_act": float(act_cc.std()),
        "step_return_std_by_step_gen": step_cc_gen.std(axis=(0, 1)).tolist(),
        "step_return_std_by_step_act": step_cc_act.std(axis=0).tolist(),
        "directional_autocorr_gen": directional_autocorrelation(sign_gen),
        "directional_autocorr_act": directional_autocorrelation(sign_act),
        "return_autocorr_gen": _return_autocorr(step_cc_gen),
        "return_autocorr_act": _return_autocorr(step_cc_act),
        "vol_clustering_gen": _abs_autocorr(step_cc_gen),
        "vol_clustering_act": _abs_autocorr(step_cc_act),
        "run_lengths_gen": run_lengths(sign_gen.reshape(-1, sign_gen.shape[-1])),
        "run_lengths_act": run_lengths(sign_act.reshape(-1, sign_act.shape[-1])),
        "transitions_gen": transition_frequencies(sign_gen.reshape(-1, sign_gen.shape[-1])),
        "transitions_act": transition_frequencies(sign_act.reshape(-1, sign_act.shape[-1])),
        "flat_fraction_gen": float((np.abs(step_cc_gen) <= tol).mean()),
        "flat_fraction_act": float((np.abs(step_cc_act) <= tol).mean()),
        "max_adverse_gen_p50": float(np.quantile(np.minimum(gen_cc.min(axis=2), 0.0), 0.5)),
        "max_favourable_gen_p50": float(np.quantile(np.maximum(gen_cc.max(axis=2), 0.0), 0.5)),
        "max_adverse_act_mean": float(np.minimum(act_cc.min(axis=1), 0.0).mean()),
        "max_favourable_act_mean": float(np.maximum(act_cc.max(axis=1), 0.0).mean()),
    }


def _return_autocorr(step_returns: np.ndarray) -> dict:
    flat = np.asarray(step_returns, dtype=np.float64).ravel()
    out = {}
    for lag in (1, 2, 3):
        a, b = flat[:-lag], flat[lag:]
        if len(a) < 3 or a.std() < 1e-15 or b.std() < 1e-15:
            out[f"lag_{lag}"] = float("nan")
        else:
            out[f"lag_{lag}"] = float(np.corrcoef(a, b)[0, 1])
    return out


def _abs_autocorr(step_returns: np.ndarray) -> dict:
    flat = np.abs(np.asarray(step_returns, dtype=np.float64)).ravel()
    a, b = flat[:-1], flat[1:]
    if len(a) < 3 or a.std() < 1e-15 or b.std() < 1e-15:
        return {"lag_1": float("nan")}
    return {"lag_1": float(np.corrcoef(a, b)[0, 1])}


def wick_structure_metrics(generated_prices: np.ndarray, actual_prices: np.ndarray) -> dict:
    """Higher-high/lower-low and turning-point behaviour on paths.

    `generated_prices` is (n_origins, S, H, 4) OHLC; `actual_prices` is
    (n_origins, H, 4).
    """
    gen = np.asarray(generated_prices, dtype=np.float64)
    act = np.asarray(actual_prices, dtype=np.float64)

    def _stats(paths: np.ndarray) -> dict:
        # paths: (N, H, 4) OHLC
        highs, lows, closes = paths[..., 1], paths[..., 2], paths[..., 3]
        hh = (highs[:, 1:] > highs[:, :-1]).mean()
        ll = (lows[:, 1:] < lows[:, :-1]).mean()
        hl = (lows[:, 1:] > lows[:, :-1]).mean()
        lh = (highs[:, 1:] < highs[:, :-1]).mean()
        up = closes[:, 1:] > closes[:, :-1]
        down = closes[:, 1:] < closes[:, :-1]
        turns_up = (up[:, :-1] & down[:, 1:]).mean()
        turns_down = (down[:, :-1] & up[:, 1:]).mean()
        return {
            "p_higher_high": float(hh), "p_lower_low": float(ll),
            "p_higher_low": float(hl), "p_lower_high": float(lh),
            "p_up_then_down": float(turns_up), "p_down_then_up": float(turns_down),
        }

    gen_flat = gen.reshape(-1, gen.shape[-2], gen.shape[-1])
    result = {"generated": _stats(gen_flat), "actual": _stats(act)}
    return result


def origin_regime_labels(actual_closes: np.ndarray, origin_close: np.ndarray,
                         prev_closes: np.ndarray) -> list[str]:
    """Reproducible regime tags for chart selection.

    Continuation: the realized horizon move exceeds the 75th percentile of
    |horizon moves| and shares the sign of the last pre-origin move.
    Reversal: large move against the last pre-origin sign.
    Consolidation: realized horizon range in the lowest quartile.
    High-volatility: realized horizon range in the top decile (overrides).

    `prev_closes` is the close immediately before each origin (same length as
    the origins).
    """
    act = np.asarray(actual_closes, dtype=np.float64)
    origin = np.asarray(origin_close, dtype=np.float64)
    move = act[:, -1] - origin
    span = act.max(axis=1) - act.min(axis=1)
    prev_sign = np.sign(origin - np.asarray(prev_closes, dtype=np.float64))
    move_mag = np.abs(move)
    q75 = np.quantile(move_mag, 0.75)
    span_q25 = np.quantile(span, 0.25)
    span_q90 = np.quantile(span, 0.90)
    labels = []
    for i in range(len(act)):
        if span[i] >= span_q90:
            labels.append("high_volatility")
        elif move_mag[i] >= q75 and np.sign(move[i]) == prev_sign[i] and prev_sign[i] != 0:
            labels.append("continuation")
        elif move_mag[i] >= q75 and prev_sign[i] != 0 and np.sign(move[i]) == -prev_sign[i]:
            labels.append("reversal")
        elif span[i] <= span_q25:
            labels.append("consolidation")
        else:
            labels.append("other")
    return labels
