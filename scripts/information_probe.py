"""Information probe: can simple causal models find directional signal?

Question (spec §6): does useful directional information exist in historical
OHLC sequences at all, and can simple models detect it? This probe fits
small, strictly causal feature models (multinomial logistic for candle
polarity and close-to-close direction; ridge for the signed cc return) on the
TRAIN partition and evaluates them on the exact selection-partition targets
used by directional_eval.py — alignment is inherited from the saved teacher
npz ``candle_index`` arrays, so timestamps, masking and target definitions
are identical to the OLM evaluation.

Features per target candle t (all computable from data up to t-1):
  lags 1..8 of cc, b, g; rolling means (3, 6, 12, 24) of cc and b;
  rolling std (12, 48) of cc; last-3 ranges; sign run-length ending at t-1.

Logistic regression: torch, full-batch Adam on standardized features fit on
train only. Ridge: closed-form with L2 chosen on a chronological 80/20 split
inside train (no validation data touched).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from olm.evaluation.class_baselines import class_frequencies
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data

CHECKPOINT_DEFAULT = (
    "artifacts/multitask_continuation/runs/cont_s4w4_seed7_resume-20261203T092159Z/"
    "checkpoints/best_continued.pt"
)
TOL = 2.0e-4
CLASS_MAP = {-1: 0, 0: 1, 1: 2}


def _logret(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.log(a / b)


def build_features(prices: np.ndarray, prev_close: np.ndarray) -> tuple[np.ndarray, dict]:
    """Causal features for every candle. Row t describes the state *before* candle t."""
    o, h, l, c = prices[:, 0], prices[:, 1], prices[:, 2], prices[:, 3]
    c_prev = np.concatenate([[np.nan], c[:-1]])
    cc = _logret(c, c_prev)          # close-to-close log return of the candle
    g = _logret(o, c_prev)           # opening displacement
    b = _logret(c, o)                # body
    rng = _logret(h, l)              # candle range
    body_abs = np.abs(b)
    up_wick = np.maximum(h, np.maximum(o, c)) - np.maximum(o, c)
    dn_wick = np.minimum(o, c) - np.minimum(h, np.maximum(o, c)) * 0  # placeholder

    n = len(c)
    cols: dict[str, np.ndarray] = {}
    for k in range(1, 9):
        for name, series in (("cc", cc), ("b", b), ("g", g)):
            shifted = np.full(n, np.nan)
            shifted[k:] = series[:-k]
            cols[f"{name}_lag{k}"] = shifted
    for w in (3, 6, 12, 24):
        for name, series in (("cc", cc), ("b", b)):
            means = np.full(n, np.nan)
            for t in range(w, n):
                means[t] = series[t - w: t].mean()
            cols[f"{name}_ma{w}"] = means
    for w in (12, 48):
        stds = np.full(n, np.nan)
        for t in range(w, n):
            stds[t] = cc[t - w: t].std()
        cols[f"cc_std{w}"] = stds
    for k in range(1, 4):
        shifted = np.full(n, np.nan)
        shifted[k:] = rng[:-k]
        cols[f"rng_lag{k}"] = shifted
    # sign run length ending at t-1 (0 if previous candle flat)
    sgn = np.sign(np.where(np.abs(cc) <= TOL, 0.0, cc))
    run = np.zeros(n)
    for t in range(1, n):
        if sgn[t - 1] == 0:
            run[t] = 0.0
        elif sgn[t - 1] == sgn[t - 2 if t >= 2 else -1]:
            run[t] = run[t - 1] + sgn[t - 1]
        else:
            run[t] = sgn[t - 1]
    cols["cc_run"] = run
    names = sorted(cols)
    x = np.stack([cols[k] for k in names], axis=1)
    meta = {"names": names, "cc": cc, "g": g, "b": b}
    return x, meta


def labels_from(series: np.ndarray) -> np.ndarray:
    lab = np.where(series > TOL, 1, np.where(series < -TOL, -1, 0))
    return lab.astype(np.int64)


def eligible_rows(ts: np.ndarray, prices: np.ndarray, window: int = 48) -> np.ndarray:
    """Rows whose neighbourhood matches OLM's target universe.

    OLM's candidate samples require a contiguous 5-minute history and exclude
    degenerate candles. The raw array contains zero-range candles (mostly the
    last bar before data gaps; 96% flat) that OLM's windows never target.
    Including them inflates probe accuracy with trivially-predictable flat
    rows (found and fixed during the fold audit). A row is eligible here when
    (a) the previous ``window`` bars are contiguous 5-minute bars, and
    (b) the candle itself is not degenerate (positive range).
    """
    n = len(ts)
    ok = np.zeros(n, dtype=bool)
    # infer the bar step from the data (5 min for M5, 15 min for M15)
    diffs = np.diff(ts[: min(2000, n)])
    step = np.timedelta64(int(np.median(diffs / np.timedelta64(1, "m"))), "m")
    contiguous = np.ones(n, dtype=bool)
    for k in range(1, window + 1):
        shifted = np.zeros(n, dtype=bool)
        shifted[k:] = (ts[k:] - ts[:-k]) == k * step
        contiguous &= shifted
    rng = prices[:, 1] - prices[:, 2]
    non_degenerate = rng > 0
    ok[window:] = contiguous[window:] & non_degenerate[window:]
    return np.where(ok)[0]


class _Logistic(torch.nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(d, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def fit_logistic(x_tr: np.ndarray, y_tr: np.ndarray, iters: int = 400, seed: int = 7):
    torch.manual_seed(seed)
    mean = np.nanmean(x_tr, axis=0)
    std = np.nanstd(x_tr, axis=0) + 1e-12
    xs = (x_tr - mean) / std
    xt = torch.tensor(xs, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    model = _Logistic(x_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(iters):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(xt), yt)
        loss.backward()
        opt.step()
    return model, mean, std


def predict_logistic(model, mean, std, x: np.ndarray) -> np.ndarray:
    xs = (np.nan_to_num(x, nan=0.0) - mean) / std
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(xs, dtype=torch.float32)), dim=-1).numpy()


def fit_ridge(x_tr: np.ndarray, y_tr: np.ndarray, lam_grid=(1e-4, 1e-3, 1e-2, 1e-1)):
    """Closed-form ridge with L2 picked on a chronological in-train split."""
    n_tr = int(0.8 * len(y_tr))
    xa, ya = x_tr[:n_tr], y_tr[:n_tr]
    xb, yb = x_tr[n_tr:], y_tr[n_tr:]
    mean = np.nanmean(xa, axis=0)
    std = np.nanstd(xa, axis=0) + 1e-12
    xa_s = np.nan_to_num((xa - mean) / std)
    xb_s = np.nan_to_num((xb - mean) / std)
    best, best_lam = None, None
    for lam in lam_grid:
        a = np.hstack([xa_s, np.ones((len(xa_s), 1))])
        ata = a.T @ a + lam * np.eye(a.shape[1])
        w = np.linalg.solve(ata, a.T @ ya)
        pred_b = np.hstack([xb_s, np.ones((len(xb_s), 1))]) @ w
        mse = float(((pred_b - yb) ** 2).mean())
        if best is None or mse < best:
            best, best_lam = mse, lam
    x_full = np.nan_to_num((x_tr - mean) / std)
    a = np.hstack([x_full, np.ones((len(x_full), 1))])
    ata = a.T @ a + best_lam * np.eye(a.shape[1])
    w = np.linalg.solve(ata, a.T @ y_tr)
    def predict(x: np.ndarray) -> np.ndarray:
        xs = np.hstack([np.nan_to_num((x - mean) / std), np.ones((len(x), 1))])
        return xs @ w
    return predict, {"lam": best_lam, "internal_mse": best}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    parser.add_argument("--teacher-dir", default="artifacts/reports/directional")
    parser.add_argument("--out", default="artifacts/reports/information_probe/information_probe.json")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(payload, base=MultiTaskConfig(data_root="data"), data_root="data",
                                    out_root="tmp", run_name="probe", threads=8, eval_samples=8,
                                    epochs=1, max_steps=0, log_every=1, checkpoint_every_steps=1,
                                    patience=1)
    data = load_multitask_data(config)
    results = {}
    valid_rows_cache = {}
    for task, tf, npz_name in (("m5", "5min", "teacher_m5.npz"), ("m15", "15min", "teacher_m15.npz")):
        started = time.perf_counter()
        own = data.arrays[tf]
        npz = np.load(Path(args.teacher_dir) / npz_name)
        sel_idx = npz["candle_index"]
        sel_mask = npz["in_selection"].astype(bool)
        target_idx = sel_idx[sel_mask]

        x_all, meta = build_features(own.prices, own.prev_close)
        train_end = np.datetime64(str(data.meta["boundaries"]["train_end"]).replace("+00:00", ""))
        train_mask = own.ts < train_end
        elig = eligible_rows(own.ts, own.prices)
        valid_rows = elig[train_mask[elig] & ~np.isnan(x_all[elig]).any(axis=1)]
        valid_rows_cache[task] = valid_rows
        cc, g, b = meta["cc"], meta["g"], meta["b"]

        results[task] = {}
        # --- candle polarity (body) ---
        y_body_all = labels_from(b) + 1  # indices {0,1,2} for cross-entropy
        y_tr = y_body_all[valid_rows]
        model, mean, std = fit_logistic(x_all[valid_rows], y_tr, seed=args.seed)
        probs = predict_logistic(model, mean, std, x_all[target_idx])
        y_eval = y_body_all[target_idx]
        pred = probs.argmax(axis=1)
        acc = float((pred == y_eval).mean())
        freq = class_frequencies(y_eval - 1)
        ref = max(freq.values())
        conf = np.eye(3)[y_eval]
        brier = float(((probs - conf) ** 2).sum(-1).mean())
        brier_ref = float(((np.array([freq[-1], freq[0], freq[1]]) - conf) ** 2).sum(-1).mean())
        results[task]["body"] = {
            "accuracy": acc, "no_skill_majority": ref, "lift": acc - ref,
            "ternary_brier": brier, "unconditional_brier": brier_ref,
            "brier_skill": 1 - brier / brier_ref,
            "prob_up_mean": float(probs[:, 2].mean()), "actual_up_rate": freq[1],
        }
        # --- close-to-close direction ---
        y_cc_all = labels_from(cc) + 1
        y_tr = y_cc_all[valid_rows]
        model, mean, std = fit_logistic(x_all[valid_rows], y_tr, seed=args.seed)
        probs = predict_logistic(model, mean, std, x_all[target_idx])
        y_eval = y_cc_all[target_idx]
        pred = probs.argmax(axis=1)
        acc = float((pred == y_eval).mean())
        freq = class_frequencies(y_eval - 1)
        ref = max(freq.values())
        conf = np.eye(3)[y_eval]
        brier = float(((probs - conf) ** 2).sum(-1).mean())
        brier_ref = float(((np.array([freq[-1], freq[0], freq[1]]) - conf) ** 2).sum(-1).mean())
        results[task]["cc"] = {
            "accuracy": acc, "no_skill_majority": ref, "lift": acc - ref,
            "ternary_brier": brier, "unconditional_brier": brier_ref,
            "brier_skill": 1 - brier / brier_ref,
            "prob_up_mean": float(probs[:, 2].mean()), "actual_up_rate": freq[1],
        }
        # --- signed cc regression ---
        y_signed_all = cc
        ridge_predict, ridge_info = fit_ridge(x_all[valid_rows], y_signed_all[valid_rows])
        pred_signed = ridge_predict(x_all[target_idx])
        actual_signed = y_signed_all[target_idx]
        persist = np.zeros_like(actual_signed)  # persistence predicts zero change? No: cc persistence = 0
        # persistence for signed cc: previous cc value
        persist = meta["cc"][target_idx - 1]
        mae_model = float(np.abs(pred_signed - actual_signed).mean())
        mae_persist = float(np.abs(persist - actual_signed).mean())
        corr = float(np.corrcoef(pred_signed, actual_signed)[0, 1])
        rank_p = np.argsort(np.argsort(pred_signed))
        rank_a = np.argsort(np.argsort(actual_signed))
        spearman = float(np.corrcoef(rank_p, rank_a)[0, 1])
        rank_pp = np.argsort(np.argsort(persist))
        spearman_persist = float(np.corrcoef(rank_pp, rank_a)[0, 1])
        results[task]["signed"] = {
            "ridge_lam": ridge_info["lam"],
            "mae": mae_model, "mae_persistence": mae_persist,
            "pearson": corr, "spearman": spearman,
            "spearman_persistence": spearman_persist,
            "pred_std": float(pred_signed.std()), "actual_std": float(actual_signed.std()),
        }
        results[task]["runtime_seconds"] = time.perf_counter() - started
        print(f"[{task}] body lift={results[task]['body']['lift']:+.4f} "
              f"cc lift={results[task]['cc']['lift']:+.4f} "
              f"signed spearman={spearman:+.4f} (persist {spearman_persist:+.4f})", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    # persist row-aligned predictions for paired bootstrap comparisons
    npz_path = out.parent / "probe_predictions.npz"
    arrays = {}
    for task, tf, npz_name in (("m5", "5min", "teacher_m5.npz"), ("m15", "15min", "teacher_m15.npz")):
        own = data.arrays[tf]
        npz = np.load(Path(args.teacher_dir) / npz_name)
        sel_idx = npz["candle_index"][npz["in_selection"].astype(bool)]
        x_all, meta = build_features(own.prices, own.prev_close)
        cc, b = meta["cc"], meta["b"]
        y_body = labels_from(b[sel_idx]) + 1
        model, mean, std = fit_logistic(x_all[valid_rows_cache[task]], (labels_from(b[valid_rows_cache[task]]) + 1), seed=args.seed)
        pb = predict_logistic(model, mean, std, x_all[sel_idx])
        y_cc = labels_from(cc[sel_idx]) + 1
        model, mean, std = fit_logistic(x_all[valid_rows_cache[task]], (labels_from(cc[valid_rows_cache[task]]) + 1), seed=args.seed)
        pc = predict_logistic(model, mean, std, x_all[sel_idx])
        arrays[f"{task}/target_idx"] = sel_idx
        arrays[f"{task}/target_ts"] = own.ts[sel_idx]
        arrays[f"{task}/probs_body"] = pb
        arrays[f"{task}/probs_cc"] = pc
        arrays[f"{task}/actual_body"] = labels_from(b[sel_idx])
        arrays[f"{task}/actual_cc"] = labels_from(cc[sel_idx])
    np.savez_compressed(npz_path, **arrays)
    print("wrote", out, "and", npz_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
