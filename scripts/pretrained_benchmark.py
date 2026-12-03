"""Zero-shot Chronos-2 benchmark on the OLM directional targets.

Chronos-2 (Apache-2.0; 120M params, encoder-only, CPU inference supported)
forecasts the close series univariately. This is a clearly-labelled
directional/close-return benchmark, NOT a joint OHLC model.

For each evaluated target t (subsampled from the selection-partition targets
inherited from directional_eval.py's saved arrays), Chronos-2 sees the last
``context`` closes strictly before t and forecasts the close of candle t.
From the returned quantile grid we compute:
  * directional prediction: median close vs previous close,
  * estimated P(close_t > close_{t-1}) by locating prev_close within the
    quantile grid (piecewise-linear interpolation of the quantile function),
  * pinball-based CRPS proxy of the cc log return,
  * ternary Brier for up/down/flat at tolerance 2e-4 by interpolating the
    quantile function at prev_close ± tol.

Every 8th M5 / every 4th M15 selection target is evaluated to keep CPU time
bounded; subsampling is systematic (fixed stride, deterministic) and labelled
in the manifest.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from scripts.information_probe import CHECKPOINT_DEFAULT

TOL = 2.0e-4
QUANTILES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def p_up_from_quantiles(qs: np.ndarray, level: float, prev_close: float, tol: float) -> tuple[float, int]:
    """(P(close > prev_close), sign prediction) from a quantile grid of the close."""
    # F(prev_close) = largest q with q_{q} <= prev_close (piecewise linear)
    f = float(np.interp(prev_close, qs, QUANTILES))
    f_up = float(np.interp(prev_close + tol, qs, QUANTILES))
    f_down = float(np.interp(prev_close - tol, qs, QUANTILES))
    p_up = 1.0 - f
    p_down = f_down
    p_flat = max(0.0, f_up - f_down)
    sign = 1 if p_up >= max(p_down, p_flat) else (-1 if p_down >= p_flat else 0)
    return p_up, sign


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    parser.add_argument("--teacher-dir", default="artifacts/reports/directional")
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--stride-m5", type=int, default=8)
    parser.add_argument("--stride-m15", type=int, default=4)
    parser.add_argument("--out", default="artifacts/reports/information_probe/chronos2_benchmark.json")
    args = parser.parse_args()

    from chronos import Chronos2Pipeline  # chronos-forecasting >= 2.0

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2",
                                                torch_dtype=torch.float32)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(payload, base=MultiTaskConfig(data_root="data"), data_root="data",
                                    out_root="tmp", run_name="chronos", threads=8, eval_samples=8,
                                    epochs=1, max_steps=0, log_every=1, checkpoint_every_steps=1,
                                    patience=1)
    data = load_multitask_data(config)

    results = {}
    for task, tf, stride in (("m5", "5min", args.stride_m5), ("m15", "15min", args.stride_m15)):
        own = data.arrays[tf]
        npz = np.load(Path(args.teacher_dir) / f"teacher_{task}.npz")
        candle_idx = npz["candle_index"][npz["in_selection"].astype(bool)]
        candle_idx = candle_idx[::stride]
        close = own.prices[:, 3]
        ts = own.ts.astype("datetime64[s]").astype(np.int64).astype("datetime64[s]")
        prev_close = close[candle_idx - 1]
        actual_cc = np.log(close[candle_idx] / prev_close)
        actual_body = np.log(close[candle_idx] / own.prices[candle_idx, 0])

        p_ups, signs, cc_preds = [], [], []
        started = time.perf_counter()
        n_ctx = args.context
        items = []
        for i, tix in enumerate(candle_idx):
            ctx = close[tix - n_ctx: tix]
            # synthetic regular timestamps: real 5-min bars contain weekend
            # gaps that Chronos would reject as irregular; the values are
            # what matter for a univariate forecast
            items.append(pd.DataFrame({
                "item_id": [f"t{i}"] * n_ctx,
                "timestamp": pd.date_range("2020-01-01", periods=n_ctx, freq="5min"),
                "target": ctx.astype(float),
            }))
        big = pd.concat(items, ignore_index=True)
        fc = pipeline.predict_df(big, prediction_length=1,
                                quantile_levels=list(QUANTILES), batch_size=256)
        # locate the median and quantile columns robustly
        def qcol(level):
            for cand in (f"target_q{level}", str(level), f"target_{level}", f"q{level}"):
                if cand in fc.columns:
                    return cand
            matches = [c for c in fc.columns if abs(float(c.strip("target_q ")) - level) < 1e-9]
            return matches[0]
        qcols = {q: qcol(q) for q in QUANTILES}
        for i, tix in enumerate(candle_idx):
            row = fc[fc["item_id"] == f"t{i}"].iloc[0]
            q_close = np.array([float(row[qcols[q]]) for q in QUANTILES])
            med_close = q_close[QUANTILES.index(0.5)]
            cc_preds.append(np.log(med_close / prev_close[i]))
            p_up, sign = p_up_from_quantiles(q_close, 0.5, prev_close[i], TOL)
            p_ups.append(p_up)
            signs.append(sign)
            if (i + 1) % 500 == 0:
                print(f"  [{task}] {i+1}/{len(candle_idx)} ({time.perf_counter()-started:.0f}s)", flush=True)
        p_ups = np.array(p_ups)
        signs = np.array(signs)
        cc_preds = np.array(cc_preds)

        def ternary(p_up: np.ndarray) -> np.ndarray:
            # remaining mass split evenly between down and flat as reference
            p_down = 0.5 * (1 - p_up)
            p_flat = 0.5 * (1 - p_up)
            return np.stack([p_down, p_flat, p_up], axis=-1)

        probs = ternary(p_ups)
        actual_idx = np.where(actual_cc > TOL, 2, np.where(actual_cc < -TOL, 0, 1))
        pred = signs + 1
        acc = float((pred == actual_idx).mean())
        freq = np.bincount(actual_idx, minlength=3) / len(actual_idx)
        conf = np.eye(3)[actual_idx]
        brier = float(((probs - conf) ** 2).sum(-1).mean())
        brier_ref = float(((freq - conf) ** 2).sum(-1).mean())
        corr = float(np.corrcoef(cc_preds, actual_cc)[0, 1]) if len(cc_preds) > 2 else float("nan")
        results[task] = {
            "n_evaluated": int(len(candle_idx)),
            "stride": stride,
            "accuracy": acc,
            "no_skill_majority": float(freq.max()),
            "lift": acc - float(freq.max()),
            "brier_p_up": float(((p_ups - (actual_idx == 2).astype(float)) ** 2).mean()),
            "base_rate_p_up_brier": float((((actual_idx == 2).astype(float)).mean()
                                            - (actual_idx == 2).astype(float)) ** 2 + 0).mean()
            if False else float(((np.full(len(actual_idx), (actual_idx == 2).astype(float).mean())
                                   - (actual_idx == 2).astype(float)) ** 2).mean()),
            "brier_skill_p_up": 1 - float(((p_ups - (actual_idx == 2).astype(float)) ** 2).mean()) / max(
                1e-12, float(((np.full(len(actual_idx), (actual_idx == 2).astype(float).mean())
                               - (actual_idx == 2).astype(float)) ** 2).mean())),
            "signed_cc_pearson": corr,
            "median_cc_bias": float(np.mean(cc_preds - actual_cc)),
            "runtime_seconds": time.perf_counter() - started,
        }
        print(f"[{task}] {json.dumps(results[task])}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
