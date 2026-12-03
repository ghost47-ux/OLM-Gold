"""EWMA (RiskMetrics-style) conditional-volatility benchmark.

A GARCH-family reference without the `arch` dependency: the EWMA conditional
variance

    sigma2_t = lambda * sigma2_{t-1} + (1 - lambda) * r_{t-1}^2

with lambda = 0.94 (the RiskMetrics daily value; for 5-minute returns we also
scan lambda in {0.90, 0.94, 0.97, 0.99} on an in-train chronological split).
Evaluated as a probabilistic model of the cc log return: Gaussian NLL and
CRPS against the actual next-candle cc, plus the volatility-clustering check
(autocorrelation of |r|). Fit and evaluated on the same chronological folds
as the other probes; training-region statistics only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def ewma_sigma2(r: np.ndarray, lam: float) -> np.ndarray:
    """sigma2_t uses data up to t-1 (strictly causal). r[0] variance is the sample var."""
    n = len(r)
    sigma2 = np.empty(n)
    var0 = float(np.var(r[: min(1000, n)])) + 1e-18
    prev = var0
    for t in range(n):
        sigma2[t] = prev
        prev = lam * prev + (1 - lam) * (r[t] ** 2 if np.isfinite(r[t]) else 0.0)
    return sigma2


def gaussian_crps(mu: np.ndarray, sigma: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Analytic CRPS of N(mu, sigma) against observations x."""
    z = (x - mu) / sigma
    Phi = 0.5 * (1 + np.vectorize(np.math.erf)(z / np.sqrt(2))) if False else 0.5 * (1 + _erf(z / np.sqrt(2)))
    phi = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    return sigma * (z * (2 * Phi - 1) + 2 * phi - 1 / np.sqrt(np.pi))


def _erf(x: np.ndarray) -> np.ndarray:
    return np.vectorize(_erf_scalar)(x)


def _erf_scalar(x: float) -> float:
    import math
    return math.erf(x)


def pick_lambda(train_r: np.ndarray) -> tuple[float, dict]:
    """Pick lambda on a chronological 80/20 in-train split by Gaussian NLL."""
    n_split = int(0.8 * len(train_r))
    best, best_lam = None, None
    table = {}
    for lam in (0.90, 0.94, 0.97, 0.99):
        sigma2 = ewma_sigma2(train_r, lam)[n_split:]
        x = train_r[n_split:]
        nll = float(0.5 * (np.log(2 * np.pi * sigma2) + x ** 2 / sigma2).mean())
        table[lam] = nll
        if best is None or nll < best:
            best, best_lam = nll, lam
    return best_lam, table


def evaluate(train_r: np.ndarray, eval_r: np.ndarray) -> dict:
    lam, table = pick_lambda(train_r)
    sigma2 = ewma_sigma2(eval_r, lam)
    sigma = np.sqrt(sigma2)
    nll = float(0.5 * (np.log(2 * np.pi * sigma2) + eval_r ** 2 / sigma2).mean())
    crps = float(gaussian_crps(np.zeros_like(eval_r), sigma, eval_r).mean())
    abs_r = np.abs(eval_r[np.isfinite(eval_r)])
    if len(abs_r) > 50:
        ac1 = float(np.corrcoef(abs_r[1:], abs_r[:-1])[0, 1])
        ac5 = float(np.corrcoef(abs_r[5:], abs_r[:-5])[0, 1])
    else:
        ac1 = ac5 = float("nan")
    return {"lambda": lam, "lambda_selection_nll": table, "gaussian_nll": nll,
            "crps": crps, "abs_r_autocorr_1": ac1, "abs_r_autocorr_5": ac5,
            "sigma_mean": float(sigma.mean()), "r_std": float(np.nanstd(eval_r))}


if __name__ == "__main__":
    from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
    from olm.multitask.data import load_multitask_data
    import torch
    from scripts.information_probe import CHECKPOINT_DEFAULT

    payload = torch.load(CHECKPOINT_DEFAULT, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(payload, base=MultiTaskConfig(data_root="data"), data_root="data",
                                    out_root="tmp", run_name="garch", threads=8, eval_samples=8,
                                    epochs=1, max_steps=0, log_every=1, checkpoint_every_steps=1,
                                    patience=1)
    data = load_multitask_data(config)
    results = {}
    for task, tf in (("m5", "5min"), ("m15", "15min")):
        own = data.arrays[tf]
        c = own.prices[:, 3]
        r = np.log(c[1:] / c[:-1])
        ts = own.ts[1:]
        boundaries = data.meta["boundaries"]
        train_end = np.datetime64(str(boundaries["train_end"]).replace("+00:00", ""))
        val_end = np.datetime64(str(boundaries["val_end"]).replace("+00:00", ""))
        train_r = r[ts < train_end]
        eval_r = r[(ts >= train_end) & (ts < val_end)]
        results[task] = evaluate(train_r, eval_r)
        print(task, json.dumps(results[task], default=str)[:220])
    out = Path("artifacts/reports/information_probe/ewma_volatility.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out)
