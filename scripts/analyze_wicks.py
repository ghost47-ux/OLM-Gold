"""Empirical wick diagnostics on training and validation rows only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from olm.data.encoding import EPS_WICK, softplus_np
from olm.multitask.config import MultiTaskConfig
from olm.multitask.data import load_multitask_data


def _quantiles(x: np.ndarray) -> dict:
    q = np.quantile(x, [0.5, 0.9, 0.95, 0.99, 0.999])
    return {
        "mean": float(x.mean()), "std": float(x.std()),
        "p50": float(q[0]), "p90": float(q[1]), "p95": float(q[2]),
        "p99": float(q[3]), "p999": float(q[4]), "max": float(x.max()),
    }


def main() -> None:
    task = MultiTaskConfig()
    data = load_multitask_data(task)
    manifest = json.loads((Path(task.data_root) / "manifests" / "prepared_XAU_USD.json").read_text())
    train_end = np.datetime64(str(manifest["boundaries"]["train_end"]).replace("+00:00", ""))
    val_end = np.datetime64(str(manifest["boundaries"]["val_end"]).replace("+00:00", ""))
    out = {}
    for name in ("5min", "15min"):
        series = data.arrays[name]
        normalizer = data.normalizers[name]
        model_raw = series.coords * normalizer.std + normalizer.mean
        u = np.maximum(softplus_np(model_raw[:, 2]) - EPS_WICK, 0.0)
        d = np.maximum(softplus_np(model_raw[:, 3]) - EPS_WICK, 0.0)
        ts = series.ts.astype("datetime64[s]")
        dow = (ts.astype("datetime64[D]").astype(np.int64) + 3) % 7
        for split, mask in (
            ("train", (ts < train_end) & (dow < 5)),
            ("validation", (ts >= train_end) & (ts < val_end) & (dow < 5)),
        ):
            out[f"{name}:{split}"] = {
                "rows": int(mask.sum()),
                "upper_zero_fraction": float((u[mask] <= 1e-9).mean()),
                "lower_zero_fraction": float((d[mask] <= 1e-9).mean()),
                "upper_positive": _quantiles(u[mask][u[mask] > 1e-9]),
                "lower_positive": _quantiles(d[mask][d[mask] > 1e-9]),
                "upper_all": _quantiles(u[mask]),
                "lower_all": _quantiles(d[mask]),
            }
    target = Path(task.out_root) / "wick_empirical.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
