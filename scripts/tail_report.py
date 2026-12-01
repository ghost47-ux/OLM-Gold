"""Tail, range, and calibration diagnostics for one frozen checkpoint.

The distinction that matters:

* ``sample_range_draw`` is the distribution of one Monte Carlo draw;
* ``sample_range_per_context_mean`` is each context's mean over draws;
* a maximum over draws is reported separately and is never called a mean.

Draws are streamed in chunks so 4,096 and 16,384 samples do not require
holding every draw in memory.  Normalization uses the mean high-low range of
up to 20 candles available strictly before each target timestamp.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from olm.multitask.config import config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.evaluation import _apply_coordinate_scales, decode_coords
from olm.multitask.model import build_multitask_model


def _quantiles(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"count": 0}
    q = np.quantile(values, [0.5, 0.9, 0.95, 0.99, 0.999])
    return {"count": int(values.size), "mean": float(values.mean()),
            "std": float(values.std()), "p50": float(q[0]), "p90": float(q[1]),
            "p95": float(q[2]), "p99": float(q[3]), "p999": float(q[4]),
            "max": float(values.max())}


def _trailing_range(ts: np.ndarray, prices: np.ndarray, target_ts: np.ndarray,
                    window: int = 20) -> np.ndarray:
    ts = np.asarray(ts).astype("datetime64[s]")
    target_ts = np.asarray(target_ts).astype("datetime64[s]")
    bounds = np.searchsorted(ts, target_ts, side="left")
    ranges = prices[:, 1] - prices[:, 2]
    out = np.full(len(target_ts), np.nan, dtype=np.float64)
    for i, end in enumerate(bounds):
        if end <= 0:
            continue
        lo = max(0, int(end) - window)
        block = ranges[lo:int(end)]
        if len(block):
            out[i] = float(np.mean(block))
    return out


def _strata(ts: np.ndarray, actual: dict[str, np.ndarray],
            trailing: np.ndarray) -> dict[str, np.ndarray]:
    ts = np.asarray(ts).astype("datetime64[s]")
    hours = (ts.astype("datetime64[h]").astype(np.int64) % 24).astype(int)
    finite = np.isfinite(trailing)
    if finite.sum() >= 3:
        q1, q2 = np.quantile(trailing[finite], [1.0 / 3.0, 2.0 / 3.0])
    else:
        q1 = q2 = np.nan
    directional = np.abs(actual["b"]) >= np.median(np.abs(actual["b"]))
    return {
        "quiet": trailing <= q1,
        "ordinary": (trailing > q1) & (trailing <= q2),
        "high": trailing > q2,
        "directional": directional,
        "consolidation": ~directional,
        "session_transition": np.isin(hours, [0, 1, 7, 8, 13, 14, 21, 22]),
    }


def _stratified_indices(dataset, own, limit: int) -> np.ndarray:
    """Equal-count quiet/ordinary/high trailing-range context sample."""
    base_ds = dataset.dataset
    indices = np.asarray(dataset.indices, dtype=np.int64)
    starts = base_ds.starts[indices]
    s = starts + 1
    ranges = np.zeros(len(s), dtype=np.float64)
    for i, end in enumerate(s):
        lo = max(0, int(end) - 20)
        block = own.prices[lo:int(end), 1] - own.prices[lo:int(end), 2]
        ranges[i] = float(block.mean()) if len(block) else np.nan
    finite = np.isfinite(ranges)
    if finite.sum() < 6:
        return np.linspace(0, len(indices) - 1, min(limit, len(indices))).astype(np.int64)
    q1, q2 = np.quantile(ranges[finite], [1.0 / 3.0, 2.0 / 3.0])
    groups = [np.where(finite & (ranges <= q1))[0],
              np.where(finite & (ranges > q1) & (ranges <= q2))[0],
              np.where(finite & (ranges > q2))[0]]
    per = max(1, int(math.ceil(limit / 3.0)))
    chosen = []
    for group in groups:
        if len(group) == 0:
            continue
        take = np.linspace(0, len(group) - 1, min(per, len(group))).astype(np.int64)
        chosen.append(group[take])
    out = np.sort(np.concatenate(chosen)) if chosen else np.arange(min(limit, len(indices)))
    return out


def _coordinates(prices: np.ndarray, prev_close: np.ndarray) -> dict[str, np.ndarray]:
    o, h, l, c = (prices[..., i] for i in range(4))
    top = np.maximum(o, c)
    bottom = np.minimum(o, c)
    return {
        "g": np.log(o / np.maximum(prev_close, 1e-12)),
        "b": np.log(c / np.maximum(o, 1e-12)),
        "upper": np.log(h / top),
        "lower": np.log(bottom / np.maximum(l, 1e-12)),
        "range": h - l,
        "body": np.abs(c - o),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--partition", default="calibration_assess")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--target-limit", type=int, default=0)
    parser.add_argument("--stratified", action="store_true",
                        help="equal-count quiet/ordinary/high trailing-range contexts")
    parser.add_argument("--calibration")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.samples < 1 or args.chunk_size < 1:
        raise ValueError("samples and chunk size must be positive")
    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = config_from_checkpoint(payload)
    data = load_multitask_data(config)
    model = build_multitask_model(config, data.meta["temporal_dim"]).to(args.device)
    model.load_state_dict(payload["model_state"]); model.eval()
    scales = json.loads(Path(args.calibration).read_text(encoding="utf-8")) if args.calibration else {}
    report = {"checkpoint": str(Path(args.checkpoint).resolve()), "samples": args.samples,
              "chunk_size": args.chunk_size, "target_limit": args.target_limit, "tasks": {}}
    for task in ("m5", "m15"):
        dataset = data.validation_partitions(task)[args.partition]
        own = data.arrays["5min" if task == "m5" else "15min"]
        if args.target_limit and args.target_limit < len(dataset):
            if args.stratified:
                indices = _stratified_indices(dataset, own, args.target_limit)
            else:
                indices = np.linspace(0, len(dataset) - 1, args.target_limit).astype(np.int64)
            dataset = Subset(dataset, indices.tolist())
        loader = DataLoader(dataset, batch_size=config.eval_batch_size, shuffle=False)
        generator = torch.Generator().manual_seed(args.seed + (0 if task == "m5" else 1))
        draws = {name: [] for name in ("range", "norm_range", "upper", "lower", "body", "g", "b")}
        actual_rows = {name: [] for name in ("range", "upper", "lower", "body", "g", "b")}
        context_mean, context_max, target_ts_all, trailing_all = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                target = batch["target"]
                mask = batch.get("target_mask")
                mask = (torch.ones(target.shape[:2], dtype=torch.bool) if mask is None
                        else mask.reshape(target.shape[:2]))
                out = model.forward_task(batch, task)
                entry = scales.get(task)
                if isinstance(entry, dict):
                    entry = entry.get("coordinate_scales")
                if entry:
                    _apply_coordinate_scales(out, entry)
                prev_all = batch["target_prev_close"].reshape(-1).numpy()
                actual_prices = batch["target_prices"].reshape(-1, 4).numpy()
                valid = mask.reshape(-1).numpy().astype(bool)
                target_ts = batch["target_ts"].reshape(-1).numpy()[valid]
                actual_prices = actual_prices[valid]
                prev = prev_all[valid]
                trailing = _trailing_range(own.ts, own.prices, target_ts)
                actual = _coordinates(actual_prices, prev)
                for name in actual_rows:
                    actual_rows[name].append(actual[name])
                target_ts_all.append(target_ts)
                trailing_all.append(trailing)
                running = np.zeros(len(actual_prices), dtype=np.float64)
                running_max = np.zeros(len(actual_prices), dtype=np.float64)
                structured = hasattr(out, "signed_tril")
                for start in range(0, args.samples, args.chunk_size):
                    n = min(args.chunk_size, args.samples - start)
                    sam = out.sample_many(n, generator=generator).reshape(-1, n, 4)
                    prices = decode_coords(data.normalizer_for(task), sam.numpy(),
                                           prev_all[:, None], normalized=not structured)[valid]
                    coords = _coordinates(prices, prev[:, None])
                    running += coords["range"].sum(axis=1)
                    running_max = np.maximum(running_max, coords["range"].max(axis=1))
                    draws["range"].append(coords["range"].reshape(-1))
                    draws["upper"].append(coords["upper"].reshape(-1))
                    draws["lower"].append(coords["lower"].reshape(-1))
                    draws["body"].append(coords["body"].reshape(-1))
                    draws["g"].append(coords["g"].reshape(-1))
                    draws["b"].append(coords["b"].reshape(-1))
                    norm = coords["range"] / trailing[:, None]
                    draws["norm_range"].append(norm[np.isfinite(norm)].reshape(-1))
                context_mean.append(running / args.samples)
                context_max.append(running_max)
        actual = {name: np.concatenate(rows) for name, rows in actual_rows.items()}
        draw = {name: np.concatenate(rows) for name, rows in draws.items()}
        mean_range = np.concatenate(context_mean)
        max_range = np.concatenate(context_max)
        target_ts = np.concatenate(target_ts_all)
        trailing = np.concatenate(trailing_all)
        actual_norm = actual["range"] / trailing
        p999 = float(np.quantile(actual["range"], 0.999))
        p99 = float(np.quantile(actual["range"], 0.99))
        exceed999 = draw["range"] > p999
        exceed99 = draw["range"] > p99
        groups = _strata(target_ts, actual, trailing)
        group_summary = {}
        for name, group in groups.items():
            group = np.asarray(group, dtype=bool)
            if group.sum() == 0:
                continue
            idx = np.repeat(group, args.samples)
            group_summary[name] = {
                "contexts": int(group.sum()),
                "actual_range": _quantiles(actual["range"][group]),
                "sample_range_draw": _quantiles(draw["range"][idx]),
                "sample_range_per_context_mean": _quantiles(mean_range[group]),
                "sample_upper": _quantiles(draw["upper"][idx]),
                "actual_upper": _quantiles(actual["upper"][group]),
                "sample_lower": _quantiles(draw["lower"][idx]),
                "actual_lower": _quantiles(actual["lower"][group]),
                "sample_range_over_actual_p999": float(exceed999[idx].mean()),
            }
        report["tasks"][task] = {
            "count": int(len(actual["range"])), "draws": int(args.samples),
            "actual_upper": _quantiles(actual["upper"]),
            "actual_lower": _quantiles(actual["lower"]),
            "sampled_upper": _quantiles(draw["upper"]),
            "sampled_lower": _quantiles(draw["lower"]),
            "sampled_body": _quantiles(draw["body"]),
            "sampled_g": _quantiles(draw["g"]), "sampled_b": _quantiles(draw["b"]),
            "actual_upper_zero_fraction": float((actual["upper"] <= 1e-9).mean()),
            "actual_lower_zero_fraction": float((actual["lower"] <= 1e-9).mean()),
            "sampled_upper_zero_fraction": float((draw["upper"] <= 1e-9).mean()),
            "sampled_lower_zero_fraction": float((draw["lower"] <= 1e-9).mean()),
            "actual_range": _quantiles(actual["range"]),
            "sample_range_draw": _quantiles(draw["range"]),
            "sample_range_per_context_mean": _quantiles(mean_range),
            "sample_range_max_over_draws_per_context": _quantiles(max_range),
            "actual_range_over_trailing": _quantiles(actual_norm),
            "sample_range_over_trailing": _quantiles(draw["norm_range"]),
            "sample_range_draw_over_actual_p999": float(exceed999.mean()),
            "sample_range_draw_over_actual_p99": float(exceed99.mean()),
            "sample_range_context_mean_se": float(mean_range.std() / np.sqrt(max(1, len(mean_range)))),
            "sample_range_context_mean_relative_se": float(
                mean_range.std() / np.sqrt(max(1, len(mean_range))) / max(mean_range.mean(), 1e-12)),
            "strata": group_summary,
        }
        print(json.dumps({task: {k: v for k, v in report["tasks"][task].items()
                                  if k != "strata"}}, indent=2)[:4500], flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()