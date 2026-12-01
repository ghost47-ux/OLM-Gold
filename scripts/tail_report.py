"""Wick-tail and sample-score diagnostics for one frozen checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from olm.multitask.config import config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.evaluation import _apply_coordinate_scales, decode_coords
from olm.multitask.model import build_multitask_model


def _quantiles(values: np.ndarray) -> dict:
    if values.size == 0:
        return {"count": 0}
    q = np.quantile(values, [0.5, 0.9, 0.95, 0.99, 0.999])
    return {"count": int(values.size), "mean": float(values.mean()),
            "p50": float(q[0]), "p90": float(q[1]), "p95": float(q[2]),
            "p99": float(q[3]), "p999": float(q[4]), "max": float(values.max())}


def _wicks(prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o, h, l, c = (prices[..., i] for i in range(4))
    upper = np.log(h / np.maximum(o, c))
    lower = np.log(np.minimum(o, c) / l)
    return upper, lower


def _tail_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    ordered = np.sort(values)
    total = float(ordered.sum())
    return {
        "mean": float(ordered.mean()), "median": float(np.median(ordered)),
        "p90": float(np.quantile(ordered, 0.9)), "p95": float(np.quantile(ordered, 0.95)),
        "p99": float(np.quantile(ordered, 0.99)), "worst": float(ordered[-1]),
        "worst_1pct_contribution": float(ordered[-max(1, len(ordered) // 100):].sum() / max(total, 1e-12)),
        "worst_5pct_contribution": float(ordered[-max(1, len(ordered) // 20):].sum() / max(total, 1e-12)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--partition", default="calibration_assess")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--calibration")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = config_from_checkpoint(payload)
    data = load_multitask_data(config)
    model = build_multitask_model(config, data.meta["temporal_dim"]).to(args.device)
    model.load_state_dict(payload["model_state"]); model.eval()
    scales = {}
    if args.calibration:
        scales = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    report = {"checkpoint": str(Path(args.checkpoint).resolve()), "samples": args.samples, "tasks": {}}
    for task in ("m5", "m15"):
        loader = DataLoader(data.validation_partitions(task)[args.partition],
                            batch_size=config.eval_batch_size, shuffle=False)
        generator = torch.Generator().manual_seed(args.seed + (0 if task == "m5" else 1))
        actual_u, actual_d, sample_u, sample_d = [], [], [], []
        crps_rows, range_rows, actual_range_rows = [], [], []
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
                sam = out.sample_many(args.samples, generator=generator).reshape(-1, args.samples, 4)
                prev = batch["target_prev_close"].reshape(-1).numpy()
                structured = hasattr(out, "signed_tril")
                sample_prices = decode_coords(data.normalizer_for(task), sam.numpy(), prev[:, None],
                                               normalized=not structured)
                actual_prices = batch["target_prices"].reshape(-1, 4).numpy()
                valid = mask.reshape(-1).numpy().astype(bool)
                sample_prices = sample_prices[valid]
                actual_prices = actual_prices[valid]
                au, ad = _wicks(actual_prices)
                su, sd = _wicks(sample_prices)
                actual_u.append(au); actual_d.append(ad)
                sample_u.append(su.reshape(-1)); sample_d.append(sd.reshape(-1))
                n = sample_prices.shape[1]
                sorted_prices = np.sort(sample_prices, axis=1)
                coeff = (2.0 * np.arange(n) - n + 1.0)
                pair = (sorted_prices * coeff[None, :, None]).sum(axis=1)
                crps = (np.abs(sample_prices - actual_prices[:, None, :]).mean(axis=1)
                        - pair / (n * n)).mean(axis=1)
                crps_rows.append(crps)
                sample_range = (sample_prices[..., 1] - sample_prices[..., 2]).max(axis=1)
                actual_range = actual_prices[:, 1] - actual_prices[:, 2]
                range_rows.append(sample_range); actual_range_rows.append(actual_range)
        au = np.concatenate(actual_u); ad = np.concatenate(actual_d)
        su = np.concatenate(sample_u); sd = np.concatenate(sample_d)
        crps = np.concatenate(crps_rows)
        sample_range = np.concatenate(range_rows)
        actual_range = np.concatenate(actual_range_rows)
        report["tasks"][task] = {
            "count": int(len(crps)),
            "actual_upper": _quantiles(au), "actual_lower": _quantiles(ad),
            "sampled_upper": _quantiles(su), "sampled_lower": _quantiles(sd),
            "actual_upper_zero_fraction": float((au <= 1e-9).mean()),
            "actual_lower_zero_fraction": float((ad <= 1e-9).mean()),
            "sampled_upper_zero_fraction": float((su <= 1e-9).mean()),
            "sampled_lower_zero_fraction": float((sd <= 1e-9).mean()),
            "crps_per_example": _tail_summary(crps),
            "sample_range": _quantiles(sample_range),
            "actual_range": _quantiles(actual_range),
            "sample_range_over_actual_p999_fraction": float(
                (sample_range > np.quantile(actual_range, 0.999)).mean()
            ),
        }
        print(json.dumps({task: report["tasks"][task]}, indent=2)[:4000], flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()