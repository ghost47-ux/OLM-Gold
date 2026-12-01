"""Fit frozen coordinate-scale calibration on the calibration_fit partition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from olm.multitask.config import config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.evaluation import _apply_coordinate_scales
from olm.multitask.model import build_multitask_model
from olm.multitask.scoring import encoded_candle_nll_values, masked_mean

GRID = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)
ROUNDS = 3


def task_nll(model, loader, normalizer, task, factors, device):
    total = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            target = batch["target"].to(device)
            mask = batch.get("target_mask")
            if mask is None:
                mask = torch.ones(target.shape[:2], dtype=torch.bool)
            mask = mask.to(device=device, dtype=torch.bool)
            out = model.forward_task(batch, task)
            _apply_coordinate_scales(out, factors)
            values = encoded_candle_nll_values(out, target, normalizer)
            total += float(masked_mean(values, mask).item()) * int(mask.sum())
            count += int(mask.sum())
    return total / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = config_from_checkpoint(payload)
    data = load_multitask_data(config)
    model = build_multitask_model(config, data.meta["temporal_dim"]).to(args.device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    report = {"checkpoint": str(Path(args.checkpoint).resolve()), "tasks": {}}
    for task in ("m5", "m15"):
        partitions = data.validation_partitions(task)
        loader = DataLoader(partitions["calibration_fit"],
                            batch_size=config.eval_batch_size, shuffle=False)
        normalizer = data.normalizer_for(task)
        factors = [1.0, 1.0, 1.0, 1.0]
        fit_trace = []
        for _ in range(ROUNDS):
            for coordinate in range(4):
                best = None
                for value in GRID:
                    trial = list(factors)
                    trial[coordinate] = value
                    score = task_nll(model, loader, normalizer, task, trial, args.device)
                    if best is None or score < best[0]:
                        best = (score, value, trial)
                factors = best[2]
                fit_trace.append({"coordinate": coordinate, "value": best[1], "nll": best[0]})
        assess_loader = DataLoader(partitions["calibration_assess"],
                                   batch_size=config.eval_batch_size, shuffle=False)
        report["tasks"][task] = {
            "coordinate_scales": factors,
            "fit_nll_uncalibrated": task_nll(model, loader, normalizer, task, [1.0] * 4, args.device),
            "fit_nll": task_nll(model, loader, normalizer, task, factors, args.device),
            "assess_nll_uncalibrated": task_nll(model, assess_loader, normalizer, task, [1.0] * 4, args.device),
            "assess_nll": task_nll(model, assess_loader, normalizer, task, factors, args.device),
            "fit_trace": fit_trace,
        }
        print(json.dumps({task: report["tasks"][task]}, indent=2)[:4000], flush=True)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    calibration = {task: {"coordinate_scales": entry["coordinate_scales"]}
                   for task, entry in report["tasks"].items()}
    output.with_name("calibration_only.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    print(json.dumps(calibration, indent=2), flush=True)


if __name__ == "__main__":
    main()
