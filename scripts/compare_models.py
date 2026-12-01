"""Paired comparison of two OLM checkpoints on identical validation targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from olm.multitask.config import config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.evaluation import _moving_block_bootstrap_delta, evaluate_task, fit_task_ar1
from olm.multitask.model import build_multitask_model


def _load(path: str, device: str):
    payload = torch.load(path, map_location=device, weights_only=False)
    config = config_from_checkpoint(payload)
    return payload, config


def _calibration(path: str | None) -> dict:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {task: entry.get("coordinate_scales") for task, entry in payload.items()}


def _summary(metrics: dict, skip: tuple[str, ...]) -> dict:
    return {key: value for key, value in metrics.items() if key not in skip}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--left-calibration")
    parser.add_argument("--right-calibration")
    parser.add_argument("--partition", default="calibration_assess",
                        choices=("selection", "calibration_fit", "calibration_assess"))
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    payload_left, config = _load(args.left, args.device)
    payload_right, config_right = _load(args.right, args.device)
    if (config.m5_window, config.m15_window) != (config_right.m5_window, config_right.m15_window):
        raise ValueError("checkpoints use different context windows")
    data = load_multitask_data(config)
    left = build_multitask_model(config, data.meta["temporal_dim"]).to(args.device)
    right = build_multitask_model(config_right, data.meta["temporal_dim"]).to(args.device)
    left.load_state_dict(payload_left["model_state"])
    right.load_state_dict(payload_right["model_state"])
    left.eval(); right.eval()
    scales_left = _calibration(args.left_calibration)
    scales_right = _calibration(args.right_calibration)
    result = {"left": str(Path(args.left).resolve()), "right": str(Path(args.right).resolve()),
              "partition": args.partition, "samples": args.samples, "tasks": {}}
    for task in ("m5", "m15"):
        partitions = data.validation_partitions(task)
        loader = DataLoader(partitions[args.partition], batch_size=config.eval_batch_size,
                            shuffle=False)
        normalizer = data.normalizer_for(task)
        ar1 = fit_task_ar1(data, task)
        common = dict(samples=args.samples, device=args.device, seed=args.seed + (0 if task == "m5" else 1),
                      coordinate_scales=scales_left.get(task), return_per_observation=True)
        left_metrics = evaluate_task(left, loader, normalizer, task, ar1, **common)
        common["coordinate_scales"] = scales_right.get(task)
        right_metrics = evaluate_task(right, loader, normalizer, task, ar1, **common)
        lp = left_metrics.pop("per_observation")
        rp = right_metrics.pop("per_observation")
        block = 32 if task == "m5" else 16
        deltas = {}
        for name in ("nll", "crps", "crps_encoded", "mae", "energy", "variogram",
                     "coverage_50", "coverage_90"):
            deltas[name] = _moving_block_bootstrap_delta(
                lp[name], rp[name], block, seed=args.seed + 300, resamples=args.bootstrap)
        result["tasks"][task] = {
            "left": _summary(left_metrics, ("bootstrap_95", "bootstrap_mae_delta_95")),
            "right": _summary(right_metrics, ("bootstrap_95", "bootstrap_mae_delta_95")),
            "paired_delta_left_minus_right": deltas,
            "bootstrap_95": left_metrics["bootstrap_95"],
        }
        print(json.dumps({task: {"paired_delta": deltas,
                                  "left_nll": left_metrics["nll"], "right_nll": right_metrics["nll"],
                                  "left_crps": left_metrics["crps"], "right_crps": right_metrics["crps"]}},
                         indent=2)[:4000], flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(path)}, indent=2), flush=True)


if __name__ == "__main__":
    main()