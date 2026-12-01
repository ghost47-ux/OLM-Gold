"""CPU batch-size benchmark for the independent M5/M15 model."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from olm.multitask.config import MultiTaskConfig
from olm.multitask.data import load_multitask_data
from olm.multitask.model import build_multitask_model
from olm.multitask.scoring import encoded_candle_nll


def run_one(data, base: MultiTaskConfig, batch_size: int, repeats: int = 3) -> dict:
    model = build_multitask_model(base, data.meta["temporal_dim"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.lr)
    loaders = {
        task: DataLoader(data.datasets["train"][task], batch_size=batch_size, shuffle=True, drop_last=True)
        for task in ("m5", "m15")
    }
    iters = {task: iter(loader) for task, loader in loaders.items()}
    times = []
    for step in range(repeats + 1):
        batches = {}
        for task in ("m5", "m15"):
            try:
                batches[task] = next(iters[task])
            except StopIteration:
                iters[task] = iter(loaders[task])
                batches[task] = next(iters[task])
        start = time.perf_counter()
        loss5 = encoded_candle_nll(
            model.forward_task(batches["m5"], "m5"), batches["m5"]["target"],
            batches["m5"]["target_mask"], data.normalizer_for("m5"),
        )
        loss15 = encoded_candle_nll(
            model.forward_task(batches["m15"], "m15"), batches["m15"]["target"],
            batches["m15"]["target_mask"], data.normalizer_for("m15"),
        )
        optimizer.zero_grad(set_to_none=True)
        (loss5 + loss15).backward()
        raw_grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1e12).item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), base.grad_clip)
        optimizer.step()
        if step:
            times.append(time.perf_counter() - start)
    elapsed = sum(times) / len(times)
    candles = batch_size * (base.m5_window + base.m15_window)
    return {
        "batch_size": batch_size,
        "seconds_per_step": elapsed,
        "m5_m15_candles_per_second": candles / elapsed,
        "parameters": model.parameter_count(),
        "raw_grad_norm_last": raw_grad_norm,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/multitask/benchmark_batch_sizes.json")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--head-type", default="gaussian", choices=("gaussian", "structured"))
    parser.add_argument("--components", type=int, default=4)
    parser.add_argument("--wick-components", type=int, default=2)
    parser.add_argument("--signed-min-scale", type=float, default=1e-4)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    base = MultiTaskConfig(
        train_stride=64, val_stride=64, threads=args.threads,
        head_type=args.head_type, n_components=args.components,
        signed_components=args.components, wick_components=args.wick_components,
        signed_min_scale=args.signed_min_scale,
    )
    data = load_multitask_data(base)
    results = [run_one(data, base, b, args.repeats) for b in (16, 32, 64)]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"threads": args.threads, "results": results}, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()