"""Deterministic real-data overfit test for the corrected objective."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from olm.multitask.config import MultiTaskConfig
from olm.multitask.data import load_multitask_data
from olm.multitask.model import build_multitask_model
from olm.multitask.scoring import encoded_candle_nll_values, masked_mean


def batch_nll(model, batch, task, normalizer):
    target = batch["target"]
    mask = batch.get("target_mask")
    if mask is None:
        mask = torch.ones(target.shape[:2], dtype=torch.bool)
    out = model.forward_task(batch, task)
    values = encoded_candle_nll_values(out, target, normalizer)
    return masked_mean(values, mask)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--head-type", default="structured", choices=["gaussian", "structured"])
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--out", default="artifacts/overfit/overfit.json")
    args = parser.parse_args()
    torch.manual_seed(7)
    config = MultiTaskConfig(
        head_type=args.head_type, signed_components=4, wick_components=2,
        batch_size=4, m15_batch_size=3, eval_batch_size=8,
        epochs=1, max_steps=0, threads=2, crps_weight=0.0, grad_clip=5.0,
        train_stride=8, val_stride=0,
    )
    data = load_multitask_data(config)
    model = build_multitask_model(config, data.meta["temporal_dim"])
    loader = {}
    normalizer = {}
    for task, n in (("m5", 8), ("m15", 6)):
        dataset = Subset(data.datasets["train"][task], range(n))
        loader[task] = DataLoader(dataset, batch_size=4 if task == "m5" else 3, shuffle=False)
        normalizer[task] = data.normalizer_for(task)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    history = []
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for task in ("m5", "m15"):
            batch = next(iter(loader[task]))
            losses.append(batch_nll(model, batch, task, normalizer[task]))
        loss = 0.5 * losses[0] + 0.5 * losses[1]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == args.steps:
            history.append({"step": step, "loss": float(loss.detach()),
                            "loss_m5": float(losses[0].detach()),
                            "loss_m15": float(losses[1].detach())})
            print(json.dumps(history[-1]), flush=True)
    first = history[0]["loss"]
    last = history[-1]["loss"]
    output = {
        "head_type": args.head_type, "steps": args.steps,
        "initial_loss": first, "final_loss": last,
        "relative_decrease": (first - last) / abs(first),
        "history": history,
        "finite": bool(torch.isfinite(torch.tensor(last))),
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("initial_loss", "final_loss", "relative_decrease", "finite")}, indent=2))


if __name__ == "__main__":
    main()
