"""Compact deep-learning challengers on exactly the OLM evaluation targets.

Two CPU-practical causal sequence models (spec §8):

  * GRU  — 1-layer GRU, hidden 64, on windows of the same 38 causal features
           used by the information probe (input standardization fit on train).
  * TCN  — causal dilated Conv1d (kernel 3, dilations 1..16, hidden 64, GELU,
           weight-norm-free for determinism) on the same windows.

Each model is trained multi-task: 3-class candle polarity, 3-class
close-to-close direction, and the standardized signed cc return. Training
rows come from the authorized train partition only; evaluation runs on the
exact selection targets inherited from directional_eval.py's saved
``candle_index``/``in_selection`` arrays — identical timestamps, masking and
target definitions as the OLM directional evaluation.

Budget: ``--steps`` optimizer steps (default 3000) with batch 512, Adam 1e-3,
cosine decay to 1e-4. Every run writes a JSON manifest with seed, feature
list, step counts and wall-clock time.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from olm.evaluation.class_baselines import class_frequencies
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from scripts.information_probe import CHECKPOINT_DEFAULT, build_features, labels_from

WINDOW = 32


class GRUChallenger(torch.nn.Module):
    def __init__(self, d_in: int, hidden: int = 64) -> None:
        super().__init__()
        self.gru = torch.nn.GRU(d_in, hidden, batch_first=True)
        self.head = torch.nn.Linear(hidden, 7)  # 3 body + 3 cc + 1 signed

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1])


class TCNChallenger(torch.nn.Module):
    def __init__(self, d_in: int, hidden: int = 64) -> None:
        super().__init__()
        self.in_proj = torch.nn.Linear(d_in, hidden)
        dilations = [1, 2, 4, 8, 16]
        self.convs = torch.nn.ModuleList(
            [torch.nn.Conv1d(hidden, hidden, kernel_size=3, dilation=d) for d in dilations]
        )
        self.head = torch.nn.Linear(hidden, 7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x).transpose(1, 2)  # (B, H, W)
        for conv in self.convs:
            pad = conv.dilation[0] * (conv.kernel_size[0] - 1)
            h = torch.nn.functional.pad(h, (pad, 0))  # causal: only left pad
            h = torch.nn.functional.gelu(conv(h))
        return self.head(h[:, :, -1])


def evaluate_model(model, x_eval_win: torch.Tensor, y_body: np.ndarray, y_cc: np.ndarray,
                   signed_actual: np.ndarray) -> dict:
    model.eval()
    with torch.no_grad():
        out = model(x_eval_win)
        probs_body = torch.softmax(out[:, :3], dim=-1).numpy()
        probs_cc = torch.softmax(out[:, 3:6], dim=-1).numpy()
        signed = out[:, 6].numpy()
    def block(probs, actual):
        pred = probs.argmax(axis=1)
        acc = float((pred == actual).mean())
        freq = class_frequencies(actual - 1)
        ref = max(freq.values())
        conf = np.eye(3)[actual]
        brier = float(((probs - conf) ** 2).sum(-1).mean())
        brier_ref = float(((np.array([freq[-1], freq[0], freq[1]]) - conf) ** 2).sum(-1).mean())
        return {"accuracy": acc, "no_skill_majority": ref, "lift": acc - ref,
                "ternary_brier": brier, "unconditional_brier": brier_ref,
                "brier_skill": 1 - brier / brier_ref}
    result = {"body": block(probs_body, y_body), "cc": block(probs_cc, y_cc)}
    mae = float(np.abs(signed - signed_actual).mean())
    corr = float(np.corrcoef(signed, signed_actual)[0, 1])
    rank_p = np.argsort(np.argsort(signed))
    rank_a = np.argsort(np.argsort(signed_actual))
    result["signed"] = {"mae": mae, "pearson": corr,
                        "spearman": float(np.corrcoef(rank_p, rank_a)[0, 1]),
                        "pred_std": float(signed.std()), "actual_std": float(signed_actual.std())}
    return result


def run_challenger(kind: str, task: str, tf: str, npz_path: Path, data, seed: int,
                   steps: int, batch_size: int) -> tuple[dict, dict]:
    torch.manual_seed(seed)
    own = data.arrays[tf]
    npz = np.load(npz_path)
    target_idx = npz["candle_index"][npz["in_selection"].astype(bool)]

    x_all, meta = build_features(own.prices, own.prev_close)
    cc, b = meta["cc"], meta["b"]
    train_end = np.datetime64(str(data.meta["boundaries"]["train_end"]).replace("+00:00", ""))
    first_valid = 48 + WINDOW  # features need 48 lags; window needs 32 more
    train_rows = np.where((own.ts < train_end))[0]
    train_rows = train_rows[train_rows >= first_valid]
    rng = np.random.default_rng(seed)
    train_rows = rng.choice(train_rows, size=min(300_000, len(train_rows)), replace=False)

    mean = np.nanmean(x_all[train_rows], axis=0)
    std = np.nanstd(x_all[train_rows], axis=0) + 1e-12
    xs_all = (np.nan_to_num(x_all, nan=0.0) - mean) / std
    signed_scale = float(np.nanstd(cc[train_rows])) + 1e-12

    d_in = xs_all.shape[1]
    model = GRUChallenger(d_in) if kind == "gru" else TCNChallenger(d_in)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    def windows(rows: np.ndarray) -> torch.Tensor:
        idx = rows[:, None] - WINDOW + 1 + np.arange(WINDOW)[None, :]
        return torch.tensor(xs_all[idx], dtype=torch.float32)

    model.train()
    wall_start = time.perf_counter()
    for step in range(steps):
        rows = rng.choice(train_rows, size=batch_size, replace=False)
        x = windows(rows)
        out = model(x)
        y_body = torch.tensor(labels_from(b[rows]) + 1, dtype=torch.long)
        y_cc = torch.tensor(labels_from(cc[rows]) + 1, dtype=torch.long)
        y_signed = torch.tensor(cc[rows] / signed_scale, dtype=torch.float32)
        loss = (torch.nn.functional.cross_entropy(out[:, :3], y_body)
                + torch.nn.functional.cross_entropy(out[:, 3:6], y_cc)
                + torch.nn.functional.mse_loss(out[:, 6], y_signed))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if (step + 1) % 500 == 0:
            print(f"  [{kind}/{task}] step {step+1}/{steps} loss {float(loss):.4f} "
                  f"({time.perf_counter()-wall_start:.0f}s)", flush=True)
    train_seconds = time.perf_counter() - wall_start

    x_eval = windows(target_idx)
    y_body_eval = labels_from(b[target_idx]) + 1
    y_cc_eval = labels_from(cc[target_idx]) + 1
    result = evaluate_model(model, x_eval, y_body_eval, y_cc_eval, cc[target_idx])
    manifest = {"kind": kind, "task": task, "seed": seed, "steps": steps,
                "batch_size": batch_size, "params": int(sum(p.numel() for p in model.parameters())),
                "train_rows_used": int(len(train_rows)), "train_seconds": train_seconds,
                "signed_scale": signed_scale}
    return result, manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    parser.add_argument("--teacher-dir", default="artifacts/reports/directional")
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="artifacts/reports/information_probe/dl_challengers.json")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(payload, base=MultiTaskConfig(data_root="data"), data_root="data",
                                    out_root="tmp", run_name="dl", threads=8, eval_samples=8,
                                    epochs=1, max_steps=0, log_every=1, checkpoint_every_steps=1,
                                    patience=1)
    data = load_multitask_data(config)
    results, manifests = {}, {}
    for kind in ("gru", "tcn"):
        for task, tf, npz_name in (("m5", "5min", "teacher_m5.npz"), ("m15", "15min", "teacher_m15.npz")):
            print(f"=== {kind} / {task}", flush=True)
            result, manifest = run_challenger(
                kind, task, tf, Path(args.teacher_dir) / npz_name, data, args.seed,
                args.steps, args.batch_size)
            results[f"{kind}/{task}"] = result
            manifests[f"{kind}/{task}"] = manifest
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": results, "manifests": manifests}, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
