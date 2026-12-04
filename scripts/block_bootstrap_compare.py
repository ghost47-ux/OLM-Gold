"""Paired day-block bootstrap comparison of directional skill (§16).

Compares two models' ternary class probabilities on the SAME evaluation
targets (alignment via the saved target row indices), resampling calendar
DAY blocks with replacement so serial dependence within a day is preserved.
Reports the difference in ternary Brier (model A − model B), a 95 % CI, and
a two-sided bootstrap p-value. Negative difference favours A (lower Brier).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _day_blocks(ts: np.ndarray) -> np.ndarray:
    days = ts.astype("datetime64[D]")
    uniq = np.unique(days)
    block_id = np.searchsorted(uniq, days)
    return block_id


def bootstrap_brier_diff(probs_a: np.ndarray, probs_b: np.ndarray, actual_idx: np.ndarray,
                         block_id: np.ndarray, n_boot: int = 2000, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    def brier(probs: np.ndarray, rows: np.ndarray) -> float:
        conf = np.eye(3)[actual_idx[rows]]
        return float(((probs[rows] - conf) ** 2).sum(-1).mean())
    full_blocks = np.unique(block_id)
    obs = brier(probs_a, np.arange(len(actual_idx))) - brier(probs_b, np.arange(len(actual_idx)))
    diffs = np.empty(n_boot)
    n_blocks = len(full_blocks)
    rows_by_block = [np.where(block_id == b)[0] for b in full_blocks]
    for i in range(n_boot):
        sampled = rng.choice(n_blocks, size=n_blocks, replace=True)
        rows = np.concatenate([rows_by_block[b] for b in sampled])
        diffs[i] = brier(probs_a, rows) - brier(probs_b, rows)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_two = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"brier_a_minus_b": float(obs), "ci95": [float(lo), float(hi)],
            "p_two_sided_bootstrap": float(p_two), "n_blocks": int(n_blocks),
            "n_boot": n_boot, "favours": "A" if obs < 0 else "B"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-npz", required=True, help="directional_eval teacher npz (model A)")
    parser.add_argument("--probe-npz", required=True, help="information_probe saved predictions (model B)")
    parser.add_argument("--kind", choices=("body", "cc"), default="cc")
    parser.add_argument("--target-ts-source", default=None, help="optional second npz whose candle_index maps rows")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    teacher = np.load(args.teacher_npz)
    probe = np.load(args.probe_npz)
    task = "m5" if "teacher_m5" in Path(args.teacher_npz).name else "m15"
    # probe rows are indexed by candle position; teacher rows by validation
    # target — match them through the teacher's own candle_index
    t_candle = teacher["candle_index"]
    idx_raw = probe[f"{task}/target_idx"]
    pos = np.searchsorted(t_candle, idx_raw)
    if not np.array_equal(t_candle[np.clip(pos, 0, len(t_candle) - 1)], idx_raw):
        raise RuntimeError("probe/teacher target rows did not align")
    idx = pos
    prefix = "body" if args.kind == "body" else "cc"
    probs_a = np.stack([teacher[f"p_{prefix}_{'bear' if prefix=='body' else 'down'}"][idx],
                        teacher[f"p_{prefix}_flat"][idx],
                        teacher[f"p_{prefix}_{'bull' if prefix=='body' else 'up'}"][idx]], axis=-1)
    actual = probe[f"{task}/actual_{prefix}"]  # labels in {-1,0,1}
    actual_idx = actual + 1
    block_id = _day_blocks(probe[f"{task}/target_ts"])
    result = bootstrap_brier_diff(probs_a, probe[f"{task}/probs_{prefix}"], actual_idx, block_id)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
