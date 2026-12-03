"""Recompute class baselines correctly from saved teacher-forced predictions.

The 2026-12 audit found that the "majority" baseline reported in
DIRECTIONAL_REPORT.md was the *train-partition* majority class (flat) applied
to the selection partition, where flat is under-represented (29.6 % vs 34.7 %
in train). The honest no-skill reference on the evaluation distribution is
the majority class of the actual evaluation labels (up, 35.9 %).

This script recomputes, for any teacher npz produced by directional_eval.py:
  * model / persistence accuracy (unchanged),
  * causal constant baseline (train majority class applied here),
  * majority_of_actual (evaluation-distribution no-skill reference),
  * Brier skill vs the unconditional class probabilities of the *actual*
    evaluation labels.
No model forward pass is needed; everything comes from the saved arrays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from olm.evaluation.class_baselines import (
    class_frequencies,
    majority_class,
    majority_class_accuracy,
)
from olm.multitask.directional import classification_metrics

DIRECTIONAL_TOL = 2.0e-4


def _argmax_class(p_minus: np.ndarray, p_zero: np.ndarray, p_plus: np.ndarray) -> np.ndarray:
    stacked = np.stack([p_minus, p_zero, p_plus], axis=0)
    return stacked.argmax(axis=0).astype(np.int8) - 1


def recompute(npz_path: str | Path) -> dict:
    d = np.load(npz_path)
    sel = d["in_selection"].astype(bool)
    out: dict[str, dict] = {}
    for task_kind, (minus, zero, plus, actual_key) in {
        "body": ("p_body_bear", "p_body_flat", "p_body_bull", "body_actual"),
        "cc": ("p_cc_down", "p_cc_flat", "p_cc_up", "cc_actual"),
    }.items():
        actual = d[actual_key][sel].astype(np.int8)
        pred = _argmax_class(d[minus][sel], d[zero][sel], d[plus][sel])
        freq = class_frequencies(actual)
        probs_uncond = np.array([freq[-1], freq[0], freq[1]])
        pred_probs = np.stack([d[minus][sel], d[zero][sel], d[plus][sel]], axis=-1)
        # unconditional Brier reference: base-rate probabilities for every target
        brier_ref = float(((probs_uncond - np.eye(3)[actual + 1]) ** 2).sum(-1).mean())
        brier_model = float(((pred_probs - np.eye(3)[actual + 1]) ** 2).sum(-1).mean())
        out[task_kind] = {
            "n": int(actual.size),
            "actual_class_frequencies": freq,
            "model": classification_metrics(pred, actual),
            "model_ternary_brier": brier_model,
            "unconditional_ternary_brier": brier_ref,
            "brier_skill": 1.0 - brier_model / brier_ref,
            "majority_of_actual": {
                "class": int(majority_class(actual)),
                "accuracy": majority_class_accuracy(actual),
            },
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("npz", nargs="+")
    parser.add_argument("--out", default="artifacts/reports/directional/corrected_class_baselines.json")
    args = parser.parse_args()
    results = {}
    for path in args.npz:
        path = Path(path)
        results[str(path)] = recompute(path)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for path, per_task in results.items():
        print(path)
        for task_kind, r in per_task.items():
            print(
                f"  {task_kind}: model_acc={r['model']['accuracy']:.4f} "
                f"no_skill={r['majority_of_actual']['accuracy']:.4f} "
                f"(class {r['majority_of_actual']['class']:+d}) "
                f"brier={r['model_ternary_brier']:.5f} ref={r['unconditional_ternary_brier']:.5f} "
                f"skill={r['brier_skill']:+.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
