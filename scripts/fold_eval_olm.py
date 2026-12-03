"""Fold-resolved evaluation of a frozen OLM checkpoint from saved predictions.

The champion's directional evaluation already saved per-target predictions
(``teacher_{task}.npz``: probabilities, actual labels, timestamps, selection
mask). This script re-slices exactly those saved arrays into the same
chronological fold slices used by ``fold_eval_probe.py`` and computes the
same metrics — so OLM and the statistical probes are compared on identical
timestamps, targets and fold definitions, with zero model re-runs.

Note on fairness (labelled): the champion was trained on the full original
training partition — the same training region every fold's probe uses — so
the fold comparison is matched on training data. What the folds change is
the *validation slice*, exposing period robustness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.evaluation.class_baselines import majority_class_accuracy
from scripts.folds import dev_folds
from scripts.information_probe import CHECKPOINT_DEFAULT

TOL = 2.0e-4


def block_metrics(probs: np.ndarray, actual_idx: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    acc = float((pred == actual_idx).mean())
    counts = np.bincount(actual_idx, minlength=3)
    freq = counts / actual_idx.size
    conf = np.eye(3)[actual_idx]
    brier = float(((probs - conf) ** 2).sum(-1).mean())
    brier_ref = float(((freq - conf) ** 2).sum(-1).mean())
    return {"n": int(actual_idx.size),
            "accuracy": acc,
            "no_skill_majority": float(freq.max()),
            "lift": acc - float(freq.max()),
            "class_frequencies": {"-1": float(freq[0]), "0": float(freq[1]), "1": float(freq[2])},
            "ternary_brier": brier,
            "unconditional_brier": brier_ref,
            "brier_skill": 1 - brier / brier_ref}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    parser.add_argument("--teacher-dir", default="artifacts/reports/directional")
    parser.add_argument("--out", default="artifacts/reports/folds/olm_folds.json")
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(payload, base=MultiTaskConfig(data_root="data"), data_root="data",
                                    out_root="tmp", run_name="foldolm", threads=8, eval_samples=8,
                                    epochs=1, max_steps=0, log_every=1, checkpoint_every_steps=1,
                                    patience=1)
    data = load_multitask_data(config)
    results = {}
    for task, tf, npz_name in (("m5", "5min", "teacher_m5.npz"), ("m15", "15min", "teacher_m15.npz")):
        own = data.arrays[tf]
        npz = np.load(Path(args.teacher_dir) / npz_name)
        # ALL validation rows (selection + calibration blocks). Labelled: the
        # calibration rows were never used for gradient training, and the
        # directional metrics below are unaffected by calibration factors.
        target_ts = own.ts[npz["candle_index"]]
        folds = dev_folds(data.meta["boundaries"], train_start=str(own.ts[0]))
        p_body = np.stack([npz["p_body_bear"], npz["p_body_flat"], npz["p_body_bull"]], axis=-1)
        p_cc = np.stack([npz["p_cc_down"], npz["p_cc_flat"], npz["p_cc_up"]], axis=-1)
        body_idx = npz["body_actual"].astype(np.int8) + 1
        cc_idx = npz["cc_actual"].astype(np.int8) + 1
        rows = []
        for fold in folds:
            mask = (target_ts >= fold["val_start"]) & (target_ts < fold["val_end"])
            if mask.sum() < 100:
                continue
            record = {"fold": fold["fold"],
                      "val_start": str(fold["val_start"]), "val_end": str(fold["val_end"]),
                      "body": block_metrics(p_body[mask], body_idx[mask]),
                      "cc": block_metrics(p_cc[mask], cc_idx[mask])}
            rows.append(record)
            print(f"[{task} fold {fold['fold']}] n={record['body']['n']} "
                  f"body: acc={record['body']['accuracy']:.4f} skill={record['body']['brier_skill']:+.4f} | "
                  f"cc: acc={record['cc']['accuracy']:.4f} skill={record['cc']['brier_skill']:+.4f}", flush=True)
        results[task] = rows
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
