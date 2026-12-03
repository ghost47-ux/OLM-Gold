"""Evaluate the statistical probe on chronological folds.

For each fold, the logistic/ridge probe is refit on the fold's training
region (the full original training partition) and evaluated on the fold's
consecutive selection-region slice. Normalizers and feature standardization
come from the training region only. The sealed test partition is never read.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from scripts.folds import dev_folds, fold_masks
from scripts.information_probe import (
    CHECKPOINT_DEFAULT,
    build_features,
    eligible_rows,
    fit_logistic,
    labels_from,
    predict_logistic,
)


def probe_metrics(probs: np.ndarray, actual_idx: np.ndarray) -> dict:
    pred = probs.argmax(axis=1)
    acc = float((pred == actual_idx).mean())
    counts = np.bincount(actual_idx, minlength=3)
    freq = counts / actual_idx.size
    ref = float(freq.max())
    conf = np.eye(3)[actual_idx]
    brier = float(((probs - conf) ** 2).sum(-1).mean())
    brier_ref = float(((freq - conf) ** 2).sum(-1).mean())
    return {"accuracy": acc, "no_skill_majority": ref, "lift": acc - ref,
            "ternary_brier": brier, "unconditional_brier": brier_ref,
            "brier_skill": 1 - brier / brier_ref}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    parser.add_argument("--teacher-dir", default="artifacts/reports/directional")
    parser.add_argument("--out", default="artifacts/reports/folds/probe_folds.json")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(payload, base=MultiTaskConfig(data_root="data"), data_root="data",
                                    out_root="tmp", run_name="folds", threads=8, eval_samples=8,
                                    epochs=1, max_steps=0, log_every=1, checkpoint_every_steps=1,
                                    patience=1)
    data = load_multitask_data(config)
    boundaries = data.meta["boundaries"]
    results = {}
    for task, tf, npz_name in (("m5", "5min", "teacher_m5.npz"), ("m15", "15min", "teacher_m15.npz")):
        own = data.arrays[tf]
        x_all, meta = build_features(own.prices, own.prev_close)
        cc, b = meta["cc"], meta["b"]
        # OLM-eligible target universe: the saved teacher npz rows (all
        # validation targets). Fold slices are intersected with these rows so
        # the probe is evaluated on exactly OLM's evaluation population.
        npz = np.load(Path(args.teacher_dir) / npz_name)
        target_idx = npz["candle_index"]
        folds = dev_folds(boundaries, train_start=str(own.ts[0]))
        results[task] = []
        elig = eligible_rows(own.ts, own.prices)
        train_end = np.datetime64(str(boundaries["train_end"]).replace("+00:00", ""))
        train_mask = own.ts < train_end
        valid_rows = elig[(train_mask[elig]) & ~np.isnan(x_all[elig]).any(axis=1)]
        for fold in folds:
            started = time.perf_counter()
            slice_mask = (own.ts[target_idx] >= fold["val_start"]) & (own.ts[target_idx] < fold["val_end"])
            val_rows = target_idx[slice_mask]
            val_rows = val_rows[~np.isnan(x_all[val_rows]).any(axis=1)]
            model, mean, std = fit_logistic(x_all[valid_rows], (labels_from(b[valid_rows]) + 1),
                                            seed=args.seed)
            probs_body = predict_logistic(model, mean, std, x_all[val_rows])
            body = probe_metrics(probs_body, labels_from(b[val_rows]) + 1)
            model, mean, std = fit_logistic(x_all[valid_rows], (labels_from(cc[valid_rows]) + 1),
                                            seed=args.seed)
            probs_cc = predict_logistic(model, mean, std, x_all[val_rows])
            cc_metrics = probe_metrics(probs_cc, labels_from(cc[val_rows]) + 1)
            record = {
                "fold": fold["fold"],
                "val_start": str(fold["val_start"]), "val_end": str(fold["val_end"]),
                "n_val": int(len(val_rows)),
                "body": body, "cc": cc_metrics,
                "seconds": time.perf_counter() - started,
            }
            results[task].append(record)
            print(f"[{task} fold {fold['fold']}] n={record['n_val']} "
                  f"body_lift={body['lift']:+.4f} cc_lift={cc_metrics['lift']:+.4f} "
                  f"body_skill={body['brier_skill']:+.4f} cc_skill={cc_metrics['brier_skill']:+.4f}",
                  flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
