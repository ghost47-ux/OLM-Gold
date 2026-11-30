"""Validation-only probability calibration for the independent M5/M15 model.

The default path fits one interval multiplier per OHLC coordinate. The older
scalar covariance grid remains available for comparison, but a scalar could not
repair M5 open without over-covering high/low.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.evaluation import decode_coords, evaluate_task, fit_task_ar1
from olm.multitask.model import build_multitask_model


DEFAULT_FACTORS = (1.0, 1.1, 1.2, 1.35, 1.5, 1.7, 2.0, 2.4, 2.8)


def _chronological_split(dataset, fraction: float = 0.60) -> tuple[Subset, Subset, dict]:
    """Split dense blocks by time; fitted and assessed targets never overlap."""
    n = len(dataset)
    if n < 4:
        raise ValueError("calibration needs at least four dense validation blocks")
    cut = min(n - 1, max(1, int(round(fraction * n))))
    fit = Subset(dataset, range(0, cut))
    assess = Subset(dataset, range(cut, n))
    lengths = np.asarray(dataset.target_lengths, dtype=np.int64)
    fit_targets = int(lengths[:cut].sum())
    assess_targets = int(lengths[cut:].sum())
    meta = {
        "fit_blocks": int(cut),
        "assessment_blocks": int(n - cut),
        "fit_targets": fit_targets,
        "assessment_targets": assess_targets,
        "target_overlap": 0,
        "fit_fraction": fraction,
    }
    return fit, assess, meta


def _pick(results: list[dict]) -> dict:
    ok = [r for r in results if 0.87 <= r["coverage_90"] <= 0.93 and 0.45 <= r["coverage_50"] <= 0.55]
    if ok:
        return min(ok, key=lambda r: r["crps"])
    return min(results, key=lambda r: 2.0 * abs(r["coverage_90"] - 0.90) + abs(r["coverage_50"] - 0.50))


def calibrate_task(model, data, task: str, config: MultiTaskConfig, split: str = "val") -> dict:
    partitions = data.validation_partitions(task)
    assess = partitions["calibration_assess"]
    split_meta = data.meta.get("validation_partitions", {}).get("val", {}).get(task, {})
    loader = DataLoader(assess, batch_size=config.eval_batch_size, shuffle=False, num_workers=0)
    ar1 = fit_task_ar1(data, task)
    results = []
    for factor in DEFAULT_FACTORS:
        result = evaluate_task(
            model, loader, data.normalizer_for(task), task, ar1,
            samples=config.eval_samples, device="cpu", seed=config.seed + 300,
            covariance_scale=factor,
        )
        results.append(result)
    chosen = _pick(results)
    return {"task": task, "split": split, "split_design": split_meta,
            "chosen": chosen, "grid": results}


def calibrate_checkpoint(checkpoint: str | Path, config: MultiTaskConfig, out: str | Path) -> dict:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(
        payload, config,
        data_root=config.data_root, out_root=config.out_root,
        train_stride=config.train_stride, val_stride=config.val_stride,
        eval_batch_size=config.eval_batch_size, eval_samples=config.eval_samples,
        threads=config.threads,
    )
    data = load_multitask_data(config)
    model = build_multitask_model(config, data.meta["temporal_dim"])
    model.load_state_dict(payload["model_state"])
    model.eval()
    report = {task: calibrate_task_coordinate(model, data, task, config) for task in ("m5", "m15")}
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="artifacts/multitask_dense/calibration.json")
    parser.add_argument("--eval-samples", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--train-stride", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    config = MultiTaskConfig(eval_samples=args.eval_samples, eval_batch_size=args.eval_batch_size, train_stride=args.train_stride, val_stride=args.val_stride, threads=args.threads)
    config.validate()
    report = calibrate_checkpoint(args.checkpoint, config, args.out)
    print(json.dumps({task: {
        "coordinate_scales": item["coordinate_scales"],
        "before_coverage_50": item["before"]["coverage_50"],
        "before_coverage_90": item["before"]["coverage_90"],
        "coverage_50": item["after"]["coverage_50"],
        "coverage_90": item["after"]["coverage_90"],
        "crps": item["after"]["crps"],
        "nll": item["after"]["nll"],
    } for task, item in report.items()}, indent=2))


def _coordinate_factors(center: np.ndarray, sample: np.ndarray, actual: np.ndarray,
                       grid: tuple[float, ...] = (0.70, 0.80, 0.90, 1.00, 1.10, 1.20,
                                                  1.35, 1.50, 1.70, 2.00, 2.30, 2.60)) -> list[float]:
    """Choose one interval multiplier per candle coordinate on validation.

    A scalar covariance multiplier cannot repair M5 open (coverage@90 about
    0.66) without over-covering high/low. Scaling each coordinate's
    deviations independently is still a valid diagonal post-hoc transform.
    The objective targets both nominal coverages, with 90% weighted first.
    """
    factors = []
    for i in range(4):
        dev = sample[:, :, i] - center[:, None, i]
        actual_dev = actual[:, i] - center[:, i]
        lo90, hi90 = np.quantile(dev, [0.05, 0.95], axis=1)
        lo50, hi50 = np.quantile(dev, [0.25, 0.75], axis=1)
        best = None
        for factor in grid:
            cov90 = float(((actual_dev >= factor * lo90) & (actual_dev <= factor * hi90)).mean())
            cov50 = float(((actual_dev >= factor * lo50) & (actual_dev <= factor * hi50)).mean())
            objective = 2.0 * abs(cov90 - 0.90) + abs(cov50 - 0.50)
            if best is None or objective < best[0]:
                best = (objective, factor, cov90, cov50)
        factors.append(float(best[1]))
    return factors


def calibrate_task_coordinate(model, data, task: str, config: MultiTaskConfig,
                              split: str = "val") -> dict:
    """Fit multipliers on early validation blocks, assess on later blocks.

    Fit and assessment targets are disjoint chronological blocks. The sealed
    test split is never read. The transform is a mean-preserving covariance
    calibration: component locations are fixed and each Cholesky row is
    multiplied by its coordinate factor, giving covariance D Sigma D. Marginal
    scales and correlations therefore change by design; joint scores are
    recomputed rather than assumed invariant.
    """
    partitions = data.validation_partitions(task)
    fit_subset = partitions["calibration_fit"]
    assess_subset = partitions["calibration_assess"]
    split_meta = data.meta.get("validation_partitions", {}).get("val", {}).get(task, {})
    fit_loader = DataLoader(fit_subset, batch_size=config.eval_batch_size, shuffle=False, num_workers=0)
    assess_loader = DataLoader(assess_subset, batch_size=config.eval_batch_size, shuffle=False, num_workers=0)
    normalizer = data.normalizer_for(task)
    centers, samples, actuals = [], [], []
    generator = torch.Generator(device="cpu").manual_seed(config.seed + 301)
    model.eval()
    with torch.no_grad():
        for batch in fit_loader:
            out = model.forward_task(batch, task)
            b, t = batch["target"].shape[:2]
            mask = batch["target_mask"].reshape(b * t).cpu().numpy().astype(bool)
            prev = batch["target_prev_close"].reshape(b * t).cpu().numpy()[mask]
            center = out.mean().reshape(b * t, 4).cpu().numpy()[mask]
            sample = out.sample_many(config.eval_samples, generator=generator).reshape(
                b * t, config.eval_samples, 4
            ).cpu().numpy()[mask]
            centers.append(decode_coords(normalizer, center, prev))
            samples.append(decode_coords(normalizer, sample, prev[:, None]))
            actuals.append(batch["target_prices"].reshape(b * t, 4).cpu().numpy()[mask])
    center = np.concatenate(centers, axis=0)
    sample = np.concatenate(samples, axis=0)
    actual = np.concatenate(actuals, axis=0)
    factors = _coordinate_factors(center, sample, actual)
    ar1 = fit_task_ar1(data, task)
    before = evaluate_task(model, assess_loader, normalizer, task, ar1, samples=config.eval_samples,
                           device="cpu", seed=config.seed + 302)
    after = evaluate_task(model, assess_loader, normalizer, task, ar1, samples=config.eval_samples,
                          device="cpu", seed=config.seed + 302, coordinate_scales=factors)
    return {
        "task": task, "split": split, "method": "per_coordinate_scale",
        "split_design": split_meta,
        "coordinate_scales": factors, "before": before, "after": after,
    }


if __name__ == "__main__":
    main()
