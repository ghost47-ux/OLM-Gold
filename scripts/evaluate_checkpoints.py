"""Evaluate one or more frozen checkpoints on a fixed partition."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.evaluation import evaluate_task, fit_task_ar1
from olm.multitask.model import build_multitask_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+")
    p.add_argument("--checkpoints", nargs="+")
    p.add_argument("--labels", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--partition", default="calibration_assess")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    if not a.runs and not a.checkpoints:
        p.error("provide --runs or --checkpoints")
    if a.labels is not None and (a.checkpoints is None or len(a.labels) != len(a.checkpoints)):
        p.error("--labels requires one label per --checkpoints path")
    torch.set_num_threads(a.threads)
    base = MultiTaskConfig(out_root="artifacts/multitask_corrected", threads=a.threads)
    data = load_multitask_data(base)
    ar1 = {task: fit_task_ar1(data, task) for task in ("m5", "m15")}
    report = {}
    if a.checkpoints:
        items = [(label, Path(path)) for label, path in zip(
            a.labels or [Path(path).stem for path in a.checkpoints], a.checkpoints
        )]
    else:
        items = [
            (run, Path("artifacts/multitask_corrected/runs") / run / "checkpoints/best.pt")
            for run in a.runs
        ]
    for run, ckpt in items:
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = config_from_checkpoint(payload, base)
        model = build_multitask_model(cfg, data.meta["temporal_dim"])
        model.load_state_dict(payload["model_state"]); model.eval()
        entry = {}
        for task in ("m5", "m15"):
            loader = DataLoader(data.validation_partitions(task)[a.partition],
                                batch_size=cfg.eval_batch_size, shuffle=False)
            result = evaluate_task(
                model, loader, data.normalizer_for(task), task,
                ar1[task], samples=a.samples, device="cpu", seed=a.seed,
            )
            keep = ("count", "nll", "nll_common", "nll_price_space", "mae", "mae_dominant",
                    "mae_persistence", "mae_ar1", "crps", "crps_median", "crps_mean",
                    "crps_encoded", "energy_score",
                    "variogram_score", "coverage_50", "coverage_90", "joint_coverage_50",
                    "joint_coverage_90", "width_50", "width_90", "width_50_mean",
                    "width_90_mean", "pit_mean", "mean_scale", "component_entropy")
            entry[task] = {k: result[k] for k in keep if k in result}
            entry[task]["bootstrap_95"] = result.get("bootstrap_95", {})
            print(json.dumps({"run": run, "task": task, **entry[task]}), flush=True)
        report[run] = entry
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()