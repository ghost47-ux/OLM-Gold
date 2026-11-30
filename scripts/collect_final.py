"""Collect the frozen dense-run evidence into one JSON summary."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "multitask_dense" / "runs"


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _last_validation(run: Path):
    lines = (run / "validation.jsonl").read_text(encoding="utf-8").splitlines()
    return json.loads(lines[-1])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _task_summary(record, task: str):
    metrics = record["tasks"][task]
    keep = (
        "nll", "mae", "mae_dominant", "mae_persistence", "mae_ar1",
        "crps", "crps_median", "crps_encoded", "coverage_50", "coverage_90",
        "joint_coverage_50", "joint_coverage_90", "width_50", "width_90",
        "pit_mean", "component_entropy", "min_component_weight",
        "max_component_weight", "max_condition_number", "count",
        "energy_score", "variogram_score", "bootstrap_95", "bootstrap_mae_delta_95",
    )
    out = {key: metrics[key] for key in keep if key in metrics}
    out["per_coordinate"] = metrics.get("per_coordinate")
    return out


def _calibration_summary(calibration, task: str):
    entry = calibration[task]
    return {
        "coordinate_scales": entry["coordinate_scales"],
        "before": {key: entry["before"][key] for key in
                   ("nll", "crps", "crps_encoded", "coverage_50", "coverage_90", "joint_coverage_90")},
        "after": {key: entry["after"][key] for key in
                  ("nll", "crps", "crps_encoded", "coverage_50", "coverage_90", "joint_coverage_90")},
    }


def _run_block(run: Path):
    summary = _read_json(run / "summary.json")
    validation = _last_validation(run)
    calibration = _read_json(run / "calibration.json")
    return {
        "run_dir": str(run.relative_to(ROOT)),
        "best_mean_nll": summary["best_mean_nll"],
        "best_epoch": summary["epoch"],
        "global_step": summary["global_step"],
        "parameters": summary["parameters"],
        "checkpoint_sha256": _sha256(run / "checkpoints" / "best.pt"),
        "selection": {
            "mean_nll": validation["score"],
            "tasks": {task: _task_summary(validation, task) for task in ("m5", "m15")},
        },
        "calibration": {task: _calibration_summary(calibration, task) for task in ("m5", "m15")},
        "calibration_assessment": {
            task: _task_summary(_read_json(run / "evaluation_calibration_assess.json"), task)
            for task in ("m5", "m15")
        },
    }


def _ablation(pattern: str):
    run = sorted(RUNS.glob(pattern))[0]
    record = _last_validation(run)
    return {
        "run_dir": str(run.relative_to(ROOT)),
        "best_mean_nll": _read_json(run / "summary.json")["best_mean_nll"],
        "tasks": {task: _task_summary(record, task) for task in ("m5", "m15")},
    }


def main() -> None:
    primary = sorted(RUNS.glob("dense_seed7_corrected-*"))[0]
    replication = sorted(RUNS.glob("dense_seed11_corrected-*"))[0]
    payload = {
        "note": "Real XAU/USD dense runs. Test partition remains sealed.",
        "primary": _run_block(primary),
        "replication": _run_block(replication),
        "ablations": {
            "diagonal_covariance": _ablation("dense_seed7_diagonal4-*"),
            "nll_only": _ablation("dense_seed7_nll4-*"),
        },
    }
    out = ROOT / "artifacts" / "multitask_dense" / "final_summary.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "primary": payload["primary"]["best_mean_nll"],
                      "replication": payload["replication"]["best_mean_nll"]}, indent=2))


if __name__ == "__main__":
    main()
