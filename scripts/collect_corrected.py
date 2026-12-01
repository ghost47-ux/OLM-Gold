"""Collect the corrected-run evidence into one auditable JSON file."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


RUNS = {
    "gaussian_seed7": "artifacts/multitask_corrected/runs/gauss_ref_resume-20261201T120913Z",
    "gaussian_seed11": "artifacts/multitask_corrected/runs/gauss_ref_seed11-20261201T122759Z",
    "structured_seed7": "artifacts/multitask_corrected/runs/struct4_floor_resume-20261201T121627Z",
    "structured_seed11": "artifacts/multitask_corrected/runs/struct4_seed11_floor-20261201T123110Z",
}
HISTORY = {
    "gaussian_seed7": [
        "artifacts/multitask_corrected/runs/gauss_ref_corrected-20261201T114135Z",
        "artifacts/multitask_corrected/runs/gauss_ref_resume-20261201T120913Z",
    ],
    "gaussian_seed11": ["artifacts/multitask_corrected/runs/gauss_ref_seed11-20261201T122759Z"],
    "structured_seed7": [
        "artifacts/multitask_corrected/runs/struct4_corrected-20261201T114148Z",
        "artifacts/multitask_corrected/runs/struct4_resume-20261201T120914Z",
        "artifacts/multitask_corrected/runs/struct4_floor_resume-20261201T121627Z",
    ],
    "structured_seed11": [
        "artifacts/multitask_corrected/runs/struct4_seed11_floor-20261201T123110Z",
        "artifacts/multitask_corrected/runs/struct4_seed11_resume-20261201T125234Z",
    ],
}
CALIBRATION = {
    "gaussian_seed7": "artifacts/reports/calibration_gauss_seed7_only.json",
    "gaussian_seed11": "artifacts/reports/calibration_gauss_seed11_only.json",
    "structured_seed7": "artifacts/reports/calibration_struct_seed7_only.json",
    "structured_seed11": "artifacts/reports/calibration_struct_seed11_only.json",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _best(history: list[Path], final_run: Path) -> dict:
    rows: list[dict] = []
    for run in history:
        rows += [json.loads(line) for line in (run / "validation.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_epoch = {row["train"]["epoch"]: row for row in rows}
    rows = [by_epoch[epoch] for epoch in sorted(by_epoch)]
    final_rows = [json.loads(line) for line in (final_run / "validation.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    best = min(final_rows, key=lambda row: row["score"])
    return {
        "epoch": best["train"]["epoch"],
        "global_step": best["train"]["global_step"],
        "selection_mean_nll": best["score"],
        "m5": best["tasks"]["m5"],
        "m15": best["tasks"]["m15"],
        "validation_curve": [
            {"epoch": row["train"]["epoch"], "mean_nll": row["score"],
             "m5_nll": row["tasks"]["m5"]["nll"], "m15_nll": row["tasks"]["m15"]["nll"]}
            for row in rows
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="artifacts/reports/final_metrics.json")
    parser.add_argument("--compare-seed7", default="artifacts/reports/compare_seed7_assess.json")
    parser.add_argument("--compare-seed11", default="artifacts/reports/compare_seed11_assess.json")
    parser.add_argument("--tail-compare", default="artifacts/reports/tail_compare.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    report = {"runs": {}, "calibration": {}, "comparisons": {}, "tails": None}
    for name, relative in RUNS.items():
        run = root / relative
        history = [root / item for item in HISTORY[name]]
        report["runs"][name] = _best(history, run)
        report["runs"][name]["checkpoint"] = str((run / "checkpoints" / "best.pt").resolve())
        report["runs"][name]["checkpoint_sha256"] = _sha256(run / "checkpoints" / "best.pt")
    for name, relative in CALIBRATION.items():
        path = root / relative
        if path.exists():
            report["calibration"][name] = json.loads(path.read_text(encoding="utf-8"))
    for key, relative in (("seed7", args.compare_seed7), ("seed11", args.compare_seed11)):
        path = root / relative
        if path.exists():
            report["comparisons"][key] = json.loads(path.read_text(encoding="utf-8"))
    tail_path = root / args.tail_compare
    if tail_path.exists():
        report["tails"] = json.loads(tail_path.read_text(encoding="utf-8"))
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), "runs": list(report["runs"]), "comparisons": list(report["comparisons"])}))


if __name__ == "__main__":
    main()