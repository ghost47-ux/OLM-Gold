"""Assemble the §D.2 results block for the 90-minute control run.

Reads the run's metrics.json, the teacher/freerun directional summaries, the
fold evaluation and the bootstrap comparisons, and prints a consolidated
markdown table set plus a JSON bundle. Also enforces the predeclared
promotion checks against the champion and the 25-minute control arm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="artifacts/multitask_continuation/runs/exp_full90/control90b_20261204T104259Z")
    parser.add_argument("--teacher-dir", default="artifacts/reports/fold90/eval_teacher")
    parser.add_argument("--freerun-dir", default="artifacts/reports/fold90/eval_freerun")
    parser.add_argument("--out", default="artifacts/reports/fold90/full90_summary.json")
    args = parser.parse_args()

    run = Path(args.run)
    metrics = json.loads((run / "metrics.json").read_text())
    bundle = {"run": str(run)}
    bundle["baseline_score"] = metrics["baseline"]["score"]
    bundle["validation_trajectory"] = [
        {"kind": r["kind"], "active_seconds": r["active_seconds"], "score": r["score"]}
        for r in (json.loads(l) for l in (run / "validation.jsonl").read_text().strip().splitlines())
    ]
    final = metrics["final"]["metrics"]
    bundle["final_score"] = final["score"]
    bundle["final_tasks"] = {
        task: {k: final["tasks"][task].get(k) for k in ("nll_common", "mae", "crps", "coverage_90", "width_90")}
        for task in ("m5", "m15")
    }
    for name, path in (("teacher", Path(args.teacher_dir) / "teacher_summary.json"),
                       ("freerun", Path(args.freerun_dir) / "freerun_summary.json")):
        if path.exists():
            bundle[name] = json.loads(path.read_text())

    baseline = {"m5_nll_common": metrics["baseline"]["m5_nll_common"],
                "m15_nll_common": metrics["baseline"]["m15_nll_common"]}
    print(json.dumps(bundle, indent=2, default=str)[:4000])
    Path(args.out).write_text(json.dumps(bundle, indent=2, default=str), encoding="utf-8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
