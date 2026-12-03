"""Summarize a continuation run without loading the model or data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt(value, digits=6):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run = Path(args.run_dir)
    state = json.loads((run / "training_state.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (run / "validation.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    checks = [json.loads(line) for line in (run / "checkpoints.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = ["# Continuation run summary", "", f"- run: `{run}`",
             f"- active seconds: {state['profile']['active_seconds']:.3f}",
             f"- optimizer steps: {state['profile']['steps']}",
             f"- wall seconds: {state['profile']['wall_seconds']:.3f}",
             f"- source: `{state['source_checkpoint']}`",
             f"- source sha256: `{state['source_sha256']}`",
             f"- best overall: `{state['best_overall']['path']}`",
             f"- best overall sha256: `{state['best_overall']['sha256']}`",
             f"- final: `{state['final']['path']}`",
             f"- final sha256: `{state['final']['sha256']}`", ""]
    lines += ["## Validation curve", "",
              "| idx | kind | active s | step | score | M5 common | M15 common | M5 MAE | M15 MAE | M5 CRPS | M15 CRPS |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        metrics = row["metrics"]
        tasks = metrics.get("tasks", metrics)
        m5, m15 = tasks["m5"], tasks["m15"]
        lines.append("| {idx} | {kind} | {active:.1f} | {step} | {score:.6f} | {m5n:.6f} | {m15n:.6f} | {m5mae:.4f} | {m15mae:.4f} | {m5crps:.4f} | {m15crps:.4f} |".format(
            idx=row["validation_index"], kind=row["kind"], active=row["active_seconds"],
            step=row["global_step"], score=row["score"], m5n=m5["nll_common"],
            m15n=m15["nll_common"], m5mae=m5["mae"], m15mae=m15["mae"],
            m5crps=m5["crps"], m15crps=m15["crps"]))
    lines += ["", "## Coverage, width, and hurdle atom calibration", "",
              "| idx | kind | M5 cov90 | M15 cov90 | M5 width90 | M15 width90 | M5 u atom pred/actual | M5 d atom pred/actual | M15 u atom pred/actual | M15 d atom pred/actual |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        tasks = row["metrics"].get("tasks", row["metrics"])
        atoms = row["atom_calibration"]
        m5, m15 = tasks["m5"], tasks["m15"]
        a5, a15 = atoms["m5"], atoms["m15"]
        lines.append("| {idx} | {kind} | {c5:.4f} | {c15:.4f} | {w5:.4f} | {w15:.4f} | {u5p:.4f}/{u5a:.4f} | {d5p:.4f}/{d5a:.4f} | {u15p:.4f}/{u15a:.4f} | {d15p:.4f}/{d15a:.4f} |".format(
            idx=row["validation_index"], kind=row["kind"], c5=m5["coverage_90"],
            c15=m15["coverage_90"], w5=m5["width_90"], w15=m15["width_90"],
            u5p=a5["upper_predicted_atom"], u5a=a5["upper_actual_zero_fraction"],
            d5p=a5["lower_predicted_atom"], d5a=a5["lower_actual_zero_fraction"],
            u15p=a15["upper_predicted_atom"], u15a=a15["upper_actual_zero_fraction"],
            d15p=a15["lower_predicted_atom"], d15a=a15["lower_actual_zero_fraction"]))
    lines += ["", "## Checkpoints", "",
              "| label | active s | step | bytes | sha256 |",
              "|---|---:|---:|---:|---|"]
    for ck in checks:
        lines.append(f"| {ck.get('label','')} | {ck['active_seconds']:.1f} | {ck['global_step']} | {ck['bytes']} | `{ck['sha256']}` |")
    lines += ["", "## Profile", "", "```json", json.dumps(state["profile"], indent=2), "```", ""]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:80]))


if __name__ == "__main__":
    main()