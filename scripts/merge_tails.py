"""Merge the two calibrated tail reports into one comparison JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gaussian", required=True)
    parser.add_argument("--structured", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    g = json.loads(Path(args.gaussian).read_text(encoding="utf-8"))
    s = json.loads(Path(args.structured).read_text(encoding="utf-8"))
    merged = {"samples": g["samples"], "checkpoints": {"gaussian": g["checkpoint"], "structured": s["checkpoint"]}, "tasks": {}}
    for task in ("m5", "m15"):
        gt = g["tasks"][task]
        st = s["tasks"][task]
        merged["tasks"][task] = {
            "count": gt["count"],
            "actual_upper": gt["actual_upper"],
            "actual_lower": gt["actual_lower"],
            "gaussian": {
                "sampled_upper": gt["sampled_upper"],
                "sampled_lower": gt["sampled_lower"],
                "crps_per_example": gt["crps_per_example"],
                "sample_range": gt["sample_range"],
                "actual_range": gt["actual_range"],
                "zero_fractions": [gt["actual_upper_zero_fraction"], gt["sampled_upper_zero_fraction"]],
            },
            "structured": {
                "sampled_upper": st["sampled_upper"],
                "sampled_lower": st["sampled_lower"],
                "crps_per_example": st["crps_per_example"],
                "sample_range": st["sample_range"],
                "actual_range": st["actual_range"],
                "zero_fractions": [st["actual_upper_zero_fraction"], st["sampled_upper_zero_fraction"]],
            },
        }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(json.dumps({"out": args.out, "tasks": list(merged["tasks"])}))


if __name__ == "__main__":
    main()