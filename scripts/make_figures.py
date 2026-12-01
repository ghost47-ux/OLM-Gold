"""Small dependency-free SVG figures for the corrected experiments."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "reports" / "figures"

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def _scale(value, lo, hi, a, b):
    if hi <= lo:
        return (a + b) / 2
    return a + (value - lo) / (hi - lo) * (b - a)


def _line_chart(series, title, ylabel, path, width=760, height=360):
    left, right, top, bottom = 74, 18, 42, 52
    xs = [x for points in series.values() for x, _ in points]
    ys = [y for points in series.values() for _, y in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    pad = (ymax - ymin) * 0.08 or 1.0
    ymin -= pad; ymax += pad
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="24" font-family="sans-serif" font-size="16">{title}</text>']
    for i in range(5):
        value = ymin + (ymax - ymin) * i / 4
        y = _scale(value, ymin, ymax, height - bottom, top)
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.2f}</text>')
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>')
    parts.append(f'<text x="20" y="{height/2}" transform="rotate(-90 20 {height/2})" text-anchor="middle" font-family="sans-serif" font-size="12">{ylabel}</text>')
    for idx, (name, points) in enumerate(series.items()):
        color = COLORS[idx % len(COLORS)]
        coords = " ".join(f"{_scale(x, xmin, xmax, left, width-right):.2f},{_scale(y, ymin, ymax, height-bottom, top):.2f}" for x, y in points)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>')
        ly = top + 14 + idx * 18
        parts.append(f'<line x1="{width-170}" y1="{ly}" x2="{width-150}" y2="{ly}" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<text x="{width-144}" y="{ly+4}" font-family="sans-serif" font-size="11">{name}</text>')
    for i in range(5):
        value = xmin + (xmax - xmin) * i / 4
        x = _scale(value, xmin, xmax, left, width-right)
        parts.append(f'<text x="{x:.2f}" y="{height-bottom+18}" text-anchor="middle" font-family="sans-serif" font-size="11">{value:.0f}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _bar_chart(groups, labels, title, ylabel, path, width=760, height=380):
    left, right, top, bottom = 84, 20, 46, 64
    values = [value for group in groups.values() for value in group]
    ymax = max(values) * 1.08 or 1.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="26" font-family="sans-serif" font-size="16">{title}</text>']
    n_groups = len(groups)
    n_bars = len(labels)
    bar_w = (width - left - right) / n_groups / (n_bars + 0.8)
    for gi, (name, group) in enumerate(groups.items()):
        base_x = left + gi * (width - left - right) / n_groups + bar_w * 0.4
        for bi, value in enumerate(group):
            h = (height - top - bottom) * value / ymax
            x = base_x + bi * bar_w
            y = height - bottom - h
            parts.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w*0.86:.2f}" height="{h:.2f}" fill="{COLORS[bi % len(COLORS)]}"/>')
        parts.append(f'<text x="{base_x + n_bars*bar_w/2:.2f}" y="{height-bottom+20}" text-anchor="middle" font-family="sans-serif" font-size="11">{name}</text>')
    for bi, label in enumerate(labels):
        lx = width - right - (n_bars - bi) * 120
        parts.append(f'<rect x="{lx}" y="{top-18}" width="12" height="12" fill="{COLORS[bi % len(COLORS)]}"/>')
        parts.append(f'<text x="{lx+18}" y="{top-8}" font-family="sans-serif" font-size="11">{label}</text>')
    parts.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#333"/>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#333"/>')
    for i in range(5):
        value = ymax * i / 4
        y = height - bottom - (height - top - bottom) * i / 4
        parts.append(f'<text x="{left-8}" y="{y+4}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.2f}</text>')
        parts.append(f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#eeeeee"/>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = {
        "Gaussian seed 7": [
            ROOT / "artifacts/multitask_corrected/runs/gauss_ref_corrected-20261201T114135Z",
            ROOT / "artifacts/multitask_corrected/runs/gauss_ref_resume-20261201T120913Z",
        ],
        "Gaussian seed 11": [ROOT / "artifacts/multitask_corrected/runs/gauss_ref_seed11-20261201T122759Z"],
        "Structured seed 7": [
            ROOT / "artifacts/multitask_corrected/runs/struct4_corrected-20261201T114148Z",
            ROOT / "artifacts/multitask_corrected/runs/struct4_resume-20261201T120914Z",
            ROOT / "artifacts/multitask_corrected/runs/struct4_floor_resume-20261201T121627Z",
        ],
        "Structured seed 11": [
            ROOT / "artifacts/multitask_corrected/runs/struct4_seed11_floor-20261201T123110Z",
            ROOT / "artifacts/multitask_corrected/runs/struct4_seed11_resume-20261201T125234Z",
        ],
    }
    curves, gradients = {}, {}
    for name, history in runs.items():
        rows, batches = [], []
        for run in history:
            rows += [json.loads(line) for line in (run / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
            batches += [json.loads(line) for line in (run / "batches.jsonl").read_text(encoding="utf-8").splitlines()]
        by_epoch = {row["train"]["epoch"]: row for row in rows}
        rows = [by_epoch[epoch] for epoch in sorted(by_epoch)]
        by_step = {row["global_step"]: row for row in batches}
        batches = [by_step[step] for step in sorted(by_step)]
        curves[name] = [(row["train"]["epoch"], row["score"]) for row in rows]
        gradients[name] = [(row["global_step"], row["raw_grad_norm"]) for row in batches]
    _line_chart(curves, "Selection NLL by epoch", "mean NLL", OUT / "learning_curves.svg")
    _line_chart(gradients, "Raw gradient norm by optimizer step", "raw grad norm", OUT / "gradient_norms.svg")
    tails = json.loads((ROOT / "artifacts/reports/tail_compare_seed11.json").read_text(encoding="utf-8"))
    for task in ("m5", "m15"):
        task_tails = tails["tasks"][task]
        groups = {
            "actual": [task_tails["actual_upper"]["p99"], task_tails["actual_upper"]["p999"]],
            "Gaussian": [task_tails["gaussian"]["sampled_upper"]["p99"], task_tails["gaussian"]["sampled_upper"]["p999"]],
            "Structured": [task_tails["structured"]["sampled_upper"]["p99"], task_tails["structured"]["sampled_upper"]["p999"]],
        }
        _bar_chart(groups, ["p99", "p999"], f"{task.upper()} upper-wick tail (log units)", "log wick",
                   OUT / f"wick_tails_{task}.svg")
    print(json.dumps({"out": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()