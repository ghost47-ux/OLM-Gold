import json, os
roots = {
    "gauss_seed11": "artifacts/multitask_corrected/runs/gauss_ref_seed11-20261201T122759Z",
    "struct_floor_seed11": "artifacts/multitask_corrected/runs/struct4_seed11_floor-20261201T123110Z",
    "struct_ladder_pilot_seed17": "artifacts/multitask_corrected/runs/struct4_wick4_ladder_pilot_seed17-20261201T142411Z",
    "final_s4w4_seed17": "artifacts/multitask_corrected/runs/final_s4w4_seed17-20261201T145910Z",
    "final_s4w4_seed7": "artifacts/multitask_corrected/runs/final_s4w4_seed7-20261201T145910Z",
    "final_s4w4_seed11": "artifacts/multitask_corrected/runs/final_s4w4_seed11-20261201T145911Z",
}
print("run steps grad_mean grad_max grad_p95 clipped_pct preclip_ratio_mean m5_head m15_head shared_cosine")
for name, root in roots.items():
    path = os.path.join(root, "batches.jsonl")
    if not os.path.exists(path):
        print(name, "missing"); continue
    rows = [json.loads(x) for x in open(path, encoding="utf-8")]
    grads = [r["raw_grad_norm"] for r in rows if "raw_grad_norm" in r]
    if not grads:
        print(name, "no gradients"); continue
    def mean(key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return sum(values) / len(values) if values else float("nan")
    gs = sorted(grads)
    p95 = gs[min(len(gs) - 1, int(0.95 * len(gs)))]
    clipped = sum(1 for x in grads if x > 5.0)
    ratios = [r["clip_ratio"] for r in rows if "clip_ratio" in r]
    print(name, len(rows), round(sum(grads) / len(grads), 3), round(max(grads), 3), round(p95, 3),
          round(100.0 * clipped / len(grads), 2), round(sum(ratios) / len(ratios), 3),
          round(mean("m5_head_grad_norm"), 3), round(mean("m15_head_grad_norm"), 3),
          round(mean("shared_grad_cosine"), 3))