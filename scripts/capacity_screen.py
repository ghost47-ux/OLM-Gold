"""Small fixed-batch capacity screen on the common hurdle measure."""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.model import build_multitask_model
from olm.multitask.scoring import (
    COMMON_ZERO_EPS, _gaussian_wick_common, _structured_wick_common,
)


def decompose(output, target_z, normalizer, eps=COMMON_ZERO_EPS):
    z = target_z.reshape(-1, 4)
    mean = torch.as_tensor(normalizer.mean, dtype=z.dtype, device=z.device)
    std = torch.as_tensor(normalizer.std, dtype=z.dtype, device=z.device)
    raw = z * std + mean
    g, b = raw[..., 0], raw[..., 1]
    u = F.softplus(raw[..., 2]) - 1e-8
    d = F.softplus(raw[..., 3]) - 1e-8
    flat = output._flattened()
    if hasattr(output, "log_prob_candle"):
        signed, eu, lpu, ed, lpd = _structured_wick_common(flat, g, b, u, d, eps)
    else:
        signed, eu, lpu, ed, lpd = _gaussian_wick_common(flat, g, b, u, d, eps, mean, std)
    zu, zd = u <= eps, d <= eps
    body = -signed
    upper = -torch.where(zu, torch.log(eu.clamp_min(1e-30)), lpu)
    lower = -torch.where(zd, torch.log(ed.clamp_min(1e-30)), lpd)
    return body, upper, lower, eu, ed, zu.float(), zd.float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    base = MultiTaskConfig(out_root="artifacts/multitask_corrected", threads=a.threads)
    data = load_multitask_data(base)
    rows = []
    for run in a.runs:
        ckpt = Path("artifacts/multitask_corrected/runs") / run / "checkpoints/best.pt"
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = config_from_checkpoint(payload, base)
        model = build_multitask_model(cfg, data.meta["temporal_dim"])
        model.load_state_dict(payload["model_state"]); model.eval()
        for task in ("m5", "m15"):
            loader = DataLoader(data.validation_partitions(task)["selection"],
                                batch_size=cfg.eval_batch_size, shuffle=False)
            acc = {k: [] for k in ("body", "upper", "lower", "eu", "ed", "zu", "zd")}
            with torch.no_grad():
                for i, batch in enumerate(loader):
                    if i >= a.batches: break
                    out = model.forward_task(batch, task)
                    values = decompose(out, batch["target"], data.normalizer_for(task))
                    mask = batch["target_mask"].reshape(batch["target"].shape[:2]).reshape(-1).bool()
                    for name, value in zip(acc, values):
                        acc[name].append(value.reshape(-1)[mask])
            merged = {k: torch.cat(v) for k, v in acc.items()}
            body = float(merged["body"].mean()); upper = float(merged["upper"].mean()); lower = float(merged["lower"].mean())
            rows.append({"run": run, "task": task, "count": int(merged["body"].numel()),
                         "common_nll": body + upper + lower, "body_nll": body,
                         "upper_nll": upper, "lower_nll": lower,
                         "event_u": float(merged["eu"].mean()), "event_d": float(merged["ed"].mean()),
                         "actual_zero_u": float(merged["zu"].mean()), "actual_zero_d": float(merged["zd"].mean())})
            print(json.dumps(rows[-1]), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()