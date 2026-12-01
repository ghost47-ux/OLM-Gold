"""Sensitivity of the common hurdle NLL to the declared zero resolution."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.model import build_multitask_model
from olm.multitask.scoring import common_candle_nll_values


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batches", type=int, default=16)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    base = MultiTaskConfig(out_root="artifacts/multitask_corrected", threads=a.threads)
    data = load_multitask_data(base)
    ckpt = Path("artifacts/multitask_corrected/runs") / a.run / "checkpoints/best.pt"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = config_from_checkpoint(payload, base)
    model = build_multitask_model(cfg, data.meta["temporal_dim"])
    model.load_state_dict(payload["model_state"]); model.eval()
    eps_grid = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
    report = {}
    for task in ("m5", "m15"):
        loader = DataLoader(data.validation_partitions(task)["selection"],
                            batch_size=cfg.eval_batch_size, shuffle=False)
        chunks = {e: [] for e in eps_grid}
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if i >= a.batches: break
                out = model.forward_task(batch, task)
                mask = batch["target_mask"].reshape(-1).bool()
                for eps in eps_grid:
                    v = common_candle_nll_values(out, batch["target"], data.normalizer_for(task), eps=eps)
                    chunks[eps].append(v.reshape(-1)[mask])
        report[task] = {}
        for eps in eps_grid:
            values = torch.cat(chunks[eps])
            report[task][str(eps)] = {"count": int(values.numel()), "mean": float(values.mean())}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()