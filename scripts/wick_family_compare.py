"""Compare Gamma and Weibull shapes for positive wick residuals.

The structured head predicts a conditional mean m(g,b) for each wick.  On
held-out positive wicks the standardized residual r=u/m should have unit mean
if that conditional mean is calibrated.  We fit a unit-mean Gamma shape and a
unit-mean Weibull shape on the selection partition and evaluate both fixed
shapes on calibration_assess.  This is a family-shape comparison, not a
replacement of the hurdle-Gamma likelihood used for training.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.model import build_multitask_model
from olm.models.structured_head import WICK_FLOOR


def _sqrt2(): return math.sqrt(2.0)


def gamma_logpdf(r, k):
    k = torch.as_tensor(k, dtype=r.dtype)
    return (k - 1.0) * torch.log(r) - k * r + k * torch.log(k) - torch.lgamma(k)


def weibull_logpdf(r, k):
    k = torch.as_tensor(k, dtype=r.dtype)
    scale = 1.0 / torch.exp(torch.lgamma(1.0 + 1.0 / k))
    z = r / scale
    return torch.log(k) - torch.log(scale) + (k - 1.0) * torch.log(z) - z.pow(k)


def fit_gamma(r):
    # Mean-one Gamma: E[r]=1, so rate=shape.  Solve the score equation by
    # bisection because the objective is monotone on the positive shape axis.
    target = float(-torch.log(r).mean())
    lo, hi = 0.05, 50.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        value = math.log(mid) - float(torch.special.digamma(torch.tensor(mid)))
        # log(k)-digamma(k) decreases in k.  If it is below the target, the
        # root is to the LEFT (smaller k), not to the right.
        if value < target: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)


def fit_weibull(r):
    best = (1e30, None)
    for k in torch.logspace(math.log10(0.25), math.log10(5.0), 500):
        value = float(-weibull_logpdf(r, k).mean())
        if value < best[0]: best = (value, float(k))
    return best[1]


def residuals(model, data, task, partition, limit=None):
    loader = DataLoader(data.validation_partitions(task)[partition],
                        batch_size=32, shuffle=False)
    us, ds, mus, mds = [], [], [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if limit and i >= limit: break
            out = model.forward_task(batch, task)
            flat = out._flattened()
            z = batch["target"]; norm = data.normalizer_for(task)
            std = torch.as_tensor(norm.std, dtype=z.dtype); mean = torch.as_tensor(norm.mean, dtype=z.dtype)
            raw = z * std + mean
            g, b = raw[..., 0], raw[..., 1]
            u = F.softplus(raw[..., 2]) - 1e-8; d = F.softplus(raw[..., 3]) - 1e-8
            mask = batch["target_mask"].reshape(z.shape[:2]).reshape(-1).bool()
            lu, su, ru = flat._u_params(g.reshape(-1), b.reshape(-1))
            mu = (torch.softmax(lu, -1)[:, 1:] * (su / ru)).sum(-1)
            ld, sd, rd = flat._d_params(g.reshape(-1), b.reshape(-1), u.reshape(-1))
            md = (torch.softmax(ld, -1)[:, 1:] * (sd / rd)).sum(-1)
            for arr, v in ((us, u), (ds, d), (mus, mu), (mds, md)):
                arr.append(v.reshape(-1)[mask])
    return (torch.cat(us), torch.cat(ds), torch.cat(mus), torch.cat(mds))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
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
    report = {}
    for task in ("m5", "m15"):
        sel = residuals(model, data, task, "selection")
        ass = residuals(model, data, task, "calibration_assess")
        task_report = {}
        for name, idx in (("upper", 0), ("lower", 1)):
            u = sel[idx]; m = sel[idx + 2];
            ua = ass[idx]; ma = ass[idx + 2]
            keep = (u > WICK_FLOOR) & torch.isfinite(m) & (m > 1e-12)
            keepa = (ua > WICK_FLOOR) & torch.isfinite(ma) & (ma > 1e-12)
            r = (u[keep] / m[keep]).double(); ra = (ua[keepa] / ma[keepa]).double()
            kg = fit_gamma(r); kw = fit_weibull(r)
            task_report[name] = {
                "selection_positive": int(r.numel()), "assess_positive": int(ra.numel()),
                "residual_mean": float(r.mean()), "residual_median": float(r.median()),
                "gamma_shape": kg, "weibull_shape": kw,
                "gamma_assess_nll": float(-gamma_logpdf(ra, kg).mean()),
                "weibull_assess_nll": float(-weibull_logpdf(ra, kw).mean()),
                "assess_residual_p99": float(torch.quantile(ra, 0.99)),
            }
        report[task] = task_report
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()