"""Diagnose the conditional-location weakness of the signed (g, b) mixture.

Measures, on train and validation-selection partitions, for M5 and M15:

  * spread of the predicted conditional mixture means across origins;
  * mixture-weight statistics and component-mean collapse;
  * distributions of P(bullish) and P(close-to-close up);
  * Pearson and Spearman correlation of predicted vs actual signed targets;
  * conditional behaviour across recent-return and recent-volatility deciles;
  * gradient norms of the joint NLL and of the proposed directional Brier
    objective, decomposed over signed means / logits / Cholesky / wick nets /
    backbone, with the relative contribution of the directional objective.

Output: JSON + console summary. No training, no checkpoint modification.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.directional import (
    DIRECTIONAL_TOL,
    actual_direction_labels,
    directional_probabilities,
)
from olm.multitask.model import build_multitask_model
from olm.multitask.scoring import encoded_candle_nll_values

OUT = Path("artifacts/reports/directional_learning")
CHECKPOINT_DEFAULT = (
    "artifacts/multitask_continuation/runs/cont_s4w4_seed7_resume-20261203T092159Z/"
    "checkpoints/best_continued.pt"
)


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=CHECKPOINT_DEFAULT)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--train-blocks", type=int, default=256)
    p.add_argument("--grad-batches", type=int, default=8)
    p.add_argument("--seed", type=int, default=11)
    return p.parse_args(argv)


def directional_brier_values(output, target_z: torch.Tensor, normalizer, tol: float) -> torch.Tensor:
    """Differentiable three-class Brier for polarity and close-to-close."""
    flat = output._flattened()
    weights = torch.softmax(flat.signed_logits, dim=-1)  # (N, K)
    mu = flat.signed_loc  # (N, K, 2)
    tril = flat.signed_tril  # (N, K, 2, 2)
    sd_b = torch.sqrt(tril[..., 1, 0].square() + tril[..., 1, 1].square())
    sd_cc = torch.sqrt((tril[..., 0, 0] + tril[..., 1, 0]).square() + tril[..., 1, 1].square())
    mu_cc = mu[..., 0] + mu[..., 1]

    def three_class(mean: torch.Tensor, sd: torch.Tensor) -> torch.Tensor:
        z_hi = (tol - mean) / sd
        z_lo = (-tol - mean) / sd
        Phi = lambda z: 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
        p_up = 1.0 - Phi(z_hi)
        p_down = Phi(z_lo)
        p_flat = (Phi(z_hi) - Phi(z_lo)).clamp_min(0.0)
        total = p_up + p_down + p_flat
        return torch.stack([p_down, p_flat, p_up], dim=-1) / total.unsqueeze(-1)

    p_body = (weights.unsqueeze(-1) * three_class(mu[..., 1], sd_b)).sum(dim=1)  # (N, 3)
    p_cc = (weights.unsqueeze(-1) * three_class(mu_cc, sd_cc)).sum(dim=1)
    std = torch.as_tensor(normalizer.std, dtype=target_z.dtype, device=target_z.device)
    mean_n = torch.as_tensor(normalizer.mean, dtype=target_z.dtype, device=target_z.device)
    raw = target_z.reshape(-1, 4) * std + mean_n
    b_raw, g_raw = raw[..., 1], raw[..., 0]
    body_label = torch.where(b_raw > tol, 2.0, torch.where(b_raw < -tol, 0.0, 1.0))
    cc_raw = g_raw + b_raw
    cc_label = torch.where(cc_raw > tol, 2.0, torch.where(cc_raw < -tol, 0.0, 1.0))
    n_classes = 3

    def brier(probs: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        onehot = torch.nn.functional.one_hot(label.long(), n_classes).to(probs.dtype)
        return ((probs - onehot) ** 2).sum(dim=-1)

    values = 0.5 * (brier(p_body, body_label) + brier(p_cc, cc_label))
    leading = output.hidden.shape[:-1]
    return values.reshape(leading)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    if ra.std() < 1e-15 or rb.std() < 1e-15:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def diagnose_outputs(model, data, loader, task: str, device: str = "cpu") -> dict:
    """Context-sensitivity and correlation diagnostics over a partition."""
    own = data.arrays["5min" if task == "m5" else "15min"]
    rows = {
        "mean_g": [], "mean_b": [], "mean_cc": [], "p_bull": [], "p_up": [],
        "comp_mean_std": [], "weight_std": [], "pairwise_mean_dist": [],
        "sd_cc": [], "actual_cc": [], "actual_b": [], "actual_g": [],
        "target_ts": [], "prev_close": [],
    }
    with torch.no_grad():
        for batch in loader:
            b, w = batch["target"].shape[:2]
            mask = batch["target_mask"].reshape(b, w).cpu().numpy().astype(bool)
            out = model.forward_task(batch, task)
            weights = torch.softmax(out.signed_logits, dim=-1)  # (b, w, K)
            mu = out.signed_loc  # (b, w, K, 2)
            weighted = (weights.unsqueeze(-1) * mu).sum(dim=-2)  # (b, w, 2)
            probs = directional_probabilities(out)
            comp_mean_std = mu.std(dim=2, unbiased=False)  # spread across components
            # pairwise mean distance between components
            diff = mu.unsqueeze(2) - mu.unsqueeze(1)  # (b, w, K, K, 2)
            pdist = diff.norm(dim=-1)  # (b, w, K, K)
            K = pdist.shape[-1]
            iu = torch.triu_indices(K, K, offset=1)
            pairwise = pdist[..., iu[0], iu[1]].mean(dim=-1)  # (b, w)
            weight_std = weights.std(dim=2, unbiased=False)  # (b, w, K)
            raw = batch["target"] * torch.as_tensor(
                data.normalizer_for(task).std, dtype=torch.float32
            ) + torch.as_tensor(data.normalizer_for(task).mean, dtype=torch.float32)
            per_position = {
                "mean_g": weighted[..., 0], "mean_b": weighted[..., 1],
                "mean_cc": weighted.sum(-1), "p_bull": probs.p_body_bull,
                "p_up": probs.p_cc_up, "sd_cc": probs.sd_cc,
                "pairwise_mean_dist": pairwise,
            }
            per_origin = {
                "comp_mean_std": comp_mean_std.norm(dim=-1),
                "weight_std": weight_std,
            }
            for key, tensor in per_position.items():
                rows[key].append(tensor.reshape(b, w).numpy()[mask])
            for key, tensor in per_origin.items():
                rows[key].append(tensor.reshape(b, w).numpy()[mask] if tensor.dim() == 2 else tensor.numpy()[mask])
            rows["actual_cc"].append(raw[..., 0].add(raw[..., 1]).numpy()[mask])
            rows["actual_b"].append(raw[..., 1].numpy()[mask])
            rows["actual_g"].append(raw[..., 0].numpy()[mask])
            rows["target_ts"].append(batch["target_ts"].reshape(b, w).numpy()[mask])
            rows["prev_close"].append(batch["target_prev_close"].reshape(b, w).numpy()[mask])
    stacked = {k: np.concatenate(v) for k, v in rows.items()}
    ts_seconds = own.ts.astype("datetime64[s]").astype(np.int64)
    order = np.argsort(ts_seconds)
    candle_index = order[np.searchsorted(ts_seconds[order], stacked["target_ts"])]
    labels = actual_direction_labels(own.prices[candle_index], own.prev_close[candle_index])

    def corr(pred: np.ndarray, act: np.ndarray) -> dict:
        return {
            "pearson": float(np.corrcoef(pred, act)[0, 1]) if np.std(pred) > 1e-18 else float("nan"),
            "spearman": _spearman(pred, act),
        }

    # recent-return / recent-volatility strata: computed from the actual
    # preceding candles available at each origin (strictly past information).
    recent_ret = np.log(
        own.prices[candle_index - 1, 3] / own.prices[candle_index - 6, 3]
    )
    ret_ranks = np.searchsorted(np.quantile(recent_ret, np.linspace(0, 1, 11)[1:-1]), recent_ret)
    recent_vol = np.abs(recent_ret)
    vol_ranks = np.searchsorted(np.quantile(recent_vol, np.linspace(0, 1, 11)[1:-1]), recent_vol)
    strata = {}
    for name, ranks, pred, act in (
        ("recent_return", ret_ranks, stacked["mean_cc"], stacked["actual_cc"]),
        ("recent_vol", vol_ranks, stacked["mean_cc"], stacked["actual_cc"]),
    ):
        per_decile = []
        for d in range(10):
            m = ranks == d
            per_decile.append({
                "n": int(m.sum()),
                "mean_pred": float(np.mean(pred[m])) if m.any() else float("nan"),
                "mean_actual": float(np.mean(act[m])) if m.any() else float("nan"),
                "corr": float(np.corrcoef(pred[m], act[m])[0, 1]) if m.sum() > 3 and np.std(pred[m]) > 1e-18 else float("nan"),
            })
        strata[name] = per_decile
    p_bull, p_up = stacked["p_bull"], stacked["p_up"]
    return {
        "n_targets": int(len(stacked["mean_cc"])),
        "mean_spread_std": {
            "g": float(stacked["mean_g"].std()),
            "b": float(stacked["mean_b"].std()),
            "cc": float(stacked["mean_cc"].std()),
        },
        "actual_spread_std": {
            "b": float(stacked["actual_b"].std()),
            "cc": float(stacked["actual_cc"].std()),
        },
        "predicted_sd_cc_mean": float(stacked["sd_cc"].mean()),
        "component_collapse": {
            "mean_pairwise_component_distance": float(stacked["pairwise_mean_dist"].mean()),
            "p05_pairwise": float(np.quantile(stacked["pairwise_mean_dist"], 0.05)),
            "median_component_mean_spread": float(stacked["comp_mean_std"].mean()),
        },
        "mixture_weights": {
            "mean_weight_std_across_origins": float(stacked["weight_std"].mean()),
            "note": "mean per-position norm of the K component-weight stds",
        },
        "p_bull_distribution": {
            "p05": float(np.quantile(p_bull, 0.05)), "p25": float(np.quantile(p_bull, 0.25)),
            "p50": float(np.quantile(p_bull, 0.5)), "p75": float(np.quantile(p_bull, 0.75)),
            "p95": float(np.quantile(p_bull, 0.95)), "mean": float(p_bull.mean()),
        },
        "p_up_distribution": {
            "p05": float(np.quantile(p_up, 0.05)), "p25": float(np.quantile(p_up, 0.25)),
            "p50": float(np.quantile(p_up, 0.5)), "p75": float(np.quantile(p_up, 0.75)),
            "p95": float(np.quantile(p_up, 0.95)), "mean": float(p_up.mean()),
        },
        "correlation_predicted_vs_actual": {
            "mean_g_vs_actual_g": corr(stacked["mean_g"], stacked["actual_g"]),
            "mean_b_vs_actual_b": corr(stacked["mean_b"], stacked["actual_b"]),
            "mean_cc_vs_actual_cc": corr(stacked["mean_cc"], stacked["actual_cc"]),
        },
        "strata": strata,
    }


def gradient_diagnosis(model, data, task: str, grad_batches: int, tol: float) -> dict:
    """Per-block gradient norms of NLL vs directional Brier on training batches."""
    loader = DataLoader(
        data.datasets["train"][task], batch_size=16, shuffle=False, drop_last=False, num_workers=0
    )
    norms = {"nll": [], "dir": []}
    detail = {"nll": [], "dir": []}
    for batch_id, batch in enumerate(loader):
        if batch_id >= grad_batches:
            break
        out = model.forward_task(batch, task)
        mask = batch["target_mask"].reshape(batch["target"].shape[:2])
        nll = encoded_candle_nll_values(out, batch["target"], data.normalizer_for(task))[mask].mean()
        db = directional_brier_values(out, batch["target"], data.normalizer_for(task), tol)[mask].mean()
        for name, loss in (("nll", nll), ("dir", db)):
            groups = {
                "signed_loc": out.signed_loc,
                "signed_logits": out.signed_logits,
                "signed_tril": out.signed_tril,
                "hidden_backbone": out.hidden,
            }
            entry = {}
            grads = torch.autograd.grad(loss, list(groups.values()), retain_graph=True,
                                        allow_unused=True)
            for key, grad in zip(groups, grads):
                if grad is None:
                    entry[key] = 0.0
                else:
                    entry[key] = float(grad.norm().item())
            # wick nets and full head weights
            wick_params = list(out.u_net.parameters()) + list(out.d_net.parameters())
            g_wick = torch.autograd.grad(loss, wick_params, retain_graph=True, allow_unused=True)
            entry["wick_nets"] = float(
                sum(g.norm().item() for g in g_wick if g is not None))
            head_params = list(model.task_parameters(task))
            g_head = torch.autograd.grad(loss, head_params, retain_graph=True, allow_unused=True)
            entry["task_head_weights"] = float(
                sum(g.norm().item() for g in g_head if g is not None))
            norms[name].append(entry)
            detail[name].append({"loss_value": float(loss.item()), **entry})
    def aggregate(entries):
        keys = entries[0].keys()
        return {k: float(np.mean([e[k] for e in entries])) for k in keys}
    nll_mean = aggregate(norms["nll"])
    dir_mean = aggregate(norms["dir"])
    ratios = {k: (dir_mean[k] / nll_mean[k] if nll_mean[k] > 0 else float("nan"))
              for k in nll_mean}
    return {
        "n_batches": len(norms["nll"]),
        "mean_grad_norm_nll": nll_mean,
        "mean_grad_norm_direction": dir_mean,
        "direction_over_nll_ratio": ratios,
        "per_batch": detail,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    source = Path(args.checkpoint).resolve()
    payload = torch.load(source, map_location="cpu", weights_only=False)
    config = config_from_checkpoint(
        payload, base=MultiTaskConfig(data_root="data"), data_root="data",
        out_root=str(OUT), run_name="diagnose", threads=args.threads,
        eval_samples=8, epochs=10_000, max_steps=0, log_every=1,
        checkpoint_every_steps=1, patience=10_000,
    )
    data = load_multitask_data(config)
    model = build_multitask_model(config, data.meta["temporal_dim"])
    model.load_state_dict(payload["model_state"])
    model.eval()
    result = {"checkpoint_sha256": __import__("hashlib").sha256(source.read_bytes()).hexdigest()}
    for task in ("m5", "m15"):
        result[task] = {}
        for split, ds in (("train", data.datasets["train"][task]),
                          ("val_selection", data.validation_partitions(task)["selection"])):
            loader = DataLoader(ds, batch_size=16, shuffle=False, drop_last=False, num_workers=0)
            started = time.perf_counter()
            result[task][split] = diagnose_outputs(model, data, loader, task)
            result[task][split]["runtime_seconds"] = time.perf_counter() - started
            print(f"[diagnose] {task}/{split}: n={result[task][split]['n_targets']} "
                  f"({result[task][split]['runtime_seconds']:.0f}s)", flush=True)
        result[task]["gradients"] = gradient_diagnosis(model, data, task, args.grad_batches, DIRECTIONAL_TOL)
        g = result[task]["gradients"]
        print(f"[diagnose] {task} grads: nll_loc={g['mean_grad_norm_nll']['signed_loc']:.4g} "
              f"dir_loc={g['mean_grad_norm_direction']['signed_loc']:.4g} "
              f"ratio={g['direction_over_nll_ratio']['signed_loc']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "signed_location_diagnosis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", OUT / "signed_location_diagnosis.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
