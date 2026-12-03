"""One optimizer training the shared backbone with independent M5/M15 losses."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from olm.multitask.evaluation import evaluate_task, fit_task_ar1
from olm.multitask.directional_loss import masked_directional_brier
from olm.multitask.model import build_multitask_model
from olm.multitask.scoring import encoded_candle_nll, masked_crps
from olm.training.scheduler import build_scheduler


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05)


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")


def _seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class BalancedBatchSampler(Sampler[list[int]]):
    """One deterministic pass split into exactly ``num_batches`` batches.

    M5 and M15 contain different numbers of dense blocks, so a fixed DataLoader
    batch size cannot produce the same number of optimizer steps without
    reusing a block.  This sampler partitions a fresh permutation of every
    block into the requested number of batches (sizes differ by at most one),
    so every eligible target contributes exactly once per epoch and both tasks
    contribute to every optimizer update.
    """

    def __init__(self, size: int, num_batches: int, seed: int) -> None:
        if size <= 0 or num_batches <= 0:
            raise ValueError("size and num_batches must be positive")
        if num_batches > size:
            raise ValueError("cannot create more batches than samples")
        self.size = int(size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        permutation = torch.randperm(self.size, generator=generator).tolist()
        base, remainder = divmod(self.size, self.num_batches)
        start = 0
        for index in range(self.num_batches):
            width = base + (1 if index < remainder else 0)
            yield permutation[start:start + width]
            start += width

    def __len__(self) -> int:
        return self.num_batches


class MultiTaskTrainer:
    def __init__(self, config, data, run_dir: Path, device: str = "cpu") -> None:
        self.config = config
        self.data = data
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # Keep every seed/run's best checkpoint; a shared directory would let a
        # later run silently overwrite an earlier experiment's weights.
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        _seed(config.seed)
        self.model = build_multitask_model(config, data.meta["temporal_dim"]).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        batch_sizes = {"m5": config.batch_size, "m15": config.m15_batch_size}
        # The larger target-volume task determines the shared optimizer-step
        # count.  Both loaders are exhausted exactly once, without dropping the
        # final partial batch or duplicating M15 to match M5.
        self.steps_per_epoch = max(
            1,
            math.ceil(len(data.datasets["train"]["m5"]) / batch_sizes["m5"]),
            math.ceil(len(data.datasets["train"]["m15"]) / batch_sizes["m15"]),
        )
        self.train_loaders = {
            task: DataLoader(
                data.datasets["train"][task],
                batch_sampler=BalancedBatchSampler(
                    len(data.datasets["train"][task]), self.steps_per_epoch,
                    config.seed + (0 if task == "m5" else 100_003),
                ),
                num_workers=0,
            )
            for task in ("m5", "m15")
        }
        # Checkpoint selection uses only the first chronological half of
        # validation.  The remaining blocks are reserved for calibration fit
        # and assessment, so those observations are never reused for selection.
        self.validation_partitions = {
            task: data.validation_partitions(task) for task in ("m5", "m15")
        }
        self.eval_loaders = {
            task: DataLoader(
                self.validation_partitions[task]["selection"],
                batch_size=config.eval_batch_size, shuffle=False,
                drop_last=False, num_workers=0,
            )
            for task in ("m5", "m15")
        }
        total = config.max_steps or (self.steps_per_epoch * config.epochs)
        self.total_steps = max(1, int(total))
        self.scheduler = build_scheduler(
            self.optimizer, self.total_steps, config.warmup_steps, config.min_lr_ratio
        )
        self.ar1 = {
            task: fit_task_ar1(data, task) for task in ("m5", "m15")
        }
        self.epoch = 0
        self.global_step = 0
        self.best_score = float("inf")
        self.best_nll = float("inf")
        self.history: list[dict] = []
        self.stale_epochs = 0
        self.grad_stats = {
            "measured_steps": 0, "clipped_steps": 0, "raw_norm_sum": 0.0,
            "raw_norm_max": 0.0, "cosine_sum": 0.0, "cosine_count": 0,
            "update_norm_sum": 0.0, "update_norm_max": 0.0, "update_count": 0,
        }

    def _checkpoint_payload(self) -> dict:
        return {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_score": self.best_score,
            "best_nll": self.best_nll,
            "history": self.history,
            "model_config": self.config.to_dict(),
            "data_meta": self.data.meta,
            "normalizers": {name: n.to_dict() for name, n in self.data.normalizers.items()},
        }

    def save_checkpoint(self, name: str) -> Path:
        path = self.checkpoint_dir / name
        tmp = path.with_suffix(".tmp")
        torch.save(self._checkpoint_payload(), tmp)
        os.replace(tmp, path)
        return path

    def resume(self, path: str | Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model_state"])
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self.scheduler.load_state_dict(payload["scheduler_state"])
        self.epoch = int(payload.get("epoch", 0))
        self.global_step = int(payload.get("global_step", 0))
        self.best_score = float(payload.get("best_score", float("inf")))
        self.best_nll = float(payload.get("best_nll", float("inf")))
        self.history = payload.get("history", [])
        print(f"resumed {path} at epoch={self.epoch} step={self.global_step}")

    def _probe_task_gradients(self, loss5: torch.Tensor, loss15: torch.Tensor) -> dict:
        shared = self.model.shared_parameters()
        g5 = torch.autograd.grad(loss5, shared, retain_graph=True, allow_unused=True)
        g15 = torch.autograd.grad(loss15, shared, retain_graph=True, allow_unused=True)
        flat5 = torch.cat([g.reshape(-1) for g in g5 if g is not None])
        flat15 = torch.cat([g.reshape(-1) for g in g15 if g is not None])
        n5 = float(flat5.norm().item())
        n15 = float(flat15.norm().item())
        cosine = float(torch.dot(flat5, flat15).item() / max(n5 * n15, 1e-12))
        head5 = torch.autograd.grad(loss5, self.model.task_parameters("m5"), retain_graph=True, allow_unused=True)
        head15 = torch.autograd.grad(loss15, self.model.task_parameters("m15"), retain_graph=True, allow_unused=True)
        head5_norm = float(torch.cat([g.reshape(-1) for g in head5 if g is not None]).norm().item())
        head15_norm = float(torch.cat([g.reshape(-1) for g in head15 if g is not None]).norm().item())
        cross5 = torch.autograd.grad(loss5, self.model.task_parameters("m15"), retain_graph=True, allow_unused=True)
        cross15 = torch.autograd.grad(loss15, self.model.task_parameters("m5"), retain_graph=True, allow_unused=True)
        cross5_norm = float(torch.cat([g.reshape(-1) for g in cross5 if g is not None]).norm().item()) if any(g is not None for g in cross5) else 0.0
        cross15_norm = float(torch.cat([g.reshape(-1) for g in cross15 if g is not None]).norm().item()) if any(g is not None for g in cross15) else 0.0
        named_shared = [(name, p) for name, p in self.model.named_parameters() if any(p is q for q in shared)]
        groups = {"candle_encoder": 0.0, "temporal_encoder": 0.0, "trunk": 0.0}
        for (name, _), g in zip(named_shared, g5):
            if g is None:
                continue
            prefix = name.split(".", 1)[0]
            if prefix in groups:
                groups[prefix] += float(g.pow(2).sum().item())
        groups = {f"shared_grad_norm_{k}": v ** 0.5 for k, v in groups.items()}
        return {
            "shared_grad_norm_m5": n5,
            "shared_grad_norm_m15": n15,
            "shared_grad_cosine": cosine,
            "m5_head_grad_norm": head5_norm,
            "m15_head_grad_norm": head15_norm,
            "m5_to_m15_head_grad_norm": cross5_norm,
            "m15_to_m5_head_grad_norm": cross15_norm,
            **groups,
        }

    def _write_status(self, **extra) -> None:
        payload = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_score": self.best_score,
            "best_nll": self.best_nll,
            "total_steps": self.total_steps,
            "updated_at": time.time(),
        }
        payload.update(extra)
        _atomic_json(self.run_dir / "status.json", payload)

    def _selection_score(self, metrics: dict) -> float:
        """Predeclared checkpoint-selection metric.

        Validation NLL is the proper likelihood objective and is stable under
        finite-sample tails.  The common-measure NLL is used here so a Gaussian
        density at an exact zero wick and a hurdle atom at the same zero are
        not compared on different dominating measures.  Sample-based CRPS and
        coverage are reported but are not used to pick the checkpoint: with 32
        draws their means can jump when one rare wick component is sampled,
        which would select an under-trained model.  Selection observations are
        disjoint from the calibration-fit and calibration-assessment blocks.
        """
        return float(0.5 * (metrics["m5"]["nll_common"] + metrics["m15"]["nll_common"]))

    def validate(self) -> dict:
        metrics = {}
        for task in ("m5", "m15"):
            metrics[task] = evaluate_task(
                self.model, self.eval_loaders[task], self.data.normalizer_for(task), task,
                self.ar1[task], samples=self.config.eval_samples, device=self.device, seed=self.config.seed + 200,
            )
        score = self._selection_score(metrics)
        mean_nll = score
        mean_nll_encoded = 0.5 * (metrics["m5"]["nll"] + metrics["m15"]["nll"])
        return {"score": score, "selection_metric": "mean_validation_common_nll",
                "mean_nll": mean_nll, "mean_nll_encoded": mean_nll_encoded, "split": "selection",
                "partition": self.data.meta.get("validation_partitions", {}).get("val"),
                "tasks": metrics}

    def fit(self, resume_from: str | None = None) -> dict:
        if resume_from:
            self.resume(resume_from)
        start_epoch = self.epoch + 1
        stop = False
        for epoch in range(start_epoch, self.config.epochs + 1):
            self.epoch = epoch
            iterators = {task: iter(loader) for task, loader in self.train_loaders.items()}
            sums = {"m5": 0.0, "m15": 0.0, "total": 0.0}
            n_steps = 0
            train_metrics = None
            for _ in range(self.steps_per_epoch):
                if self.config.max_steps and self.global_step >= self.config.max_steps:
                    stop = True
                    break
                batches = {}
                for task in ("m5", "m15"):
                    try:
                        batches[task] = next(iterators[task])
                    except StopIteration as exc:
                        # The balanced sampler yields exactly steps_per_epoch
                        # batches.  Silently restarting would duplicate targets.
                        raise RuntimeError(
                            f"{task} loader exhausted before the shared step budget"
                        ) from exc
                out5 = self.model.forward_task(batches["m5"], "m5")
                out15 = self.model.forward_task(batches["m15"], "m15")
                mask5 = batches["m5"]["target_mask"].reshape(batches["m5"]["target"].shape[:2])
                mask15 = batches["m15"]["target_mask"].reshape(batches["m15"]["target"].shape[:2])
                nll5 = encoded_candle_nll(
                    out5, batches["m5"]["target"], mask5, self.data.normalizer_for("m5")
                )
                nll15 = encoded_candle_nll(
                    out15, batches["m15"]["target"], mask15, self.data.normalizer_for("m15")
                )
                crps5 = masked_crps(out5, batches["m5"]["target"], mask5) if self.config.crps_weight else None
                crps15 = masked_crps(out15, batches["m15"]["target"], mask15) if self.config.crps_weight else None
                # Optional directional Brier auxiliary (0 disables it exactly).
                if self.config.direction_weight:
                    dir5 = masked_directional_brier(
                        out5, batches["m5"]["target"], mask5, self.data.normalizer_for("m5")
                    )
                    dir15 = masked_directional_brier(
                        out15, batches["m15"]["target"], mask15, self.data.normalizer_for("m15")
                    )
                else:
                    dir5 = dir15 = None
                loss5 = nll5 + (self.config.crps_weight * crps5 if crps5 is not None else 0.0) \
                    + (self.config.direction_weight * dir5 if dir5 is not None else 0.0)
                loss15 = nll15 + (self.config.crps_weight * crps15 if crps15 is not None else 0.0) \
                    + (self.config.direction_weight * dir15 if dir15 is not None else 0.0)
                if not torch.isfinite(loss5) or not torch.isfinite(loss15):
                    raise RuntimeError(f"non-finite task loss at step {self.global_step}: {loss5.item()} {loss15.item()}")
                total = self.config.lambda_m5 * loss5 + self.config.lambda_m15 * loss15
                diag = {}
                update_snapshot = None
                if self.global_step % self.config.diag_every == 0:
                    diag = self._probe_task_gradients(loss5, loss15)
                    # Measure the actual optimizer displacement (including
                    # AdamW decoupled decay) on diagnostic steps only.
                    update_snapshot = [p.detach().clone() for p in self.model.parameters()]
                self.optimizer.zero_grad(set_to_none=True)
                # Separate backward passes make the two task contributions
                # explicit; they accumulate into one shared parameter gradient.
                (self.config.lambda_m5 * loss5).backward()
                (self.config.lambda_m15 * loss15).backward()
                clip_value = float(self.config.grad_clip) if self.config.grad_clip > 0 else float("inf")
                pre_clip = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), clip_value).item())
                self.grad_stats["measured_steps"] += 1
                self.grad_stats["raw_norm_sum"] += pre_clip
                self.grad_stats["raw_norm_max"] = max(self.grad_stats["raw_norm_max"], pre_clip)
                if self.config.grad_clip > 0 and pre_clip > self.config.grad_clip:
                    self.grad_stats["clipped_steps"] += 1
                if diag:
                    self.grad_stats["cosine_sum"] += diag["shared_grad_cosine"]
                    self.grad_stats["cosine_count"] += 1
                self.optimizer.step()
                if update_snapshot is not None:
                    update_sq = sum(
                        float((p.detach() - old).pow(2).sum().item())
                        for p, old in zip(self.model.parameters(), update_snapshot)
                    )
                    update_norm = update_sq ** 0.5
                    diag["update_norm"] = update_norm
                    self.grad_stats["update_norm_sum"] += update_norm
                    self.grad_stats["update_norm_max"] = max(
                        self.grad_stats["update_norm_max"], update_norm
                    )
                    self.grad_stats["update_count"] += 1
                self.scheduler.step()
                self.global_step += 1
                n_steps += 1
                sums["m5"] += float(loss5.item())
                sums["m15"] += float(loss15.item())
                sums["total"] += float(total.item())
                if self.global_step % self.config.log_every == 0 or diag:
                    tril5 = out5.signed_tril if hasattr(out5, "signed_tril") else out5.scale_tril
                    tril15 = out15.signed_tril if hasattr(out15, "signed_tril") else out15.scale_tril
                    rec = {
                        "global_step": self.global_step,
                        "epoch": epoch,
                        "loss_m5": float(loss5.item()),
                        "loss_m15": float(loss15.item()),
                        "loss_total": float(total.item()),
                        "nll_m5": float(nll5.item()),
                        "nll_m15": float(nll15.item()),
                        "crps_m5": float(crps5.item()) if crps5 is not None else None,
                        "crps_m15": float(crps15.item()) if crps15 is not None else None,
                        "raw_grad_norm": pre_clip,
                        "clip_ratio": pre_clip / max(self.config.grad_clip, 1e-12) if self.config.grad_clip > 0 else 0.0,
                        "lr": float(self.optimizer.param_groups[0]["lr"]),
                        "mean_scale_m5": float(torch.diagonal(tril5, dim1=-2, dim2=-1).mean().item()),
                        "mean_scale_m15": float(torch.diagonal(tril15, dim1=-2, dim2=-1).mean().item()),
                        "df_m5": float(out5.df.mean().item()) if out5.df is not None else None,
                        "df_m15": float(out15.df.mean().item()) if out15.df is not None else None,
                    }
                    rec.update(diag)
                    _append_jsonl(self.run_dir / "batches.jsonl", rec)
                    if self.global_step % self.config.log_every == 0:
                        print(json.dumps(rec, default=str), flush=True)
                if self.global_step % self.config.checkpoint_every_steps == 0:
                    self.save_checkpoint(f"step_{self.global_step:06d}.pt")
            if n_steps:
                train_metrics = {
                    "epoch": epoch,
                    "global_step": self.global_step,
                    "steps": n_steps,
                    "loss_m5": sums["m5"] / n_steps,
                    "loss_m15": sums["m15"] / n_steps,
                    "loss_total": sums["total"] / n_steps,
                }
                _append_jsonl(self.run_dir / "train_epochs.jsonl", train_metrics)
                print(json.dumps({"train_epoch": train_metrics}, default=str), flush=True)
            val = self.validate()
            val["train"] = train_metrics
            self.history.append(val)
            _append_jsonl(self.run_dir / "validation.jsonl", val)
            print(json.dumps({"validation": {"epoch": epoch, "score": val["score"], "mean_nll": val["mean_nll"], "tasks": {k: {kk: vv for kk, vv in v.items() if kk not in ("per_coordinate",)} for k, v in val["tasks"].items()}}}, default=str), flush=True)
            improved = val["score"] < self.best_score - self.config.min_delta
            if improved:
                self.best_score = val["score"]
                self.best_nll = min(self.best_nll, val["mean_nll"])
                self.stale_epochs = 0
                self.save_checkpoint("best.pt")
                self.save_checkpoint(f"best_epoch_{epoch:02d}.pt")
            else:
                self.stale_epochs += 1
            self.save_checkpoint(f"epoch_{epoch:02d}.pt")
            self._write_status(epoch=epoch, best_score=self.best_score, best_nll=self.best_nll, stale_epochs=self.stale_epochs)
            if self.stale_epochs >= self.config.patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break
            if stop:
                break
        summary = {
            "best_score": self.best_score,
            "best_mean_nll": self.best_nll,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "parameters": self.model.parameter_count(),
            "steps_per_epoch": self.steps_per_epoch,
            "history": self.history,
            "counts": self.data.counts(),
            "validation_partitions": self.data.meta.get("validation_partitions", {}),
            "gradient_diagnostics": {
                **self.grad_stats,
                "clip_threshold": self.config.grad_clip,
                "mean_raw_norm": self.grad_stats["raw_norm_sum"] / max(1, self.grad_stats["measured_steps"]),
                "clipped_fraction": self.grad_stats["clipped_steps"] / max(1, self.grad_stats["measured_steps"]),
                "mean_shared_cosine": self.grad_stats["cosine_sum"] / max(1, self.grad_stats["cosine_count"]),
                "mean_update_norm": self.grad_stats["update_norm_sum"] / max(1, self.grad_stats["update_count"]),
                "max_update_norm": self.grad_stats["update_norm_max"],
            },
        }
        _atomic_json(self.run_dir / "summary.json", summary)
        _write_curves(self.run_dir / "learning_curves.svg", self.history)
        return summary


def _svg_polyline(points: list[tuple[float, float]], color: str, width: int, height: int) -> str:
    if not points:
        return ""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax += 1.0
    if ymax == ymin:
        ymax += 1.0
    pad = 30
    coords = " ".join(
        f"{pad + (x - xmin) / (xmax - xmin) * (width - 2 * pad):.1f},{height - pad - (y - ymin) / (ymax - ymin) * (height - 2 * pad):.1f}"
        for x, y in points
    )
    return f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{coords}"/>'


def _write_curves(path: Path, history: list[dict]) -> None:
    width, height = 860, 420
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
        return
    epochs = [h.get("train", {}).get("epoch", i + 1) if h.get("train") else i + 1 for i, h in enumerate(history)]
    series = {
        "M5 NLL": [h["tasks"]["m5"]["nll"] for h in history],
        "M15 NLL": [h["tasks"]["m15"]["nll"] for h in history],
        "M5 CRPS": [h["tasks"]["m5"]["crps"] for h in history],
        "M15 CRPS": [h["tasks"]["m15"]["crps"] for h in history],
    }
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="30" y="22" font-family="sans-serif" font-size="15">Validation: independent one-step teacher forcing</text>']
    for idx, (name, values) in enumerate(series.items()):
        parts.append(_svg_polyline(list(zip(epochs, values)), colors[idx], width, height))
        parts.append(f'<text x="40" y="{38 + idx * 16}" font-family="sans-serif" font-size="11" fill="{colors[idx]}">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")