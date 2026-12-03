"""Time-budgeted teacher-forced continuation of a structured OLM checkpoint.

This is an execution harness, not a new model.  It loads one existing frozen
checkpoint, restores its model/optimizer, and runs the existing independent
M5/M15 objective for a fixed amount of *active optimizer time*.  Validation,
checkpoint writes, data loading, and diagnostics are outside the active timer.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.continuation import (
    ContinuationSchedule,
    finite_gradient_violations,
    finite_optimizer_violations,
    finite_parameter_violations,
    grad_norm,
    optimizer_step_count,
    rng_restore,
    rng_snapshot,
    sha256_file,
    validate_data_compatibility,
    validate_resume_schedule,
)
from olm.multitask.data import load_multitask_data
from olm.multitask.directional_loss import masked_directional_brier
from olm.multitask.scoring import encoded_candle_nll, masked_crps
from olm.multitask.trainer import MultiTaskTrainer


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")


def peak_working_set_bytes() -> int | None:
    """Windows peak working set, or None when unavailable."""
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), ctypes.sizeof(counters)
        )
        if not ok:
            return None
        return int(counters.PeakWorkingSetSize)
    except Exception:
        return None


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def build_run_dir(args, source: Path, source_hash: str) -> Path:
    if args.run_dir:
        run_dir = Path(args.run_dir)
        if not run_dir.is_absolute():
            run_dir = Path.cwd() / run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_dir = Path(args.out_root) / "runs" / f"cont_{source.stem}_{stamp}"
        run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (run_dir / "start").mkdir(parents=True, exist_ok=True)
    start_copy = run_dir / "start" / "starting_checkpoint.pt"
    if start_copy.exists():
        if sha256_file(start_copy) != source_hash:
            raise RuntimeError("existing start snapshot does not match source checkpoint")
    else:
        shutil.copy2(source, start_copy)
        if sha256_file(start_copy) != source_hash:
            raise RuntimeError("start snapshot copy hash mismatch")
    manifest_path = run_dir / "start" / "start_manifest.json"
    if not manifest_path.exists():
        atomic_json(manifest_path, {
            "source_path": str(source),
            "source_size": int(source.stat().st_size),
            "source_sha256": source_hash,
            "copy_path": str(start_copy),
            "copy_sha256": sha256_file(start_copy),
            "copied_at": utc_now(),
            "run_dir": str(run_dir),
        })
    return run_dir


def save_checkpoint(trainer, path: Path, schedule, active_seconds: float,
                    wall_seconds: float, extra: dict) -> dict:
    payload = trainer._checkpoint_payload()
    last_lr = float(trainer.optimizer.param_groups[0]["lr"])
    # Keep the original PyTorch scheduler payload so the established resume
    # path still loads.  The continuation schedule is stored separately.
    payload["continuation_scheduler_state"] = schedule.state(active_seconds, last_lr)
    payload["rng_state"] = rng_snapshot()
    payload["continuation"] = {
        "active_seconds": float(active_seconds),
        "wall_seconds": float(wall_seconds),
        "optimizer_step_count": optimizer_step_count(trainer.optimizer),
        **extra,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    info = {
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": int(path.stat().st_size),
        "active_seconds": float(active_seconds),
        "global_step": int(trainer.global_step),
        "epoch": int(trainer.epoch),
        "optimizer_step_count": optimizer_step_count(trainer.optimizer),
        "last_lr": last_lr,
        "created_at": utc_now(),
    }
    return info


def atom_calibration(model, loader, normalizer, task: str, device: str = "cpu") -> dict:
    """Predicted hurdle atom mass vs observed exact-zero wick frequency."""
    mean = torch.as_tensor(normalizer.mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(normalizer.std, dtype=torch.float32, device=device)
    sums = {"u_pred": 0.0, "d_pred": 0.0, "n": 0, "u_zero": 0, "d_zero": 0}
    model.eval()
    with torch.no_grad():
        for batch in loader:
            mask = batch.get("target_mask")
            if mask is None:
                mask = torch.ones(batch["target"].shape[:2], dtype=torch.bool)
            mask = mask.reshape(-1).to(dtype=torch.bool)
            flat_mask = mask.to(device)
            out = model.forward_task(batch, task)
            flat = out._flattened()
            coords = batch["target"].to(device) * std + mean
            coords = coords.reshape(-1, 4)
            g, b = coords[:, 0], coords[:, 1]
            u = torch.nn.functional.softplus(coords[:, 2]) - 1e-8
            d = torch.nn.functional.softplus(coords[:, 3]) - 1e-8
            u_logits, _, _ = flat._u_params(g, b)
            d_logits, _, _ = flat._d_params(g, b, u)
            p0u = torch.softmax(u_logits, dim=-1)[:, 0]
            p0d = torch.softmax(d_logits, dim=-1)[:, 0]
            n = int(flat_mask.sum().item())
            if n == 0:
                continue
            sums["u_pred"] += float(p0u[flat_mask].sum().item())
            sums["d_pred"] += float(p0d[flat_mask].sum().item())
            sums["u_zero"] += int((u[flat_mask] <= 1e-7).sum().item())
            sums["d_zero"] += int((d[flat_mask] <= 1e-7).sum().item())
            sums["n"] += n
    model.train()
    n = max(1, sums["n"])
    return {
        "n": int(sums["n"]),
        "upper_predicted_atom": sums["u_pred"] / n,
        "upper_actual_zero_fraction": sums["u_zero"] / n,
        "lower_predicted_atom": sums["d_pred"] / n,
        "lower_actual_zero_fraction": sums["d_zero"] / n,
    }


def evaluate(trainer, run_dir: Path, kind: str, active_seconds: float, wall_seconds: float,
             validation_index: int) -> dict:
    started = time.perf_counter()
    metrics = trainer.validate()
    atoms = {
        task: atom_calibration(
            trainer.model, trainer.eval_loaders[task], trainer.data.normalizer_for(task), task, trainer.device
        )
        for task in ("m5", "m15")
    }
    trainer.model.train()
    result = {
        "kind": kind,
        "validation_index": int(validation_index),
        "created_at": utc_now(),
        "active_seconds": float(active_seconds),
        "wall_seconds": float(wall_seconds),
        "global_step": int(trainer.global_step),
        "epoch": int(trainer.epoch),
        "score": float(metrics["score"]),
        "metrics": metrics,
        "atom_calibration": atoms,
        "validation_seconds": float(time.perf_counter() - started),
    }
    atomic_json(run_dir / "validation" / f"{validation_index:03d}_{kind}.json", result)
    append_jsonl(run_dir / "validation.jsonl", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Time-budgeted teacher-forced continuation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--out-root", default="artifacts/multitask_continuation")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--budget-seconds", type=float, default=1500.0)
    parser.add_argument("--warmup-seconds", type=float, default=30.0)
    parser.add_argument("--validation-every-seconds", type=float, default=300.0)
    parser.add_argument("--eval-samples", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--smoke-steps", type=int, default=0, help="debug only: stop after N steps")
    parser.add_argument("--direction-lambda", type=float, default=0.0,
                        help="weight of the directional Brier auxiliary; 0 reproduces "
                             "the original objective exactly")
    parser.add_argument("--resume-continuation", action="store_true",
                        help="resume a saved continuation_schedule state: the checkpoint must "
                             "contain continuation_scheduler_state and rng_state, and the CLI "
                             "schedule parameters must match the stored schedule exactly")
    args = parser.parse_args()
    if args.budget_seconds <= 0:
        raise ValueError("budget-seconds must be positive")
    if args.validation_every_seconds <= 0:
        raise ValueError("validation-every-seconds must be positive")
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    torch.set_num_threads(max(1, int(args.threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    source = Path(args.checkpoint).resolve()
    source_hash = sha256_file(source)
    run_dir = build_run_dir(args, source, source_hash)
    print(f"run_dir={run_dir}", flush=True)
    print(f"source_sha256={source_hash}", flush=True)

    # weights_only=False is required: continuation checkpoints embed a local
    # RNG snapshot whose NumPy state is not in the safe-serialization allowlist.
    payload = torch.load(source, map_location="cpu", weights_only=False)
    if "model_state" not in payload or "optimizer_state" not in payload:
        raise RuntimeError("source checkpoint lacks model_state/optimizer_state")
    old_scheduler = payload.get("scheduler_state") or {}
    resume_state = None
    if args.resume_continuation:
        stored = payload.get("continuation_scheduler_state")
        if not isinstance(stored, dict) or stored.get("kind") != "continuation_time_cosine":
            raise ValueError(
                "--resume-continuation requires a checkpoint saved by this continuation "
                "harness (continuation_scheduler_state missing)"
            )
        if "rng_state" not in payload:
            raise ValueError("--resume-continuation requires a checkpoint with rng_state")
        resume_state = stored
    config = config_from_checkpoint(
        payload,
        base=MultiTaskConfig(data_root=args.data_root),
        data_root=args.data_root,
        out_root=str(Path(args.out_root)),
        run_name=run_dir.name,
        threads=int(args.threads),
        eval_samples=int(args.eval_samples),
        epochs=10_000,
        max_steps=0,
        log_every=1,
        checkpoint_every_steps=1,
        patience=10_000,
    )
    # Directional auxiliary weight (0 reproduces the original objective).
    config.direction_weight = float(args.direction_lambda)
    data = load_multitask_data(config)
    integrity = validate_data_compatibility(data, payload)
    atomic_json(run_dir / "data_integrity.json", integrity)
    print(f"data_integrity=ok counts={data.counts()}", flush=True)

    env = {
        "created_at": utc_now(),
        "git_commit": git_commit(),
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "pid": os.getpid(),
        "cpu_count": os.cpu_count(),
        "threads": int(args.threads),
        "interop_threads": int(torch.get_num_interop_threads()),
        "args": vars(args),
        "source_checkpoint": str(source),
        "source_sha256": source_hash,
        "run_dir": str(run_dir),
        "weekly_policy": "weekday_only=true; XAU/USD 24/5; weekend open not evaluated",
        "test_partition": "sealed; not read or evaluated",
    }
    atomic_json(run_dir / "environment.json", env)

    trainer = MultiTaskTrainer(config, data, run_dir, device="cpu")
    trainer.resume(str(source))
    # The original scheduler is exhausted (last_epoch=1320, LR=5e-6).  Its
    # state is recorded above but the continuation uses an explicit time-based
    # schedule.  The optimizer state is retained unchanged.
    trainer.history = []
    trainer.stale_epochs = 0
    trainer.global_step = int(payload.get("global_step", trainer.global_step))
    trainer.epoch = int(payload.get("epoch", trainer.epoch))
    start_epoch = int(trainer.epoch)
    expected_opt_steps = optimizer_step_count(trainer.optimizer)
    if expected_opt_steps <= 0:
        raise RuntimeError("optimizer state has no step counter")
    if finite_parameter_violations(trainer.model):
        raise RuntimeError("source checkpoint contains non-finite parameters")
    if finite_optimizer_violations(trainer.optimizer):
        raise RuntimeError("source checkpoint contains non-finite optimizer state")
    # Confirm that resume restored the exact model weights.
    for key, value in payload["model_state"].items():
        current = trainer.model.state_dict()[key]
        if not torch.equal(current.cpu(), value.cpu()):
            raise RuntimeError(f"model state mismatch after resume: {key}")
    print(f"resumed global_step={trainer.global_step} epoch={trainer.epoch} opt_steps={expected_opt_steps}", flush=True)
    print(f"old_scheduler={old_scheduler}", flush=True)

    peak_lr = min(float(config.lr) * 0.20, 2e-5)
    floor_lr = min(float(config.lr) * 0.05, 5e-6)
    schedule = ContinuationSchedule(
        peak_lr=peak_lr,
        floor_lr=floor_lr,
        start_lr=floor_lr,
        warmup_seconds=float(args.warmup_seconds),
        budget_seconds=float(args.budget_seconds),
    )
    # On resume the stored schedule must describe exactly the schedule this
    # invocation would build; otherwise the LR path would silently change.
    start_active_seconds = 0.0
    if resume_state is not None:
        start_active_seconds = validate_resume_schedule(resume_state, schedule)
    atomic_json(run_dir / "continuation_config.json", {
        "schedule": schedule.state(start_active_seconds, schedule.lr_at(start_active_seconds)),
        "resumed_from_active_seconds": start_active_seconds,
        "budget_seconds": float(args.budget_seconds),
        "validation_every_seconds": float(args.validation_every_seconds),
        "eval_samples": int(args.eval_samples),
        "min_delta": float(args.min_delta),
        "objective": ("0.5*M5 (encoded_candle_nll + %g*directional_brier) + 0.5*M15 (encoded_candle_nll + %g*directional_brier); crps_weight=0"
                      % (float(args.direction_lambda), float(args.direction_lambda))),
        "optimizer": "AdamW, weight_decay=%.8g, grad_clip=%.8g" % (config.weight_decay, config.grad_clip),
        "batch_sizes": {"m5": config.batch_size, "m15": config.m15_batch_size},
        "steps_per_epoch": trainer.steps_per_epoch,
        "source_global_step": trainer.global_step,
        "source_epoch": trainer.epoch,
        "source_optimizer_step_count": expected_opt_steps,
        "source_scheduler_state": old_scheduler,
        "resume": (resume_state if resume_state is not None else None),
    })

    # Baseline selection metrics, before the active timer starts.
    baseline = evaluate(trainer, run_dir, "baseline", 0.0, 0.0, 0)
    baseline_score = float(baseline["score"])
    if not math.isfinite(baseline_score):
        raise RuntimeError("non-finite baseline validation score")
    trainer.best_score = baseline_score
    best_any = {"label": "original", "score": baseline_score, "path": str(run_dir / "start" / "starting_checkpoint.pt")}
    best_cont = {"label": None, "score": float("inf"), "path": None, "active_seconds": None}
    atomic_json(run_dir / "baseline.json", baseline)
    print(f"baseline_score={baseline_score:.12f} m5={baseline['metrics']['tasks']['m5']['nll_common']:.12f} m15={baseline['metrics']['tasks']['m15']['nll_common']:.12f}", flush=True)

    # Seed only execution-side randomness; the model/optimizer are already loaded.
    # A resumed continuation restores the saved RNG states so the segment is
    # reproducible; a fresh continuation seeds deterministically from the seed.
    if resume_state is not None:
        rng_restore(payload["rng_state"])
    else:
        random.seed(config.seed + 9001)
        np.random.seed(config.seed + 9001)
        torch.manual_seed(config.seed + 9001)

    steps_path = run_dir / "steps.jsonl"
    checkpoints_path = run_dir / "checkpoints.jsonl"
    active_seconds = start_active_seconds
    wall_start = time.perf_counter()
    wall_origin = utc_now()
    data_wait_seconds = 0.0
    validation_seconds = 0.0
    checkpoint_seconds = 0.0
    total_sequences = {"m5": 0, "m15": 0}
    total_targets = {"m5": 0, "m15": 0}
    raw_norm_sum = 0.0
    raw_norm_max = 0.0
    clipped_steps = 0
    post_clip_sum = 0.0
    peak_rss = 0
    steps = 0
    epoch_index = 0
    if start_active_seconds > 0.0:
        # First validation milestone strictly after the resume point.
        next_validation = min(
            (math.floor(start_active_seconds / float(args.validation_every_seconds)) + 1)
            * float(args.validation_every_seconds),
            float(args.budget_seconds),
        )
    else:
        next_validation = min(float(args.validation_every_seconds), float(args.budget_seconds))
    iterators = None
    batches = None
    final_result = None
    failure = None

    def open_epoch():
        nonlocal epoch_index, iterators, trainer
        for task in ("m5", "m15"):
            loader = trainer.train_loaders[task]
            loader.batch_sampler.epoch = start_epoch + epoch_index
        iterators = {task: iter(trainer.train_loaders[task]) for task in ("m5", "m15")}
        trainer.epoch = start_epoch + 1 + epoch_index
        epoch_index += 1

    try:
        open_epoch()
        fetch_start = time.perf_counter()
        batches = {task: next(iterators[task]) for task in ("m5", "m15")}
        data_wait_seconds += time.perf_counter() - fetch_start
        print("first_batches_ready; active timer starts on first optimizer step", flush=True)

        while active_seconds < args.budget_seconds:
            if iterators is None:
                open_epoch()
            if batches is None:
                try:
                    fetch_start = time.perf_counter()
                    batches = {task: next(iterators[task]) for task in ("m5", "m15")}
                    data_wait_seconds += time.perf_counter() - fetch_start
                except StopIteration:
                    iterators = None
                    continue
            if args.smoke_steps and steps >= args.smoke_steps:
                break
            m5 = batches["m5"]
            m15 = batches["m15"]
            mask5 = m5["target_mask"].reshape(m5["target"].shape[:2])
            mask15 = m15["target_mask"].reshape(m15["target"].shape[:2])
            sequences = {"m5": int(m5["target"].shape[0]), "m15": int(m15["target"].shape[0])}
            targets = {"m5": int(mask5.sum().item()), "m15": int(mask15.sum().item())}
            lr = schedule.lr_at(active_seconds)
            for group in trainer.optimizer.param_groups:
                group["lr"] = lr
            trainer.model.train()
            step_start = time.perf_counter()
            trainer.optimizer.zero_grad(set_to_none=True)
            out5 = trainer.model.forward_task(m5, "m5")
            out15 = trainer.model.forward_task(m15, "m15")
            nll5 = encoded_candle_nll(out5, m5["target"], mask5, data.normalizer_for("m5"))
            nll15 = encoded_candle_nll(out15, m15["target"], mask15, data.normalizer_for("m15"))
            crps5 = masked_crps(out5, m5["target"], mask5) if config.crps_weight else None
            crps15 = masked_crps(out15, m15["target"], mask15) if config.crps_weight else None
            # Optional directional Brier auxiliary (0 disables it exactly).
            if config.direction_weight:
                dir5 = masked_directional_brier(out5, m5["target"], mask5, data.normalizer_for("m5"))
                dir15 = masked_directional_brier(out15, m15["target"], mask15, data.normalizer_for("m15"))
            else:
                dir5 = dir15 = None
            loss5 = nll5 + (config.crps_weight * crps5 if crps5 is not None else 0.0) \
                + (config.direction_weight * dir5 if dir5 is not None else 0.0)
            loss15 = nll15 + (config.crps_weight * crps15 if crps15 is not None else 0.0) \
                + (config.direction_weight * dir15 if dir15 is not None else 0.0)
            total = config.lambda_m5 * loss5 + config.lambda_m15 * loss15
            for label, value in (("loss_m5", loss5), ("loss_m15", loss15), ("loss_total", total)):
                if not bool(torch.isfinite(value)):
                    raise RuntimeError(f"non-finite {label} at step {trainer.global_step + 1}: {value.item()}")
            (config.lambda_m5 * loss5).backward()
            (config.lambda_m15 * loss15).backward()
            bad_grads = finite_gradient_violations(trainer.model.named_parameters())
            if bad_grads:
                raise RuntimeError(f"non-finite gradients before step {trainer.global_step + 1}: {bad_grads[:8]}")
            clip_value = float(config.grad_clip) if config.grad_clip > 0 else float("inf")
            pre_clip = float(torch.nn.utils.clip_grad_norm_(trainer.model.parameters(), clip_value).item())
            if not math.isfinite(pre_clip):
                raise RuntimeError(f"non-finite gradient norm at step {trainer.global_step + 1}")
            post_clip = grad_norm(trainer.model.parameters())
            clipped = bool(config.grad_clip > 0 and pre_clip > config.grad_clip)
            trainer.optimizer.step()
            step_seconds = time.perf_counter() - step_start
            active_seconds += step_seconds
            steps += 1
            trainer.global_step += 1
            raw_norm_sum += pre_clip
            raw_norm_max = max(raw_norm_max, pre_clip)
            post_clip_sum += post_clip
            clipped_steps += int(clipped)
            for task in ("m5", "m15"):
                total_sequences[task] += sequences[task]
                total_targets[task] += targets[task]
            if steps % 10 == 0 or active_seconds >= args.budget_seconds:
                if finite_parameter_violations(trainer.model):
                    raise RuntimeError("non-finite parameter after optimizer step")
                if finite_optimizer_violations(trainer.optimizer):
                    raise RuntimeError("non-finite optimizer state after optimizer step")
            peak_rss = max(peak_rss, peak_working_set_bytes() or 0)
            record = {
                "step": int(trainer.global_step),
                "continuation_step": int(steps),
                "epoch": int(trainer.epoch),
                "active_seconds": float(active_seconds),
                "wall_seconds": float(time.perf_counter() - wall_start),
                "lr": float(lr),
                "nll_m5": float(nll5.detach().cpu().item()),
                "nll_m15": float(nll15.detach().cpu().item()),
                "dir_m5": (float(dir5.detach().cpu().item()) if dir5 is not None else None),
                "dir_m15": (float(dir15.detach().cpu().item()) if dir15 is not None else None),
                "loss_m5": float(loss5.detach().cpu().item()),
                "loss_m15": float(loss15.detach().cpu().item()),
                "loss_total": float(total.detach().cpu().item()),
                "grad_norm_pre_clip": float(pre_clip),
                "grad_norm_post_clip": float(post_clip),
                "clipped": clipped,
                "step_seconds": float(step_seconds),
                "sequences": sequences,
                "targets": targets,
                "timestamp": utc_now(),
            }
            append_jsonl(steps_path, record)
            batches = None
            if steps == 1 or steps % 20 == 0:
                print(f"step={trainer.global_step} active={active_seconds:.1f}s lr={lr:.3e} total={record['loss_total']:.6f} pre={pre_clip:.3f}", flush=True)

            should_validate = active_seconds >= next_validation
            if should_validate:
                is_final = active_seconds >= args.budget_seconds
                ck_start = time.perf_counter()
                ck = save_checkpoint(
                    trainer, run_dir / "checkpoints" / f"recovery_{int(round(next_validation)):04d}s.pt",
                    schedule, active_seconds, time.perf_counter() - wall_start,
                    {"label": "recovery", "validation_due_seconds": next_validation,
                     "is_final_step": bool(is_final)},
                )
                checkpoint_seconds += time.perf_counter() - ck_start
                append_jsonl(checkpoints_path, ck)
                val = evaluate(
                    trainer, run_dir, "final" if is_final else "milestone",
                    active_seconds, time.perf_counter() - wall_start, steps,
                )
                validation_seconds += float(val["validation_seconds"])
                final_result = val
                score = float(val["score"])
                trainer.best_score = min(trainer.best_score, score)
                trainer.history.append({
                    "epoch": int(trainer.epoch),
                    "active_seconds": float(active_seconds),
                    "global_step": int(trainer.global_step),
                    "score": score,
                    "nll_common_m5": float(val["metrics"]["tasks"]["m5"]["nll_common"]),
                    "nll_common_m15": float(val["metrics"]["tasks"]["m15"]["nll_common"]),
                })
                if score < best_cont["score"] - args.min_delta:
                    timer = time.perf_counter()
                    ck_best = save_checkpoint(
                        trainer, run_dir / "checkpoints" / "best_continued.pt",
                        schedule, active_seconds, time.perf_counter() - wall_start,
                        {"label": "best_continued", "selection_score": score,
                         "validation_index": steps},
                    )
                    checkpoint_seconds += time.perf_counter() - timer
                    append_jsonl(checkpoints_path, ck_best)
                    best_cont = {"label": "best_continued", "score": score,
                                 "path": ck_best["path"], "active_seconds": active_seconds,
                                 "sha256": ck_best["sha256"]}
                if score < best_any["score"] - args.min_delta:
                    best_any = {"label": "continued", "score": score,
                                "path": str(run_dir / "checkpoints" / "best_continued.pt"),
                                "active_seconds": active_seconds}
                atomic_json(run_dir / "selection.json", {
                    "baseline_score": baseline_score,
                    "best_any": best_any,
                    "best_continued": best_cont,
                    "last_score": score,
                    "min_delta": float(args.min_delta),
                    "rule": "0.5*(M5 common NLL + M15 common NLL); lower is better",
                })
                print(f"validated step={trainer.global_step} active={active_seconds:.1f}s score={score:.12f} best_any={best_any['score']:.12f}", flush=True)
                while next_validation <= active_seconds:
                    next_validation += float(args.validation_every_seconds)
                if is_final:
                    final_result = val
                    break
            if active_seconds >= args.budget_seconds:
                # Safety path if the budget is crossed without a due milestone.
                ck_start = time.perf_counter()
                ck = save_checkpoint(
                    trainer, run_dir / "checkpoints" / "recovery_final.pt",
                    schedule, active_seconds, time.perf_counter() - wall_start,
                    {"label": "recovery", "validation_due_seconds": None, "is_final_step": True},
                )
                checkpoint_seconds += time.perf_counter() - ck_start
                append_jsonl(checkpoints_path, ck)
                final_result = evaluate(
                    trainer, run_dir, "final", active_seconds, time.perf_counter() - wall_start, steps,
                )
                validation_seconds += float(final_result["validation_seconds"])
                trainer.history.append({
                    "epoch": int(trainer.epoch),
                    "active_seconds": float(active_seconds),
                    "global_step": int(trainer.global_step),
                    "score": float(final_result["score"]),
                    "nll_common_m5": float(final_result["metrics"]["tasks"]["m5"]["nll_common"]),
                    "nll_common_m15": float(final_result["metrics"]["tasks"]["m15"]["nll_common"]),
                })
                score = float(final_result["score"])
                trainer.best_score = min(trainer.best_score, score)
                if score < best_cont["score"] - args.min_delta:
                    timer = time.perf_counter()
                    ck_best = save_checkpoint(
                        trainer, run_dir / "checkpoints" / "best_continued.pt",
                        schedule, active_seconds, time.perf_counter() - wall_start,
                        {"label": "best_continued", "selection_score": score,
                         "validation_index": steps},
                    )
                    checkpoint_seconds += time.perf_counter() - timer
                    append_jsonl(checkpoints_path, ck_best)
                    best_cont = {"label": "best_continued", "score": score,
                                 "path": ck_best["path"], "active_seconds": active_seconds,
                                 "sha256": ck_best["sha256"]}
                if score < best_any["score"] - args.min_delta:
                    best_any = {"label": "continued", "score": score,
                                "path": str(run_dir / "checkpoints" / "best_continued.pt"),
                                "active_seconds": active_seconds}
                break
    except Exception as exc:
        failure = {"error": repr(exc), "traceback": traceback.format_exc(), "at": utc_now(),
                   "active_seconds": float(active_seconds), "steps": int(steps)}
        atomic_json(run_dir / "failure.json", failure)
        if trainer is not None:
            try:
                save_checkpoint(
                    trainer, run_dir / "checkpoints" / "emergency.pt", schedule,
                    active_seconds, time.perf_counter() - wall_start,
                    {"label": "emergency", "error": repr(exc)},
                )
            except Exception:
                pass
        raise

    if final_result is None:
        # Smoke/debug runs can stop before the budget; validate the stopped state.
        final_result = evaluate(trainer, run_dir, "stopped", active_seconds, time.perf_counter() - wall_start, steps)
        trainer.history.append({"score": float(final_result["score"]), "active_seconds": active_seconds})

    final_info = save_checkpoint(
        trainer, run_dir / "checkpoints" / "final.pt", schedule, active_seconds,
        time.perf_counter() - wall_start,
        {"label": "final", "selection_score": float(final_result["score"]),
         "validation_index": steps},
    )
    append_jsonl(checkpoints_path, final_info)
    # Best overall is an exact copy of the selected artifact; no weight averaging.
    if best_any["label"] == "original":
        shutil.copy2(run_dir / "start" / "starting_checkpoint.pt", run_dir / "checkpoints" / "best_overall.pt")
    elif (run_dir / "checkpoints" / "best_continued.pt").exists():
        shutil.copy2(run_dir / "checkpoints" / "best_continued.pt", run_dir / "checkpoints" / "best_overall.pt")
    else:
        shutil.copy2(run_dir / "checkpoints" / "final.pt", run_dir / "checkpoints" / "best_overall.pt")
    best_overall_info = {
        "path": str(run_dir / "checkpoints" / "best_overall.pt"),
        "sha256": sha256_file(run_dir / "checkpoints" / "best_overall.pt"),
        "selected_from": best_any,
        "selection_rule": "mean validation common NLL; min_delta=%.12g" % args.min_delta,
    }
    rng_path = run_dir / "rng_state.pt"
    torch.save(rng_snapshot(), rng_path)
    final_hash = final_info["sha256"]
    if sha256_file(source) != source_hash or sha256_file(run_dir / "start" / "starting_checkpoint.pt") != source_hash:
        raise RuntimeError("source checkpoint changed during continuation")
    profile = {
        "steps": int(steps),
        "active_seconds": float(active_seconds),
        "wall_seconds": float(time.perf_counter() - wall_start),
        "data_wait_seconds": float(data_wait_seconds),
        "validation_seconds": float(validation_seconds),
        "checkpoint_seconds": float(checkpoint_seconds),
        "mean_step_ms": 1000.0 * active_seconds / max(1, steps),
        "mean_grad_norm_pre_clip": raw_norm_sum / max(1, steps),
        "max_grad_norm_pre_clip": raw_norm_max,
        "mean_grad_norm_post_clip": post_clip_sum / max(1, steps),
        "clipped_steps": int(clipped_steps),
        "clip_fraction": clipped_steps / max(1, steps),
        "peak_working_set_bytes": int(peak_rss),
        "total_sequences": total_sequences,
        "total_targets": total_targets,
        "final_lr": float(trainer.optimizer.param_groups[0]["lr"]),
        "final_optimizer_step_count": optimizer_step_count(trainer.optimizer),
    }
    state = {
        "run_dir": str(run_dir),
        "started_at": wall_origin,
        "ended_at": utc_now(),
        "source_checkpoint": str(source),
        "source_sha256": source_hash,
        "budget_seconds": float(args.budget_seconds),
        "profile": profile,
        "baseline": {"score": baseline_score, "path": str(run_dir / "baseline.json")},
        "best_any": best_any,
        "best_continued": best_cont,
        "best_overall": best_overall_info,
        "final": final_info,
        "final_validation": str(run_dir / "validation" / f"{steps:03d}_final.json"),
        "failure": failure,
        "rng_state_path": str(rng_path),
    }
    atomic_json(run_dir / "training_state.json", state)
    atomic_json(run_dir / "metrics.json", {
        "baseline": {
            "score": baseline_score,
            "m5_nll_common": baseline["metrics"]["tasks"]["m5"]["nll_common"],
            "m15_nll_common": baseline["metrics"]["tasks"]["m15"]["nll_common"],
            "m5_mae": baseline["metrics"]["tasks"]["m5"]["mae"],
            "m15_mae": baseline["metrics"]["tasks"]["m15"]["mae"],
            "m5_crps": baseline["metrics"]["tasks"]["m5"]["crps"],
            "m15_crps": baseline["metrics"]["tasks"]["m15"]["crps"],
            "m5_coverage_90": baseline["metrics"]["tasks"]["m5"]["coverage_90"],
            "m15_coverage_90": baseline["metrics"]["tasks"]["m15"]["coverage_90"],
            "m5_width_90": baseline["metrics"]["tasks"]["m5"]["width_90"],
            "m15_width_90": baseline["metrics"]["tasks"]["m15"]["width_90"],
        },
        "final": final_result,
        "best_continued": best_cont,
        "best_any": best_any,
    })
    print(json.dumps({
        "active_seconds": active_seconds,
        "steps": steps,
        "baseline_score": baseline_score,
        "final_score": float(final_result["score"]),
        "best_any": best_any,
        "best_continued": best_cont,
        "final_sha256": final_hash,
        "best_overall_sha256": best_overall_info["sha256"],
        "profile": profile,
    }, indent=2, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())