"""Execution-only helpers for time-budgeted teacher-forced continuation.

This module does not define or alter the model, likelihood, data, or optimizer.
It only makes a continuation run auditable: a time-based conservative learning
rate, finite-state checks, data/checkpoint compatibility checks, and RNG
snapshots.
"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class ContinuationSchedule:
    """Conservative time-based fine-tuning schedule.

    The schedule is expressed in active training seconds, not optimizer steps,
    because the continuation budget is a wall-time budget.  It starts at a
    small fraction of the peak, warms up briefly, and then cosine-decays to the
    floor.  The floor is the original schedule's terminal level, so the
    continuation never increases the learning rate above 20% of the original
    peak.
    """

    peak_lr: float
    floor_lr: float
    start_lr: float
    warmup_seconds: float
    budget_seconds: float

    def __post_init__(self) -> None:
        if self.budget_seconds <= 0:
            raise ValueError("budget_seconds must be positive")
        if self.warmup_seconds < 0 or self.warmup_seconds >= self.budget_seconds:
            raise ValueError("warmup_seconds must be in [0, budget_seconds)")
        if self.peak_lr <= 0 or self.floor_lr < 0 or self.start_lr <= 0:
            raise ValueError("learning rates must be positive (floor may be zero)")
        if self.floor_lr > self.peak_lr:
            raise ValueError("floor_lr cannot exceed peak_lr")
        if self.start_lr > self.peak_lr:
            raise ValueError("start_lr cannot exceed peak_lr")

    def lr_at(self, active_seconds: float) -> float:
        """Learning rate at a cumulative active-training time."""
        t = min(max(float(active_seconds), 0.0), float(self.budget_seconds))
        if self.warmup_seconds > 0 and t < self.warmup_seconds:
            frac = t / self.warmup_seconds
            return float(self.start_lr + (self.peak_lr - self.start_lr) * frac)
        span = max(1e-12, self.budget_seconds - self.warmup_seconds)
        progress = min(max((t - self.warmup_seconds) / span, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(self.floor_lr + (self.peak_lr - self.floor_lr) * cosine)

    def state(self, active_seconds: float, last_lr: float) -> dict:
        return {
            "kind": "continuation_time_cosine",
            "peak_lr": float(self.peak_lr),
            "floor_lr": float(self.floor_lr),
            "start_lr": float(self.start_lr),
            "warmup_seconds": float(self.warmup_seconds),
            "budget_seconds": float(self.budget_seconds),
            "active_seconds": float(active_seconds),
            "last_lr": float(last_lr),
        }


def validate_resume_schedule(stored: dict, schedule: ContinuationSchedule) -> float:
    """Validate a saved continuation schedule against the schedule this run builds.

    Returns the stored cumulative active-seconds so the run can continue the
    original budget instead of restarting it. Fails loudly on any mismatch so a
    resumed run cannot silently change the learning-rate path.
    """
    if not isinstance(stored, dict) or stored.get("kind") != "continuation_time_cosine":
        raise ValueError("stored continuation schedule missing or of unexpected kind")
    expected = {
        "peak_lr": schedule.peak_lr,
        "floor_lr": schedule.floor_lr,
        "start_lr": schedule.start_lr,
        "warmup_seconds": schedule.warmup_seconds,
        "budget_seconds": schedule.budget_seconds,
    }
    for key, value in expected.items():
        if not math.isclose(float(stored[key]), float(value), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"resume schedule mismatch for {key}: stored={stored[key]} expected={value}")
    active = float(stored["active_seconds"])
    if active < 0.0 or active >= float(schedule.budget_seconds):
        raise ValueError(f"resume active_seconds out of range: {active}")
    # The stored LR was sampled just before the last optimizer step, so it must
    # sit on the schedule curve within one step's worth of drift.
    if not math.isclose(float(stored["last_lr"]), schedule.lr_at(active), rel_tol=2e-3, abs_tol=1e-9):
        raise ValueError(
            f"stored last_lr {stored['last_lr']} is not on the schedule curve at "
            f"active_seconds={active} (lr_at={schedule.lr_at(active)})"
        )
    return active

def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def finite_parameter_violations(model: torch.nn.Module) -> list[str]:
    """Names of parameters/buffers containing NaN or infinity."""
    bad: list[str] = []
    for name, value in model.state_dict().items():
        if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex()):
            if not bool(torch.isfinite(value).all()):
                bad.append(name)
    return bad


def finite_optimizer_violations(optimizer: torch.optim.Optimizer) -> list[str]:
    """Keys of floating optimizer-state tensors containing NaN or infinity."""
    bad: list[str] = []
    for param_index, state in optimizer.state.items():
        for key, value in state.items():
            if not torch.is_tensor(value):
                continue
            if value.is_floating_point() or value.is_complex():
                if not bool(torch.isfinite(value).all()):
                    bad.append(f"{param_index}.{key}")
    return bad


def optimizer_step_count(optimizer: torch.optim.Optimizer) -> int:
    """Largest Adam-style step counter in the optimizer state."""
    values: list[int] = []
    for state in optimizer.state.values():
        step = state.get("step")
        if step is None:
            continue
        if torch.is_tensor(step):
            values.append(int(step.detach().cpu().max().item()))
        else:
            values.append(int(step))
    return max(values) if values else 0


def rng_snapshot() -> dict:
    """Serializable Python, NumPy, and PyTorch RNG states."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().clone(),
    }


def rng_restore(payload: dict) -> None:
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])
    torch.set_rng_state(payload["torch"])


def finite_gradient_violations(parameters) -> list[str]:
    """Names of parameter gradients containing NaN or infinity."""
    bad: list[str] = []
    for name, parameter in parameters:
        if parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            bad.append(name)
    return bad


def grad_norm(parameters) -> float:
    """L2 norm of the current gradients, without changing them."""
    total = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        total += float(parameter.grad.detach().pow(2).sum().item())
    return math.sqrt(total)


def validate_data_compatibility(data, payload: dict, atol: float = 0.0) -> dict:
    """Fail if the current data no longer matches a checkpoint's training data.

    Returns a compact audit record.  The check is intentionally strict: a
    continuation must use the same frozen boundaries, normalizers, target
    counts, validation partitions, and weekday policy as the source run.
    """
    stored = payload.get("data_meta") or {}
    checks: dict[str, object] = {}
    if not stored:
        raise ValueError("checkpoint has no data_meta")
    checks["node"] = "data_meta_present"

    stored_norm = stored.get("normalizer") or {}
    for name, normalizer in data.normalizers.items():
        if name not in stored_norm:
            raise ValueError(f"normalizer {name} missing from checkpoint")
        ref = stored_norm[name]
        mean_ok = np.allclose(normalizer.mean, ref["mean"], rtol=0.0, atol=atol)
        std_ok = np.allclose(normalizer.std, ref["std"], rtol=0.0, atol=atol)
        if not (mean_ok and std_ok):
            raise ValueError(f"normalizer mismatch for {name}")
    checks["normalizers"] = "exact_match"

    if stored.get("weekday_only") is not None and bool(stored["weekday_only"]) != bool(data.meta["weekday_only"]):
        raise ValueError("weekday_only mismatch")
    checks["weekday_only"] = True

    stored_bounds = stored.get("boundaries") or {}
    current_bounds = data.meta.get("boundaries") or {}
    for key in ("train_end", "val_end", "embargo_minutes"):
        if str(stored_bounds.get(key)) != str(current_bounds.get(key)):
            raise ValueError(f"boundary mismatch for {key}: {stored_bounds.get(key)} vs {current_bounds.get(key)}")
    checks["boundaries"] = "exact_match"

    stored_counts = stored.get("splits") or {}
    current_counts = data.counts()
    for split in ("train", "val"):
        for task in ("m5", "m15"):
            ref = (stored_counts.get(split) or {}).get(task) or {}
            cur = current_counts[split][task]
            pairs = (
                ("windows", "windows"),
                ("target_candles_in_windows", "target_candles"),
            )
            for ref_key, cur_key in pairs:
                if int(ref.get(ref_key, -1)) != int(cur[cur_key]):
                    raise ValueError(
                        f"count mismatch {split}/{task}/{ref_key}: {ref.get(ref_key)} vs {cur[cur_key]}"
                    )
    checks["counts"] = "exact_match"

    stored_parts = (stored.get("validation_partitions") or {}).get("val") or {}
    current_parts = (data.meta.get("validation_partitions") or {}).get("val") or {}
    for task in ("m5", "m15"):
        ref = stored_parts.get(task) or {}
        cur = current_parts.get(task) or {}
        for key, value in ref.items():
            if int(cur.get(key, -1)) != int(value):
                raise ValueError(f"validation partition mismatch {task}/{key}: {value} vs {cur.get(key)}")
    checks["validation_partitions"] = "exact_match"
    checks["stored_normalizer_hash"] = stored.get("normalizer_hash")
    checks["current_normalizer_hash"] = data.meta.get("normalizer_hash")
    return checks
