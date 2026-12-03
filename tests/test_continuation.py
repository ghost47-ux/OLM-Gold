"""Unit tests for continuation execution helpers."""
from __future__ import annotations

import math
import random

import numpy as np
import pytest
import torch

from olm.multitask.continuation import (
    ContinuationSchedule,
    finite_gradient_violations,
    finite_optimizer_violations,
    finite_parameter_violations,
    grad_norm,
    optimizer_step_count,
    rng_restore,
    rng_snapshot,
    validate_resume_schedule,
)


def test_continuation_schedule_warms_up_then_decays_to_floor():
    schedule = ContinuationSchedule(
        peak_lr=2e-5, floor_lr=5e-6, start_lr=5e-6,
        warmup_seconds=30.0, budget_seconds=1500.0,
    )
    assert schedule.lr_at(0.0) == pytest.approx(5e-6)
    assert schedule.lr_at(15.0) == pytest.approx(1.25e-5)
    assert schedule.lr_at(30.0) == pytest.approx(2e-5)
    assert schedule.lr_at(1500.0) == pytest.approx(5e-6)
    values = [schedule.lr_at(t) for t in range(30, 1501, 30)]
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert all(5e-6 <= value <= 2e-5 for value in values)


def test_continuation_schedule_validates_bounds():
    with pytest.raises(ValueError):
        ContinuationSchedule(2e-5, 5e-6, 5e-6, 0.0, 0.0)
    with pytest.raises(ValueError):
        ContinuationSchedule(2e-5, 5e-6, 5e-6, 30.0, 30.0)
    with pytest.raises(ValueError):
        ContinuationSchedule(5e-6, 2e-5, 5e-6, 30.0, 1500.0)


def test_validate_resume_schedule_accepts_on_curve_state():
    schedule = ContinuationSchedule(
        peak_lr=2e-5, floor_lr=5e-6, start_lr=5e-6,
        warmup_seconds=30.0, budget_seconds=1500.0,
    )
    stored = schedule.state(600.298, schedule.lr_at(600.298 - 0.3))
    active = validate_resume_schedule(stored, schedule)
    assert active == pytest.approx(600.298)

def test_validate_resume_schedule_rejects_mismatch():
    schedule = ContinuationSchedule(
        peak_lr=2e-5, floor_lr=5e-6, start_lr=5e-6,
        warmup_seconds=30.0, budget_seconds=1500.0,
    )
    stored = schedule.state(600.0, schedule.lr_at(600.0))
    with pytest.raises(ValueError):
        validate_resume_schedule(stored, ContinuationSchedule(
            peak_lr=2e-5, floor_lr=5e-6, start_lr=5e-6,
            warmup_seconds=30.0, budget_seconds=900.0,
        ))
    bad_lr = dict(stored, last_lr=float(stored["last_lr"]) * 1.1)
    with pytest.raises(ValueError):
        validate_resume_schedule(bad_lr, schedule)
    bad_active = dict(stored, active_seconds=float(schedule.budget_seconds))
    with pytest.raises(ValueError):
        validate_resume_schedule(bad_active, schedule)
    bad_kind = dict(stored, kind="other")
    with pytest.raises(ValueError):
        validate_resume_schedule(bad_kind, schedule)
    with pytest.raises(ValueError):
        validate_resume_schedule(None, schedule)

def test_finite_checks_and_grad_norm():
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    assert finite_parameter_violations(model) == []
    assert finite_optimizer_violations(optimizer) == []
    with torch.no_grad():
        model.weight[0, 0] = float("nan")
    assert finite_parameter_violations(model)
    with torch.no_grad():
        model.weight[0, 0] = 1.0
    model(torch.ones(1, 2)).sum().backward()
    assert grad_norm(model.parameters()) == pytest.approx(math.sqrt(2.0), rel=1e-5)
    assert finite_gradient_violations(model.named_parameters()) == []
    with torch.no_grad():
        model.weight.grad[0, 0] = float("inf")
    assert finite_gradient_violations(model.named_parameters()) == ["weight"]


def test_optimizer_step_count_and_nonfinite_state():
    model = torch.nn.Linear(1, 1, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model(torch.ones(1, 1)).sum().backward()
    optimizer.step()
    assert optimizer_step_count(optimizer) == 1
    first = next(iter(optimizer.state.values()))
    first["exp_avg"].fill_(float("nan"))
    assert finite_optimizer_violations(optimizer)


def test_rng_snapshot_roundtrip_restores_all_three_generators():
    torch_state = torch.get_rng_state().clone()
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        random.seed(11)
        np.random.seed(11)
        torch.manual_seed(11)
        snapshot = rng_snapshot()
        expected = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        random.seed(99)
        np.random.seed(99)
        torch.manual_seed(99)
        rng_restore(snapshot)
        got = (random.random(), float(np.random.rand()), float(torch.rand(1)))
        assert got[0] == pytest.approx(expected[0])
        assert got[1] == pytest.approx(expected[1])
        assert got[2] == pytest.approx(expected[2])
    finally:
        torch.set_rng_state(torch_state)
        random.setstate(py_state)
        np.random.set_state(np_state)