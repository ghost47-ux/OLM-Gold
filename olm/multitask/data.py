"""Independent M5/M15 multi-task data construction (no parent-child targets)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

from olm.config import Config
from olm.data.calendar import TemporalFeatures
from olm.data.datasets import ResolutionArrays, _completed_index, _split_boundaries, prepare_resolution
from olm.data.encoding import Normalizer
from olm.data.loader import load_market_frames
from olm.multitask.config import MultiTaskConfig


@dataclass
class WindowDataset(torch.utils.data.Dataset):
    """Chronological windows for one resolution.

    A full block has W target candles and W input candles.  The model predicts
    target j from input j (the actual candle immediately before it), so the
    input/target shift is the same vectorised teacher-forcing objective used by a
    causal LM.  Dense blocks target every eligible candle once; only the final
    block of a run can be partial, and its padded positions are masked out.
    The H1/H4 prefix is frozen at the first input timestamp, which means it is
    historical for every prediction in the window (never a future M15 parent).
    """

    def __init__(self, series: dict[str, ResolutionArrays], starts: np.ndarray, window: int,
                 h1_context: int, h4_context: int, split: str, task: str,
                 target_lengths: np.ndarray | None = None) -> None:
        self.series = series
        self.starts = np.asarray(starts, dtype=np.int64)
        self.window = int(window)
        self.h1_context = int(h1_context)
        self.h4_context = int(h4_context)
        self.split = split
        self.task = task
        if target_lengths is None:
            self.target_lengths = np.full(len(self.starts), int(window), dtype=np.int64)
        else:
            self.target_lengths = np.asarray(target_lengths, dtype=np.int64)
            if self.target_lengths.shape != self.starts.shape:
                raise ValueError("target_lengths must match starts")
            if np.any(self.target_lengths < 1) or np.any(self.target_lengths > int(window)):
                raise ValueError("target lengths must be in [1, window]")

    def __len__(self) -> int:
        return int(len(self.starts))

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        # `a` is the first *input* candle.  Target j is the actual candle at
        # a + j + 1, so hidden state j predicts exactly one step ahead.
        a = int(self.starts[item])
        w = self.window
        length = int(self.target_lengths[item])
        s = a + 1
        own = self.series["own"]
        h1 = self.series["h1"]
        h4 = self.series["h4"]
        j1 = int(self.series["h1_index"][a])
        j4 = int(self.series["h4_index"][a])
        # The first `length` positions are the dense, unique target block.  A
        # trailing partial block is padded with zeros and a false loss mask; any
        # post-target input positions are never visible to the earlier causal
        # states that predict the block, and are zeroed for clarity.
        x = np.zeros((w, 4), dtype=own.coords.dtype)
        xt = np.zeros((w, own.temporal.shape[1]), dtype=own.temporal.dtype)
        avail = max(0, min(w, len(own.ts) - a))
        x[:avail] = own.coords[a:a + avail]
        xt[:avail] = own.temporal[a:a + avail]
        if length < w:
            x[length:] = 0.0
            xt[length:] = 0.0
        y = np.zeros((w, 4), dtype=own.coords.dtype)
        prices = np.zeros((w, 4), dtype=own.prices.dtype)
        prev = np.zeros((w,), dtype=own.prev_close.dtype)
        target_ts = np.zeros((w,), dtype=np.int64)
        y[:length] = own.coords[s:s + length]
        prices[:length] = own.prices[s:s + length]
        prev[:length] = own.prev_close[s:s + length]
        target_ts[:length] = own.ts[s:s + length].astype("datetime64[s]").astype(np.int64)
        mask = np.zeros((w,), dtype=bool)
        mask[:length] = True
        h1x = h1.coords[j1 - self.h1_context + 1:j1 + 1]
        h4x = h4.coords[j4 - self.h4_context + 1:j4 + 1]
        return {
            "x": torch.from_numpy(x).float(),
            "x_temporal": torch.from_numpy(xt).float(),
            "target": torch.from_numpy(y).float(),
            "target_prices": torch.from_numpy(prices).float(),
            "target_prev_close": torch.from_numpy(prev).float(),
            "target_ts": torch.from_numpy(target_ts).long(),
            "target_mask": torch.from_numpy(mask).bool(),
            "h1": torch.from_numpy(h1x.copy()).float(),
            "h1_temporal": torch.from_numpy(h1.temporal[j1 - self.h1_context + 1:j1 + 1].copy()).float(),
            "h4": torch.from_numpy(h4x.copy()).float(),
            "h4_temporal": torch.from_numpy(h4.temporal[j4 - self.h4_context + 1:j4 + 1].copy()).float(),
        }


@dataclass
class MultiTaskData:
    datasets: dict[str, dict[str, WindowDataset]]
    arrays: dict[str, ResolutionArrays]
    normalizers: dict[str, Normalizer]
    meta: dict

    def normalizer_for(self, task: str):
        if task not in ("m5", "m15"):
            raise ValueError("task must be m5 or m15")
        return self.normalizers["5min" if task == "m5" else "15min"]

    def validation_partitions(self, task: str, selection_fraction: float = 0.5,
                              calibration_fit_fraction: float = 0.6) -> dict[str, Subset]:
        """Disjoint chronological validation roles.

        The first half of validation blocks select checkpoints.  The remaining
        blocks are never used for selection and are split again into
        calibration-fit and calibration-assessment periods.  Every partition is
        a contiguous time range; no target appears in two roles.
        """
        dataset = self.datasets["val"][task]
        n = len(dataset)
        if n < 4:
            raise ValueError("validation needs at least four dense blocks")
        selection_end = min(n - 2, max(1, int(round(selection_fraction * n))))
        remaining = n - selection_end
        calibration_fit_end = selection_end + min(
            remaining - 1, max(1, int(round(calibration_fit_fraction * remaining)))
        )
        return {
            "selection": Subset(dataset, range(0, selection_end)),
            "calibration_fit": Subset(dataset, range(selection_end, calibration_fit_end)),
            "calibration_assess": Subset(dataset, range(calibration_fit_end, n)),
        }

    def counts(self) -> dict:
        return {
            split: {
                task: {
                    "windows": len(ds),
                    "target_candles": int(ds.target_lengths.sum()),
                    "loss_bearing_positions": int(ds.target_lengths.sum()),
                    "partial_blocks": int((ds.target_lengths < ds.window).sum()),
                }
                for task, ds in by_task.items()
            }
            for split, by_task in self.datasets.items()
        }


def _normalizer_hash(normalizer: Normalizer) -> str:
    return hashlib.sha256(normalizer.mean.tobytes() + normalizer.std.tobytes()).hexdigest()[:16]


def _boundaries(data_root: str, m5_ts: np.ndarray, m15_ts: np.ndarray, config: MultiTaskConfig) -> tuple[pd.Timestamp, pd.Timestamp]:
    manifest = Path(data_root) / "manifests" / "prepared_XAU_USD.json"
    if manifest.exists():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        b = payload.get("boundaries") or {}
        if b.get("train_end") and b.get("val_end"):
            return pd.Timestamp(b["train_end"]), pd.Timestamp(b["val_end"])
    # Fresh fallback only when no frozen manifest exists.  It is based on the M5
    # target universe, and the M15 split uses exactly the same wall-clock boundary.
    return _split_boundaries(m5_ts, Config(data=type("D", (), {"train_fraction": config.train_fraction, "val_fraction": config.val_fraction})()))


def _weekday(ts: np.ndarray) -> np.ndarray:
    ts = np.asarray(ts).astype("datetime64[s]")
    dow = (ts.astype("datetime64[D]").astype(np.int64) + 3) % 7
    return dow < 5


def _dense_blocks(ts: np.ndarray, h1_index: np.ndarray, h4_index: np.ndarray, window: int,
                  split_start: np.datetime64, split_end: np.datetime64, minutes: int,
                  weekday_only: bool, h1_context: int, h4_context: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Build contiguous, non-overlapping target blocks with one shared input shift.

    A block of L targets starting at target index s consumes inputs
    s-1 ... s+L-2 and targets s ... s+L-1.  Thus hidden position j predicts
    exactly the next actual candle and every target in a run appears once.  The
    final block may be shorter than window; it is padded and excluded from the
    loss by target_mask.
    """
    n = len(ts)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), {
            "raw_weekday_candles": 0, "valid_candles": 0,
            "targets_excluded_insufficient_context": 0,
            "targets_excluded_market_gaps": 0,
            "targets_excluded_chronological_boundaries": 0,
            "total_unique_supervised_targets": 0, "duplicate_targets": 0,
            "loss_bearing_positions": 0, "eligible_targets": 0,
            "percentage_of_eligible_targets_used": 0.0,
            "blocks": 0, "gap_boundaries": 0, "padded_positions": 0,
        }
    ts = np.asarray(ts).astype("datetime64[s]")
    in_split = (ts >= split_start) & (ts < split_end)
    weekday = _weekday(ts)
    valid = in_split & (weekday if weekday_only else np.ones(n, dtype=bool))
    expected = np.timedelta64(int(minutes), "m")
    # A run is a contiguous sequence of eligible targets with exactly the
    # native candle spacing.  Weekends and real gaps start a new run; no candle
    # is invented or forward-filled.
    run_starts: list[int] = []
    run_ends: list[int] = []
    i = 0
    while i < n:
        if not bool(valid[i]):
            i += 1
            continue
        start = i
        i += 1
        while i < n and bool(valid[i]) and (ts[i] - ts[i - 1]) == expected:
            i += 1
        run_starts.append(start)
        run_ends.append(i)
    starts: list[int] = []
    lengths: list[int] = []
    skipped_context = 0
    coverage = np.zeros(n, dtype=np.int8)
    for run_start, run_end in zip(run_starts, run_ends):
        # The first eligible target whose H1/H4 prefix is fully available starts
        # the run.  Earlier targets in that run are genuinely context-excluded.
        s = run_start
        while s < run_end:
            a = s - 1
            j1 = int(h1_index[a]) if a >= 0 else -1
            j4 = int(h4_index[a]) if a >= 0 else -1
            if a < 0 or j1 - h1_context + 1 < 0 or j4 - h4_context + 1 < 0:
                skipped_context += 1
                s += 1
                continue
            length = min(window, run_end - s)
            starts.append(a)
            lengths.append(length)
            coverage[s:s + length] += 1
            s += length
    duplicate_targets = int((coverage > 1).sum())
    if duplicate_targets:
        raise RuntimeError(f"dense target construction produced {duplicate_targets} duplicate targets")
    supervised = int(coverage.sum())
    eligible = int(valid.sum())
    excluded_boundary = int(((weekday & ~in_split) if weekday_only else ~in_split).sum())
    stats = {
        "raw_weekday_candles": int((weekday & in_split).sum()) if weekday_only else int(in_split.sum()),
        "valid_candles": eligible,
        "targets_excluded_insufficient_context": int(skipped_context),
        "targets_excluded_market_gaps": 0,
        "targets_excluded_chronological_boundaries": excluded_boundary,
        "total_unique_supervised_targets": supervised,
        "duplicate_targets": duplicate_targets,
        "loss_bearing_positions": supervised,
        "eligible_targets": eligible,
        "percentage_of_eligible_targets_used": (100.0 * supervised / eligible) if eligible else 0.0,
        "blocks": int(len(starts)),
        "gap_boundaries": int(len(run_starts)),
        "padded_positions": int(len(starts) * window - supervised),
    }
    return np.asarray(starts, dtype=np.int64), np.asarray(lengths, dtype=np.int64), stats


def _completed_indices(ts: np.ndarray, context: ResolutionArrays, minutes: int) -> np.ndarray:
    return _completed_index(ts, context.ts, minutes)


def load_multitask_data(task: MultiTaskConfig) -> MultiTaskData:
    config = Config()
    config.data.data_root = task.data_root
    config.data.embargo_minutes = 60
    return build_multitask_data(config, task)


def build_multitask_data(config: Config, task: MultiTaskConfig) -> MultiTaskData:
    frames, info = load_market_frames(config, source=task.source)
    temporal = TemporalFeatures(config.temporal)
    raw = {name: prepare_resolution(frames[name], temporal) for name in ("5min", "15min", "1h", "4h")}
    train_end, val_end = _boundaries(config.data.data_root, raw["5min"].ts, raw["15min"].ts, task)
    embargo = np.timedelta64(int(config.data.embargo_minutes), "m")
    train_end_np = np.datetime64(train_end.tz_convert("UTC").tz_localize(None))
    val_end_np = np.datetime64(val_end.tz_convert("UTC").tz_localize(None))
    train_start = np.datetime64("1900-01-01T00:00:00")
    val_start = train_end_np + embargo
    test_start = val_end_np + embargo
    normalizers = {}
    for name, series in raw.items():
        normalizers[name] = Normalizer.fit(series.coords[series.ts < train_end_np])
        series.coords = normalizers[name].transform(series.coords)

    datasets: dict[str, dict[str, WindowDataset]] = {"train": {}, "val": {}, "test": {}}
    meta_splits = {}
    for split, start, end in (("train", train_start, train_end_np), ("val", val_start, val_end_np), ("test", test_start, np.datetime64("2100-01-01"))):
        meta_splits[split] = {}
        for label, minutes, window, h1c, h4c in (("m5", 5, task.m5_window, task.h1_context, task.h4_context), ("m15", 15, task.m15_window, task.h1_context, task.h4_context)):
            own = raw["5min" if label == "m5" else "15min"]
            h1 = raw["1h"]
            h4 = raw["4h"]
            h1_index = _completed_indices(own.ts, h1, 60)
            h4_index = _completed_indices(own.ts, h4, 240)
            starts, lengths, stats = _dense_blocks(
                own.ts, h1_index, h4_index, window, start, end, minutes,
                task.weekday_only, h1c, h4c,
            )
            series = {"own": own, "h1": h1, "h4": h4, "h1_index": h1_index, "h4_index": h4_index}
            datasets[split][label] = WindowDataset(series, starts, window, h1c, h4c, split, label, target_lengths=lengths)
            stats.update({
                "window": int(window),
                "rows_in_split": stats["eligible_targets"],
                "windows": int(len(starts)),
                "target_candles_in_windows": int(lengths.sum()),
                "window_definition": "dense blocks: one target per eligible candle; input j predicts target j+1",
                "stride": "dense",
            })
            meta_splits[split][label] = stats
    # Record the chronological validation partition boundaries now so the
    # trainer, calibration and reports cannot silently reuse observations.
    partition_meta = {}
    for split in ("val",):
        partition_meta[split] = {}
        for label in ("m5", "m15"):
            part = datasets[split][label]
            n = len(part)
            selection_end = min(n - 2, max(1, int(round(0.5 * n))))
            remaining = n - selection_end
            calibration_fit_end = selection_end + min(
                remaining - 1, max(1, int(round(0.6 * remaining)))
            )
            lengths = part.target_lengths
            partition_meta[split][label] = {
                "selection_blocks": int(selection_end),
                "calibration_fit_blocks": int(calibration_fit_end - selection_end),
                "calibration_assess_blocks": int(n - calibration_fit_end),
                "selection_targets": int(lengths[:selection_end].sum()),
                "calibration_fit_targets": int(lengths[selection_end:calibration_fit_end].sum()),
                "calibration_assess_targets": int(lengths[calibration_fit_end:].sum()),
                "target_overlap": 0,
            }
    meta = {
        "source": info.get("source"),
        "provider": info.get("provider"),
        "synthetic": info.get("source") in ("synthetic", "synthetic-m1"),
        "boundaries": {"train_end": str(train_end), "val_end": str(val_end), "embargo_minutes": int(config.data.embargo_minutes)},
        "weekday_only": bool(task.weekday_only),
        "normalizer": {name: normalizers[name].to_dict() for name in normalizers},
        "normalizer_hash": {name: _normalizer_hash(normalizers[name]) for name in normalizers},
        "temporal_dim": int(temporal.dim),
        "splits": meta_splits,
        "validation_partitions": partition_meta,
        "config": task.to_dict(),
    }
    return MultiTaskData(datasets=datasets, arrays=raw, normalizers=normalizers, meta=meta)