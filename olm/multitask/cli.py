"""CLI for the independent M5/M15 multi-task prototype."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from olm.data.credentials import AuthorizationGates

from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.evaluation import evaluate_task, fit_task_ar1
from olm.multitask.model import build_multitask_model
from olm.multitask.trainer import MultiTaskTrainer


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    d = MultiTaskConfig()
    parser.add_argument("--data-root", default=d.data_root)
    parser.add_argument("--out-root", default=d.out_root)
    parser.add_argument("--run-name", default=d.run_name)
    parser.add_argument("--source", default=d.source)
    parser.add_argument("--m5-window", type=int, default=d.m5_window)
    parser.add_argument("--m15-window", type=int, default=d.m15_window)
    parser.add_argument("--h1-context", type=int, default=d.h1_context)
    parser.add_argument("--h4-context", type=int, default=d.h4_context)
    parser.add_argument("--train-stride", type=int, default=d.train_stride)
    parser.add_argument("--val-stride", type=int, default=d.val_stride)
    parser.add_argument("--batch-size", type=int, default=d.batch_size)
    parser.add_argument("--m15-batch-size", type=int, default=d.m15_batch_size)
    parser.add_argument("--eval-batch-size", type=int, default=d.eval_batch_size)
    parser.add_argument("--epochs", type=int, default=d.epochs)
    parser.add_argument("--max-steps", type=int, default=d.max_steps)
    parser.add_argument("--d-model", type=int, default=d.d_model)
    parser.add_argument("--layers", type=int, default=d.n_layers)
    parser.add_argument("--n-heads", type=int, default=d.n_heads)
    parser.add_argument("--d-ff", type=int, default=d.d_ff)
    parser.add_argument("--dropout", type=float, default=d.dropout)
    parser.add_argument("--head-type", choices=["gaussian", "structured"], default=d.head_type)
    parser.add_argument("--family", choices=["gaussian", "student_t"], default=d.family)
    parser.add_argument("--components", type=int, default=d.n_components)
    parser.add_argument("--signed-components", type=int, default=d.signed_components)
    parser.add_argument("--wick-components", type=int, default=d.wick_components)
    parser.add_argument("--signed-init-g", type=float, default=d.signed_init_g)
    parser.add_argument("--signed-init-b", type=float, default=d.signed_init_b)
    parser.add_argument("--signed-min-scale", type=float, default=d.signed_min_scale)
    parser.add_argument("--wick-mean-init", type=float, default=d.wick_mean_init)
    parser.add_argument("--wick-min-shape", type=float, default=d.wick_min_shape)
    parser.add_argument("--wick-zero-prob-init", type=float, default=d.wick_zero_prob_init)
    parser.add_argument("--wick-ladder", action="store_true", default=d.wick_ladder)
    parser.add_argument("--min-scale", type=float, default=d.min_scale)
    parser.add_argument("--init-scale", type=float, default=d.init_scale)
    parser.add_argument("--covariance", choices=["full", "diagonal"], default=d.covariance)
    parser.add_argument("--crps-weight", type=float, default=d.crps_weight)
    parser.add_argument("--init-df", type=float, default=d.init_df)
    parser.add_argument("--lr", type=float, default=d.lr)
    parser.add_argument("--min-lr-ratio", type=float, default=d.min_lr_ratio)
    parser.add_argument("--warmup-steps", type=int, default=d.warmup_steps)
    parser.add_argument("--weight-decay", type=float, default=d.weight_decay)
    parser.add_argument("--grad-clip", type=float, default=d.grad_clip)
    parser.add_argument("--lambda-m5", type=float, default=d.lambda_m5)
    parser.add_argument("--lambda-m15", type=float, default=d.lambda_m15)
    parser.add_argument("--weekday-only", action="store_true", default=d.weekday_only)
    parser.add_argument("--all-days", action="store_false", dest="weekday_only")
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--eval-samples", type=int, default=d.eval_samples)
    parser.add_argument("--min-delta", type=float, default=d.min_delta)
    parser.add_argument("--patience", type=int, default=d.patience)
    parser.add_argument("--log-every", type=int, default=d.log_every)
    parser.add_argument("--diag-every", type=int, default=d.diag_every)
    parser.add_argument("--checkpoint-every-steps", type=int, default=d.checkpoint_every_steps)
    parser.add_argument("--threads", type=int, default=d.threads)


def _config_from_args(args) -> MultiTaskConfig:
    config = MultiTaskConfig(
        data_root=args.data_root, out_root=args.out_root, run_name=args.run_name, source=args.source,
        m5_window=args.m5_window, m15_window=args.m15_window,
        h1_context=args.h1_context, h4_context=args.h4_context,
        train_stride=args.train_stride, val_stride=args.val_stride,
        batch_size=args.batch_size, m15_batch_size=args.m15_batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs, max_steps=args.max_steps,
        d_model=args.d_model, n_layers=args.layers, n_heads=args.n_heads, d_ff=args.d_ff, dropout=args.dropout,
        head_type=args.head_type, family=args.family, n_components=args.components,
        signed_components=args.signed_components, wick_components=args.wick_components,
        signed_init_g=args.signed_init_g, signed_init_b=args.signed_init_b,
        signed_min_scale=args.signed_min_scale, wick_mean_init=args.wick_mean_init,
        wick_min_shape=args.wick_min_shape, wick_zero_prob_init=args.wick_zero_prob_init,
        wick_ladder=args.wick_ladder,
        min_scale=args.min_scale, init_scale=args.init_scale, covariance=args.covariance,
        crps_weight=args.crps_weight, init_df=args.init_df,
        lr=args.lr, min_lr_ratio=args.min_lr_ratio, warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay, grad_clip=args.grad_clip,
        lambda_m5=args.lambda_m5, lambda_m15=args.lambda_m15,
        weekday_only=args.weekday_only, seed=args.seed, eval_samples=args.eval_samples,
        min_delta=args.min_delta, patience=args.patience, log_every=args.log_every,
        diag_every=args.diag_every, checkpoint_every_steps=args.checkpoint_every_steps,
        threads=args.threads,
    )
    config.validate()
    return config


def _prepare(args) -> None:
    config = _config_from_args(args)
    data = load_multitask_data(config)
    out = Path(config.out_root) / "data_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"config": config.to_dict(), "meta": data.meta, "counts": data.counts()}
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    coverage = Path(config.out_root) / "target_coverage.json"
    coverage.parent.mkdir(parents=True, exist_ok=True)
    coverage.write_text(json.dumps({
        "splits": data.meta["splits"],
        "counts": data.counts(),
        "definition": "one loss-bearing occurrence per eligible weekday target; partial final blocks masked",
    }, indent=2, default=str), encoding="utf-8")
    print(json.dumps(data.counts(), indent=2))


def _train(args) -> None:
    config = _config_from_args(args)
    torch.set_num_threads(max(1, int(config.threads)))
    data = load_multitask_data(config)
    if not data.meta.get("synthetic"):
        AuthorizationGates.from_env().require("model_training", "model training on provider data")
    run_dir = Path(config.out_root) / "runs" / f"{config.run_name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    trainer = MultiTaskTrainer(config, data, run_dir=run_dir, device=args.device)
    summary = trainer.fit(resume_from=args.resume_from)
    print(json.dumps({"run_dir": str(run_dir), "summary": {k: summary[k] for k in ("best_score", "best_mean_nll", "epoch", "global_step", "parameters")}}, indent=2, default=str))


def _evaluate(args) -> None:
    base_config = _config_from_args(args)
    payload = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    config = config_from_checkpoint(
        payload, base_config,
        data_root=base_config.data_root, out_root=base_config.out_root,
        train_stride=base_config.train_stride, val_stride=base_config.val_stride,
        batch_size=base_config.batch_size, eval_batch_size=base_config.eval_batch_size,
        eval_samples=base_config.eval_samples, threads=base_config.threads,
    )
    data = load_multitask_data(config)
    model = build_multitask_model(config, data.meta["temporal_dim"]).to(args.device)
    model.load_state_dict(payload["model_state"])
    calibration = {}
    if getattr(args, "calibration", None):
        calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    metrics = {}
    for task in ("m5", "m15"):
        if args.partition == "all":
            dataset = data.datasets[args.split][task]
            partition_meta = None
        else:
            partitions = data.validation_partitions(task)
            dataset = partitions[args.partition]
            partition_meta = data.meta.get("validation_partitions", {}).get(args.split, {}).get(task)
        loader = DataLoader(dataset, batch_size=config.eval_batch_size, shuffle=False, num_workers=0)
        ar1 = fit_task_ar1(data, task)
        factors = None
        if calibration:
            entry = calibration.get(task, {})
            factors = entry.get("coordinate_scales") if isinstance(entry, dict) else None
            if factors is None:
                factors = (calibration.get("tasks") or {}).get(task)
            if factors is not None and len(factors) != 4:
                raise ValueError(f"calibration for {task} must have four coordinate factors")
        metrics[task] = evaluate_task(
            model, loader, data.normalizer_for(task), task, ar1,
            samples=config.eval_samples, device=args.device, seed=config.seed,
            coordinate_scales=factors,
        )
        metrics[task]["evaluation_partition"] = args.partition
        metrics[task]["partition_meta"] = partition_meta
    report = {"split": args.split, "partition": args.partition,
              "checkpoint": str(args.checkpoint), "tasks": metrics}
    out = Path(args.out) if args.out else Path(config.out_root) / f"evaluation_{args.partition}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(metrics, indent=2, default=str))


def main(argv: list[str] | None = None) -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except Exception:
        pass
    parser = argparse.ArgumentParser(prog="olm-multitask")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    _add_shared_args(prep)
    prep.set_defaults(func=_prepare)
    train = sub.add_parser("train")
    _add_shared_args(train)
    train.add_argument("--device", default="cpu")
    train.add_argument("--resume-from", default=None)
    train.set_defaults(func=_train)
    ev = sub.add_parser("evaluate")
    _add_shared_args(ev)
    ev.add_argument("--device", default="cpu")
    ev.add_argument("--split", default="val", choices=["val"])
    ev.add_argument("--partition", default="calibration_assess",
                    choices=["all", "selection", "calibration_fit", "calibration_assess"])
    ev.add_argument("--out", default=None)
    ev.add_argument("--checkpoint", required=True)
    ev.add_argument("--calibration", default=None, help="Frozen validation calibration JSON")
    ev.set_defaults(func=_evaluate)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()