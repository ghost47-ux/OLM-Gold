# OLM-Gold Final Report

## Verdict

OLM-Gold now has a genuine CPU-trained, autoregressive, probabilistic XAU/USD OHLC foundation model: real historical candles are teacher-forced inputs, the model predicts the next actual candle, gradients update one shared Transformer, and the M5/M15 heads are independent. The test split remains sealed. This is a research prototype with modest statistical skill, not a validated trading system.

## What was completed

- One OLM, one shared backbone, one optimizer, two timeframe-specific heads.
- Dense shifted next-candle training: inputs a:a+L-1 -> targets a+1:a+L; each eligible weekday target contributes once per epoch; partial blocks padded/masked.
- Dynamic joint four-coordinate mixture density over encoded OHLC, with full Cholesky covariance and positive-support wicks.
- Exact coordinate-wise Gaussian-mixture CRPS plus encoded NLL in the objective; equal 0.5/0.5 task weights; each task normalized by valid target count.
- Correct loss scaling, disjoint validation roles, NLL-based checkpoint selection, occasional gradient clipping with raw-norm diagnostics.
- Validation-only mean-preserving covariance calibration; disjoint fit and assessment blocks.
- Bootstrap CIs, paired baseline CIs, joint energy score and log-price variogram score.
- Offline test suite: 80 passed.

## Data coverage

Frozen boundaries: train ends 2026-03-18T01:45:00Z, validation ends 2026-07-22T18:45:00Z, 60-minute embargo. The test partition has not been read for metrics.

| Task | Split | Blocks | Targets | Coverage | Duplicates |
|---|---|---:|---:|---:|---:|
| M5 | train | 5,250 | 156,710 | 99.406% | 0 |
| M5 | validation | 817 | 26,112 | 100% | 0 |
| M5 | test | 816 | 26,097 | 100% | 0 |
| M15 | train | 3,430 | 52,394 | 99.408% | 0 |
| M15 | validation | 545 | 8,704 | 100% | 0 |
| M15 | test | 545 | 8,699 | 100% | 0 |

Training exclusions are only 936 M5 / 312 M15 targets with insufficient historical context. Weekend raw rows are preserved; no candle is fabricated or filled. The primary model is weekday-only and does not yet predict the weekend open.

Validation is split into disjoint chronological roles: M5 selection / calibration_fit / calibration_assess = 13,055 / 7,840 / 5,217; M15 = 4,341 / 2,624 / 1,739. Target overlap is zero.

## Primary run

Seed 7, fresh initialization, 8 epochs, 1,320 optimizer steps, 747,896 parameters. Full covariance, 4 Gaussian components, M5 batch 32, M15 batch 21, LR 1e-4 with 300 warmup steps and cosine decay to 5%, CRPS weight 0.10, gradient clip 50, 128 evaluation samples.

Selection by mean validation NLL: M5 11.087, M15 9.015, mean 10.051.

On the disjoint calibration_assess blocks, after covariance calibration:

| Metric | M5 | M15 |
|---|---:|---:|
| NLL | 12.054 | 9.652 |
| MAE | 1.635 | 2.690 |
| Persistence MAE | 1.707 | 2.910 |
| AR(1) MAE | 1.646 | 2.736 |
| Exact encoded CRPS | 0.511 | 0.443 |
| Coverage@50 | 0.517 | 0.494 |
| Coverage@90 | 0.902 | 0.901 |
| Joint coverage@90 | 0.723 | 0.719 |
| Energy score | 2.497 | 4.199 |
| Variogram score | 4.31e-6 | 1.13e-5 |

Paired moving-block bootstrap, 400 resamples, negative difference means the model has lower MAE:

| Comparison | Estimate | 95% CI |
|---|---:|---|
| M5 minus persistence | -0.0718 | -0.0765, -0.0673 |
| M5 minus AR(1) | -0.0108 | -0.0140, -0.0078 |
| M15 minus persistence | -0.2202 | -0.2358, -0.2064 |
| M15 minus AR(1) | -0.0463 | -0.0571, -0.0364 |

The intervals exclude zero on this assessment period, but the margins are small, especially M5 vs AR(1). Do not convert this into an economic-skill claim.

Calibration factors were M5 [2.3, 0.7, 0.7, 0.9] and M15 [2.0, 0.8, 0.8, 1.0], fitted on calibration_fit and assessed on calibration_assess. NLL improved from 12.341 to 12.054 and 10.167 to 9.652; exact CRPS from 0.517 to 0.511 and 0.447 to 0.443; coverage@90 from 0.849 to 0.902 and 0.851 to 0.901. Aggregate marginal coverage is repaired, but per-coordinate close coverage is still 0.819 / 0.859 and the joint 90% region is only about 0.72.

## Replication and ablations

Seed 11, same architecture/data, fresh initialization: selection mean NLL 9.735 (M5 10.475, M15 8.996); calibrated assessment mean NLL 10.252; M5/M15 MAE 1.642 / 2.680. Seed variance is real, mainly in M5. The primary seed was not swapped after seeing the replication.

Matched 4-epoch ablations: full covariance + CRPS mean NLL 10.138; diagonal 10.153; NLL-only 10.250. Full covariance and the CRPS term are retained, but the differences are small.

Gradient diagnostics: mean raw norm 5.66, max 181.72; 5/1,320 clipped (0.379%); mean shared-task cosine 0.009. Component weights still concentrate (max about 0.80) and some condition numbers reach about 53. These are open limitations.

## Honest limitations

- Joint coverage is not calibrated; only aggregate marginal coverage is around 0.90.
- Close coverage remains weak (about 0.82-0.86 at 90%).
- Point gains over AR(1), especially M5, are small.
- Sample CRPS is heavy-tailed; exact encoded CRPS is the stable primary score.
- Two seeds are not a large sweep; seed 11 is better than the predeclared primary.
- No test metric, no free-running rollout training, no M1 generation, no extra instruments, no indicators or manual SMC labels.
- No economic edge, order execution or profitability claim.

## Reproduce

See docs/TRAINING_GUIDE.md. Frozen evidence is in artifacts/multitask_dense/final_summary.json, generated by scripts/collect_final.py.

Primary checkpoint SHA256: 56A350E40E95860A9F04560FCD3DB3DE96B11FA24CBA8B1DA99A65DAAAF5D528

Replication checkpoint SHA256: 51FC22212F152D54EE1DD9E8E651E30E274DD08E82BD6E8FC904BCFE78305C9D

Test partition status: sealed.
