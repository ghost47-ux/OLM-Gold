# Audit Report

Scope: the current dense independent-head OLM, not the legacy hierarchy. All numbers below come from real XAU/USD data on the frozen splits. The test partition has not been read for model metrics.

> **Superseded evidence.** This audit predates the corrected wick Jacobian, the structured signed + hurdle-Gamma head, and the `signed_min_scale=1e-4` optimization fix. Its positive NLL values and clip-50 protocol are historical. Use `FINAL_REPORT.md` and `docs/EXPERIMENT_LOG.md` for current results.

## Verdict

The implementation now meets the structural contract: one shared causal Transformer, one optimizer, two timeframe-specific heads, dense shifted next-candle targets, teacher forcing only, disjoint validation roles, and a sealed test split. The statistical result is modest: calibrated marginal 90% coverage is about 0.90, but per-coordinate close coverage and joint coverage are weak; MAE edges over persistence/AR(1) are small.

## 1. Architecture and leakage

- One model, one shared backbone, independent M5 and M15 adapters/heads.
- No parent M15 future supplied to M5; no cross-head future conditioning; no consistency loss; no separate models.
- Causal mask test passes; target never enters the forward pass; each task loss updates its own head and the shared trunk; cross-head gradients are zero.
- Targets are exactly one candle after inputs: inputs a:a+L-1 -> targets a+1:a+L. The final block is padded/masked, never filled with invented candles.
- H1/H4 context is selected at the block's first input timestamp and frozen for the block.
- Sealed test: no evaluation, calibration or selection reads it.

## 2. Data and coverage

Frozen boundaries: train ends 2026-03-18T01:45:00Z, validation ends 2026-07-22T18:45:00Z, 60-minute embargo.

Raw rows: M5 172,304 / 36,465 / 36,465; M15 57,791 / 12,156 / 12,155. Weekday: M5 157,647 / 26,112 / 26,097; M15 52,707 / 8,704 / 8,699.

Dense audit:

| Task | Train blocks / targets | Val | Test | Duplicates | Train coverage |
|---|---|---|---|---|---|
| M5 | 5,250 / 156,710 | 817 / 26,112 | 816 / 26,097 | 0 | 99.406% |
| M15 | 3,430 / 52,394 | 545 / 8,704 | 545 / 8,699 | 0 | 99.408% |

The only training exclusions are 936 M5 / 312 M15 targets lacking enough historical context. Validation and test coverage are 100%. Weekend raw rows are preserved; the primary model does not train on them and does not fabricate a Monday bridge. Weekend-open prediction is not implemented.

Validation roles are disjoint: selection / calibration_fit / calibration_assess = M5 13,055 / 7,840 / 5,217, M15 4,341 / 2,624 / 1,739; target overlap 0.

## 3. Optimization

Primary run: seed 7, 8 epochs, 1,320 optimizer steps, 747,896 parameters, full covariance, 4 mixture components, batch 32 M5 / 21 M15, LR 1e-4 with 300 warmup and cosine decay to 5%, CRPS weight 0.10, gradient clip 50.

- Mean raw gradient norm 5.66, max 181.72.
- 5 / 1,320 steps clipped (0.379%); clipping is occasional safety, not the mechanism.
- Mean shared-task cosine 0.009; tasks are weakly coupled through the trunk.
- One optimizer updates both task paths every step. Task losses are each normalized by valid target count and combined with equal 0.5 weights.
- Checkpoint selection is mean validation NLL, not sample CRPS; this fixed the earlier epoch-1 selection failure.

## 4. Selection evidence

Primary seed, selection subset (128 samples):

| Metric | M5 | M15 |
|---|---:|---:|
| NLL | 11.087 | 9.015 |
| Predictive-mean MAE | 2.167 | 3.881 |
| Persistence MAE | 2.246 | 4.129 |
| AR(1) MAE | 2.177 | 3.944 |
| Exact encoded CRPS | 0.502 | 0.463 |
| Coverage@50 | 0.545 | 0.522 |
| Coverage@90 | 0.909 | 0.885 |
| Joint coverage@90 | 0.721 | 0.676 |

Sample CRPS on the same set is 2.592 / 2.769; it is tail-dominated and not used for selection. Exact encoded CRPS is the primary probabilistic score.

Replication seed 11, same architecture/data, fresh initialization: selection mean NLL 9.735 (M5 10.475, M15 8.996). This is better than seed 7, mainly on M5. The primary seed was not swapped after seeing it; seed variance is disclosed.

## 5. Calibration

Factors are fitted on calibration_fit only and assessed on calibration_assess only. The transform fixes component locations and scales Cholesky rows per coordinate (covariance D Sigma D). An affine location-scaling variant was rejected because it worsened held-out NLL.

Paired moving-block bootstrap on the assessment blocks (400 resamples; negative means the model has lower MAE):

| Task | Model minus persistence (95% CI) | Model minus AR(1) (95% CI) | Energy score (95% CI) | Variogram (95% CI) |
|---|---|---|---|---|
| M5 | -0.0718 (-0.0765, -0.0673) | -0.0108 (-0.0140, -0.0078) | 2.497 (2.348, 2.659) | 4.31e-6 (3.71e-6, 4.87e-6) |
| M15 | -0.2202 (-0.2358, -0.2064) | -0.0463 (-0.0571, -0.0364) | 4.199 (3.853, 4.534) | 1.13e-5 (8.55e-6, 1.43e-5) |

The paired intervals exclude zero on these blocks, but the margins are small, especially M5 vs AR(1). This is statistical evidence on one assessment period, not an economic-edge claim.

Seed 7 factors: M5 [2.3, 0.7, 0.7, 0.9]; M15 [2.0, 0.8, 0.8, 1.0].

| Metric | M5 before | M5 after | M15 before | M15 after |
|---|---:|---:|---:|---:|
| NLL | 12.341 | 12.054 | 10.167 | 9.652 |
| Exact encoded CRPS | 0.517 | 0.511 | 0.447 | 0.443 |
| Coverage@50 | 0.518 | 0.517 | 0.486 | 0.494 |
| Coverage@90 | 0.849 | 0.902 | 0.851 | 0.901 |
| Joint coverage@90 | 0.515 | 0.723 | 0.535 | 0.719 |

Per-coordinate coverage@90 after calibration: M5 open 0.916 / high 0.921 / low 0.950 / close 0.819; M15 0.887 / 0.917 / 0.939 / 0.859. Coverage@50 per coordinate: M5 0.507 / 0.544 / 0.580 / 0.435; M15 0.462 / 0.501 / 0.563 / 0.449. Aggregate coverage is repaired; the close coordinate and the joint region are not.

Seed 11 factors differ (M5 [2.0, 0.9, 0.7, 0.9], M15 [2.6, 0.8, 0.8, 1.0]); calibrated assessment mean NLL is 10.252, coverage@90 0.9156 / 0.9248. Calibration transfers imperfectly across seeds, which is reported.

## 6. Controlled comparisons

Matched 4-epoch selection comparisons, same seed/data:

| Variant | Mean NLL | M5 NLL | M15 NLL | Exact CRPS M5/M15 |
|---|---:|---:|---:|---:|
| Full covariance + CRPS | 10.138 | 11.172 | 9.105 | 0.502 / 0.465 |
| Diagonal covariance + CRPS | 10.153 | 11.107 | 9.199 | 0.505 / 0.466 |
| Full covariance, NLL only | 10.250 | 11.313 | 9.187 | 0.504 / 0.467 |

Full covariance and the CRPS term are retained by mean NLL and exact CRPS, but the margins are small. The diagonal comparison is not evidence of a large covariance effect.

## 7. What is not established

- No economic edge, trading rule, order execution or profitability claim.
- No test-set metric; the final test remains sealed.
- No claim that joint 90% regions are calibrated; their intersection is about 0.72.
- No claim that the model beats persistence/AR(1) by a large economic margin. The paired assessment intervals exclude zero, but M5 vs AR(1) is only about 0.011 price units.
- No free-running rollout training, scheduled sampling, M1 generation, extra instruments, indicators or manual SMC labels.
- No weekend-open model yet.
- Sample CRPS is heavy-tailed; exact encoded CRPS is stable but is not a price-space economic score.

## 8. Reproduce

See docs/TRAINING_GUIDE.md. Primary artifacts: artifacts/multitask_dense/runs/dense_seed7_corrected-20261130T131555Z/; replication: artifacts/multitask_dense/runs/dense_seed11_corrected-20261130T134426Z/. Calibration and assessment JSON are in each run directory.
