# Experiment Log

This log is authoritative for the current dense model. Older hierarchy/Gaussian runs are retained only as history and must not be quoted as current metrics.

## Dense primary run

- Run: artifacts/multitask_dense/runs/dense_seed7_corrected-20261130T131555Z/
- Seed 7, fresh initialization, 8 epochs, 1,320 steps, 747,896 parameters.
- Full covariance, 4 Gaussian components, batch 32 M5 / 21 M15, LR 1e-4, 300 warmup, cosine decay to 5%, CRPS weight 0.10, clip 50, eval 128 samples.
- Checkpoint selected by mean selection NLL; best checkpoint is epoch 8.

Learning curve (selection NLL, 128 samples):

| Epoch | M5 NLL | M15 NLL | Mean |
|---:|---:|---:|---:|
| 1 | 12.813 | 10.499 | 11.656 |
| 2 | 12.020 | 9.495 | 10.757 |
| 3 | 11.328 | 9.195 | 10.262 |
| 4 | 11.172 | 9.105 | 10.138 |
| 5 | 11.131 | 9.056 | 10.094 |
| 6 | 11.102 | 9.018 | 10.060 |
| 7 | 11.093 | 9.025 | 10.059 |
| 8 | 11.087 | 9.015 | 10.051 |

The curve is still improving slowly at epoch 8; there was no early stop. The best score is mean validation NLL, not sample CRPS or coverage.

## Selection metrics (raw, disjoint selection subset)

| Metric | M5 | M15 |
|---|---:|---:|
| NLL | 11.087 | 9.015 |
| MAE | 2.167 | 3.881 |
| Persistence MAE | 2.246 | 4.129 |
| AR(1) MAE | 2.177 | 3.944 |
| Exact encoded CRPS | 0.502 | 0.463 |
| Sample CRPS mean | 2.592 | 2.769 |
| Sample CRPS median | 1.069 | 1.577 |
| Coverage@50 | 0.545 | 0.522 |
| Coverage@90 | 0.909 | 0.885 |
| Joint coverage@90 | 0.721 | 0.676 |

Sample CRPS is heavy-tailed and is not used for selection. Exact encoded CRPS is the stable probabilistic score.

## Paired assessment inference (calibrated seed 7)

400 circular moving-block resamples; negative MAE difference means the model wins:

| Task | Model minus persistence | 95% CI | Model minus AR(1) | 95% CI | Energy (95% CI) | Variogram (95% CI) |
|---|---:|---|---:|---|---|---|
| M5 | -0.0718 | -0.0765, -0.0673 | -0.0108 | -0.0140, -0.0078 | 2.497 (2.348, 2.659) | 4.31e-6 (3.71e-6, 4.87e-6) |
| M15 | -0.2202 | -0.2358, -0.2064 | -0.0463 | -0.0571, -0.0364 | 4.199 (3.853, 4.534) | 1.13e-5 (8.55e-6, 1.43e-5) |

The paired intervals exclude zero on these blocks. The M5 AR(1) margin is only 0.011 price units, so this is a small statistical improvement on one assessment period, not an economic edge.

Seed 11 gives the same qualitative conclusion: M5 minus AR(1) -0.0037 (-0.0067, -0.0006); M15 minus AR(1) -0.0558 (-0.0673, -0.0447). Energy is 2.496 / 4.253; variogram 2.42e-6 / 2.08e-5.

## Calibration (fit and assess blocks disjoint)

Seed 7 factors: M5 [2.3, 0.7, 0.7, 0.9]; M15 [2.0, 0.8, 0.8, 1.0]. Mean-preserving covariance scaling; component locations fixed.

| Metric | M5 before | M5 after | M15 before | M15 after |
|---|---:|---:|---:|---:|
| NLL | 12.341 | 12.054 | 10.167 | 9.652 |
| Exact encoded CRPS | 0.517 | 0.511 | 0.447 | 0.443 |
| Coverage@50 | 0.518 | 0.517 | 0.486 | 0.494 |
| Coverage@90 | 0.849 | 0.902 | 0.851 | 0.901 |
| Joint coverage@90 | 0.515 | 0.723 | 0.535 | 0.719 |

Per-coordinate coverage@90 after calibration: M5 0.916 / 0.921 / 0.950 / 0.819; M15 0.887 / 0.917 / 0.939 / 0.859. Close coverage remains weak. The affine location-scaling variant was rejected because it degraded assessment NLL without improving coverage.

## Replication

Seed 11, same architecture/data, fresh initialization, 8 epochs:

- Selection mean NLL 9.735 (M5 10.475, M15 8.996).
- Calibrated assessment mean NLL 10.252; M5/M15 MAE 1.642 / 2.680.
- Exact encoded CRPS 0.504 / 0.444.
- Coverage@90 0.916 / 0.925; joint 0.755 / 0.787.
- Factors: M5 [2.0, 0.9, 0.7, 0.9]; M15 [2.6, 0.8, 0.8, 1.0].

Seed 11 is better, mainly on M5. The primary checkpoint was not swapped after seeing the replication; seed variance is a real limitation.

## Controlled ablations (matched 4 epochs)

| Variant | Mean NLL | M5 NLL | M15 NLL | Exact CRPS M5/M15 |
|---|---:|---:|---:|---:|
| Full covariance + CRPS | 10.138 | 11.172 | 9.105 | 0.502 / 0.465 |
| Diagonal covariance + CRPS | 10.153 | 11.107 | 9.199 | 0.505 / 0.466 |
| Full covariance, NLL only | 10.250 | 11.313 | 9.187 | 0.504 / 0.467 |

Full covariance and the CRPS term are retained by mean NLL and exact encoded CRPS. The differences are small; no large-effect claim is made.

## Gradient and probability diagnostics

- Mean raw gradient norm 5.66, max 181.72; 5/1,320 clipped (0.379%).
- Mean shared-task cosine 0.009.
- Max component weight about 0.80; entropy about 0.90-1.00; minimum weight about 0.01-0.03.
- Maximum covariance condition number about 53 on some assessment targets.
- Sample CRPS is unstable because rare far mixture components produce heavy-tailed draws; exact CRPS avoids this evaluation artifact.

## Tests

The offline suite includes 19 multitask tests plus legacy coverage: next-candle shift, no parent key, weekday filtering, causal prefix isolation, dense target coverage and duplicates, probabilities, CRPS, gradients, calibration disjointness, checkpoint config and reconstruction. Run pytest -q for the exact count.

## Deprecated history

The earlier hierarchy and overlapping-window Gaussian runs are obsolete. In particular, old NLL values around 3.9 and calibration factors around [2.3, 0.9, 0.9, 1.1] came from a different target accounting and scoring pipeline; they are not comparable to the dense numbers above. The hierarchy checkpoint conditioned M5 on a completed future M15 parent and is invalid for clean independent M5 evidence.
