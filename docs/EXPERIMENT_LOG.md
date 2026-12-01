# Experiment Log

This log is authoritative for the current dense model. Older hierarchy/Gaussian runs are retained only as history. The section **Corrected likelihood rerun (current)** supersedes the older dense metrics below; the older table is kept to document the scoring defect and is not a current result.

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

## Corrected likelihood rerun (current)

The earlier dense run applied the wick Jacobian with the wrong sign. The encoded NLL is now

```
NLL = -(log p(z) + log p_price_jacobian)
log jacobian = -sum log sigmoid(a_u, a_d) - sum log(std)
```

This changes the NLL scale and sign relative to the historical table; historical NLL values are not comparable. The corrected Gaussian reference and the structured signed + hurdle-Gamma head were trained from fresh initialization on the same splits, same 32/16 context, same dense blocks, one optimizer, equal task weights, and gradient clipping 5.0.

### Selection NLL (lower is better; frozen selection partition)

| Run | Seed | Best epoch | M5 NLL | M15 NLL | Mean NLL | Params |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian reference | 7 | 8 | -30.416 | -27.025 | -28.720 | 747,896 |
| Gaussian reference | 11 | 7 | -30.437 | -27.105 | -28.771 | 747,896 |
| Structured hurdle-Gamma | 7 | 8 | -25.653 | -24.821 | -25.237 | 809,548 |
| Structured hurdle-Gamma | 11 | 6 | -25.409 | -24.643 | -25.026 | 809,548 |

The Gaussian wins mean NLL by about 3.5 nats on both seeds; per task the seed-11 gaps are 5.71 (M5) and 2.52 (M15). The structured head wins selection MAE and price-space sample CRPS: seed 7 M5/M15 MAE 1.965/3.517 vs 2.172/3.863 for Gaussian, and CRPS 1.440/2.571 vs 1.499/2.667. This is a real trade-off, not a single-metric win. Seed 11 is the corrected primary pair; seed 7 structured used the old `signed_min_scale=1e-6` and is replication/ablation evidence for the optimization fix.

### Three-model comparison (selection, no calibration)

| Model | M5 NLL | M15 NLL | Mean NLL | M5 / M15 CRPS | M5 / M15 MAE |
|---|---:|---:|---:|---:|---:|
| Existing Gaussian, rescored with corrected likelihood | -28.075 | -25.576 | -26.825 | 1.701 / 2.902 | 2.189 / 3.950 |
| Corrected Gaussian seed 7 | **-30.416** | **-27.025** | **-28.720** | 1.499 / 2.667 | 2.172 / 3.863 |
| Structured seed 7 | -25.653 | -24.821 | -25.237 | **1.440 / 2.571** | **1.965 / 3.517** |

The old checkpoint was trained under the pre-fix objective and clip 50, then rescored with the corrected likelihood on the identical selection targets. The correction improves Gaussian mean NLL by 1.90 and improves CRPS/MAE. The old Gaussian still beats structured on NLL; structured beats both on sample CRPS and MAE. Source: `artifacts/reports/old_gauss_rescored.json`.

### Calibrated assessment and paired comparison (seed 11)

| Metric | Gaussian M5 | Structured M5 | Gaussian M15 | Structured M15 |
|---|---:|---:|---:|---:|
| NLL | **-30.811** | -25.102 | **-27.127** | -24.609 |
| Sample price CRPS | 1.0371 | **1.0274** | 2.1659 | **1.6885** |
| MAE | 1.6436 | **1.4254** | 2.6831 | **2.3604** |
| Coverage@90 | 0.9444 | 0.9246 | 0.9477 | 0.9195 |
| Joint coverage@90 | **0.8342** | 0.7836 | **0.8344** | 0.7665 |
| Width@90 | 6.809 | **5.952** | 12.242 | **9.658** |
| Energy score | 2.5082 | **2.4746** | 4.4156 | **4.1812** |
| Variogram | 1.07e-6 | **4.00e-7** | 4.72e-5 | **1.09e-6** |

Paired moving-block bootstrap, Gaussian minus structured, 400 resamples: M5 NLL -5.710 (-5.940, -5.464), CRPS +0.0097 (+0.0060, +0.0133), MAE +0.218 (+0.204, +0.234), energy +0.0337 (+0.0251, +0.0424); M15 NLL -2.518 (-2.784, -2.256), CRPS +0.477 (+0.226, +0.827), MAE +0.323 (+0.294, +0.352), energy +0.234 (+0.202, +0.266). Positive CRPS/MAE/energy means the Gaussian is worse. Seed 7 reproduces the same directions: Gaussian NLL better by 5.59/2.45, structured CRPS better by 0.0148/0.1899, MAE better by 0.220/0.317, energy better by 0.043/0.202. Gaussian joint coverage is also higher on seed 7 (0.838/0.906 vs 0.838/0.829).

Calibration factors: Gaussian seed 11 `[2.5, 1, 0.8, 0.8]` / `[2.5, 1, 1, 1]`, structured seed 11 `[1.35, 1, 0.9, 1]` / `[1.35, 1, 1, 1]`. Assess NLL improves by 0.856/0.413 (Gaussian) and 0.023/0.010 (structured). The seed-11 Gaussian joint coverage is better than structured; seed-7 structured joint coverage was better on M5 and marginally on M15. Joint calibration is not stable across seeds.

### Gradient audit

| Run | Mean raw grad | Max raw grad | Mean clip ratio | Max clip ratio | Mean update | Max update |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian seed 7 | 7.81 | 81.74 | 1.56 | 16.35 | - | - |
| Gaussian seed 11 | 6.58 | 25.60 | 1.32 | 5.12 | 0.010 | 0.024 |
| Structured seed 7, floor 1e-6 | 30.23 | 96.13 | 6.05 | 19.23 | - | - |
| Structured seed 11, floor 1e-4 | 4.41 | 9.03 | 0.88 | 1.81 | 0.012 | 0.034 |

The old structured spikes came from the signed-GMM Cholesky output, not the Gamma wick head. Raising `signed_min_scale` from 1e-6 to 1e-4 reduced the max raw gradient from about 96 to 9 and the max clip ratio from 19.2 to 1.8. This is a large improvement, not a complete cure: clipping remains active and is still needed. The wick floor alone did not fix it.

### Context and component screens (single 165-step pass unless stated)

| Screen | Selection mean NLL |
|---|---:|
| Context 16/8, one pass (300 steps) | -27.791 |
| Context 16/8, fixed 165 steps | -27.373 |
| Context 32/16, one pass (165 steps) | -27.050 |
| Context 64/32, one pass (92 steps) | -26.571 |
| Context 64/32, fixed 165 steps | -27.506 |
| Gaussian K=1 | -26.123 |
| Gaussian K=2 | -26.866 |
| Gaussian K=4 | -27.085 |
| Structured wick K=2 | -24.430 |
| Structured wick K=4 | -24.373 |

Context 64/32 wins only when it is allowed 1.8 passes over the data; at equal target exposure (one pass) 32/16 beats it. There is no clean evidence for retaining a longer context, so 32/16 is kept. Four signed components are retained. The wick component difference is negligible; two is kept as the cheaper model.

### Likelihood and sample-tail diagnosis

The Gaussian reference has a severe sampled-wick pathology even though its NLL is better. At 256 samples on seed 11, Gaussian M5/M15 sampled upper-wick maxima were 2.331/9.472 in log units (actual 0.00692/0.00613), and sampled high-low ranges averaged 336.9/108,014 price units (actual 3.98/7.31) with maxima 38,419/53,298,810. The structured maxima were 0.00635/0.01186. The "range means 19.1/34.4" recorded in this old paragraph were the mean of each context's **maximum over draws**, not the generated-range mean; that statistic is retained only as `sample_range_max_over_draws_per_context` and is **not** a range calibration result. The corrected final structured range means are 4.14 / 7.58 USD against actual 3.98 / 7.31 USD at 256 draws (see `FINAL_REPORT.md`). NLL alone cannot distinguish these behaviours, so wick tails and sample CRPS are reported alongside it.

The exact encoded CRPS values are not comparable across heads: the Gaussian score is in transformed candle coordinates while the structured score is in raw positive-wick coordinates. Price-space sample CRPS is the comparable score and is reported separately.

### Superseded history

The older dense table (NLL around 11, positive) is retained only to show the pre-fix scoring defect. Its calibration, coverage and bootstrap numbers are not current evidence. The old hierarchy runs below are also obsolete.

## Corrected likelihood rerun — final three-seed structured evaluation (2026-12-01)

This section supersedes all earlier dense numbers. The price Jacobian now adds `log O + log H + log L + log C` (plus Gaussian softplus/std terms), the common-measure positive wick density is no longer multiplied by an extra `(1-event)` factor, and checkpoint selection uses the mean **common** NLL. See `FINAL_REPORT.md` for the authoritative write-up.

### Corrected capacity screen (one epoch, seed 17, full selection partitions)

| signed | wick | M5 common | M15 common | mean |
|---:|---:|---:|---:|---:|
| 2 | 2 | -24.8595 | -24.0933 | -24.4764 |
| 2 | 4 | -24.9226 | -23.9603 | -24.4415 |
| 4 | 2 | -24.8811 | -24.0195 | -24.4503 |
| **4** | **4** | **-24.9166** | **-24.1209** | **-24.5188** |
| 8 | 2 | -24.7503 | -23.8131 | -24.2817 |
| 8 | 4 | -24.7695 | -23.9795 | -24.3745 |

4/4 with the wick-mean ladder is the best mean capacity at this budget; 8 signed components overfit/under-train. The screen is not the final comparison because every screen run is one epoch.

### Final runs

Three fresh structured seeds (17, 7, 11), 4 signed + 4 wick components, `--wick-ladder`, CRPS weight 0, clip 5.0, 8 epochs / 1,320 steps each:

| seed | run | selected epoch | selection common NLL |
|---|---|---:|---:|
| 17 | `final_s4w4_seed17-20261201T145910Z` | 8 | -25.0369 |
| 7 | `final_s4w4_seed7-20261201T145910Z` | 8 | -25.0614 |
| 11 | `final_s4w4_seed11-20261201T145911Z` | 8 | -25.0462 |

Gaussian reference selection score: -25.0337. Structured is 0.0145 nats worse on selection, a tie for practical purposes.

### Held-out assessment (calibration_assess; never used for selection)

Structured three-seed mean vs Gaussian reference:

| metric | M5 structured | M5 Gaussian | M15 structured | M15 Gaussian |
|---|---:|---:|---:|---:|
| common NLL | **-25.0832** | -24.4750 | **-24.6166** | -23.9398 |
| MAE | **1.4247** | 1.6436 | **2.3575** | 2.6831 |
| CRPS mean | **1.0557** | 1.1597 | **1.7355** | 9.0728 |
| CRPS median | **0.6642** | 0.7629 | **1.0869** | 1.2298 |
| coverage@90 | **0.860** | 0.826 | **0.859** | 0.837 |
| width@90 | **5.74** | 8.96 | **9.42** | 15.08 |
| energy | **2.4689** | 2.5712 | **4.1787** | 4.3424 |
| variogram | **4.1e-7** | 4.25e-5 | **1.1e-6** | 2.95e-4 |

The structured head wins every held-out mean proper score while using narrower intervals. The Gaussian's assessment common NLL is much worse than its selection score, so the selection-partition tie does not transfer.

### Tails and range

- At 256 draws all targets: structured M5 range 4.1397 vs actual 3.9815; M15 7.5834 vs 7.3073. The old "19.1/34.4" structured means were the maximum-over-draws statistic and are withdrawn.
- At 4,096 draws (64 stratified windows): M5 4.014 vs 3.930; M15 7.449 vs 7.102.
- At 16,384 draws (32 stratified windows): M5 4.055 vs 3.792; M15 7.363 vs 7.142.
- Stratified M15 high-volatility ranges are ~9% too wide; M5 strata are ~4% too wide. Aggregate range is not oversized by 19/34 USD.
- M5 p999/max are under-covered (sampled p999 26.4 vs actual 36.8 at 256); M15 p999 47.1 vs 57.1. The failure is under-covered rare extremes, not inflated ordinary ranges.
- Exact-zero atom is overpredicted: M5 upper/lower 0.180/0.194 vs actual 0.144/0.151; M15 0.101/0.117 vs 0.081/0.085 at 256 draws.
- Gaussian tails are pathological: M15 256-draw range mean 625.9, p99 318.9, maximum 130,206,517; M5 mean 13.67, p99 102.2, maximum 319,262. This is why Gaussian CRPS mean is not a usable risk summary even when its NLL is competitive.

### Wick family and epsilon

Positive-wick residual shape fitted on selection and evaluated on assessment: Gamma vs unit-mean Weibull is a tie. Gamma wins M5 lower, M15 upper and M15 lower by 0.0002–0.0034 nats; Weibull wins M5 upper by 0.0123. Residual means are 1.02–1.20. No trained Weibull head was substituted.

Epsilon sensitivity is flat from 1e-8 to 1e-7 and degrades at 1e-5/1e-4 for both heads; the declared 1e-7 is not a knife-edge. Full table in `artifacts/reports/eps_seed17.json` and `eps_gauss.json`.

### Optimization

True clipped fraction is 30.1–34.4% of logged structured steps (clip 5.0), mean raw gradient 4.4–4.8, maximum 13.4–31.6. The Gaussian reference clips 78.3% of logged steps. Clip 5.0 was preserved for every final seed. M5/M15 shared-gradient cosine is near zero (0.01–0.04), so the two heads are not redundant, but this is a diagnostic rather than proof of optimal transfer.

### Caveats

No test-set claim; no free-running rollout; weekends absent and weekend-open prediction deferred; atom overprediction; rare extreme tails under-covered; M15 high-volatility width ~9% high; joint 90% coverage ~0.60; calibration not applied to the reported numbers; Gaussian reference is one seed. See `FINAL_REPORT.md` §9 for the complete list.
