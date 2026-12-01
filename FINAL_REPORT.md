# OLM-Gold: corrected probabilistic model report

## Verdict

The learning system and the probabilistic architecture were corrected in source and retrained from fresh initialization. Two models were carried through the same frozen split, context, optimizer, epoch budget and evaluation protocol:

- a **Gaussian reference** with a full-covariance 4-D mixture over encoded `(g, b, a_u, a_d)`;
- the required **structured head** with `p(g,b,u,d|h) = p(g,b|h) p(u|g,b,h) p(d|g,b,u,h)`, a full-covariance bivariate Gaussian mixture for signed `(g,b)` and conditional hurdle-Gamma mixtures for positive raw `u,d`.

Both are one shared causal Transformer with two timeframe heads, one AdamW optimizer, equal 0.5/0.5 task weights and no parent-child dependency. The test partition remains sealed.

**The result is a genuine trade-off, not a clean win.** The Gaussian reference has the better likelihood (NLL) and is the checkpoint selected by the pre-registered NLL rule. The structured model has better sample price CRPS, MAE, energy score, variogram score and far safer sampled wick tails on both seeds; it loses about 5.7/2.5 nats of NLL on M5/M15. I did not hide the NLL regression or silently swap the selection rule.

## What was wrong and what changed

1. **Wrong encoded wick Jacobian.** The old Gaussian NLL used the price-space sign. For `a = inv_softplus(u + eps)`, the encoded correction is `-log sigmoid(a)`, not `+log sigmoid(a)`. The corrected NLL is `-(log p(z) + log jacobian)` with `log jacobian = -sum log sigmoid(a_u,a_d) - sum log(std)`. Historical positive NLL values are not comparable.
2. **Unstable signed covariance.** Structured gradient spikes were traced to the signed-GMM Cholesky output, not the Gamma wick head. Raising `signed_min_scale` from `1e-6` to `1e-4` lowered the raw gradient maximum from about 96 to 9 and the clip maximum from 19.2 to 1.8. This is a large improvement but **not a complete cure**; clipping is still active.
3. **Wrong support.** A Gaussian on inverse-softplus wicks is a density on the transform, not on non-negative wicks, and its samples produced absurd tails. The structured head models raw `u,d >= 0` with an exact-zero hurdle and Gamma components and needs no softplus Jacobian.
4. **Wrong structured calibration.** The old structured calibration divided the Gamma rate by `s` and divided the density at untransformed targets, changing the mean. Calibration is now mean-preserving: signed Cholesky rows are scaled and locations are unchanged; wick shape is divided by `s^2` and the rate is recomputed from the unchanged mean. No log-Jacobian is applied.
5. **Deterministic balanced batching.** Each M5/M15 batch is drawn from a fresh epoch permutation with sizes differing by at most one; M15 is not duplicated to match M5 steps.

## Data and protocol

Frozen boundaries are unchanged: train ends `2026-03-18T01:45:00Z`, validation ends `2026-07-22T18:45:00Z`, 60-minute embargo. Weekday-only training; no weekend fill. Validation is split chronologically into disjoint `selection`, `calibration_fit` and `calibration_assess`: M5 13,055 / 7,840 / 5,217 targets; M15 4,341 / 2,624 / 1,739. Target overlap is zero.

Primary corrected pair: seed 11, fresh initialization, 8 epochs, 1,320 optimizer steps, context 32 M5 / 16 M15, batch 32/16, LR `1e-4`, 300 warmup steps, cosine decay to 5%, gradient clip **5.0**, evaluation 256 samples. The Gaussian has 747,896 parameters; the structured head has 809,548. The structured seed-11 best checkpoint is epoch 6 (990 steps); epochs 7-8 did not improve selection NLL after a run interruption and clean resume. Seed 7 is the replication pair.

## Three-model comparison on identical selection observations

The pre-correction Gaussian checkpoint was rescored with the corrected likelihood on the same 26,112 M5 + 8,704 M15 selection targets, 256 samples, no post-hoc calibration. This isolates what the correction changed; the old checkpoint was trained under the old objective and clip-50 protocol.

| Model | M5 NLL | M15 NLL | Mean NLL | M5 / M15 CRPS | M5 / M15 MAE |
|---|---:|---:|---:|---:|---:|
| Existing Gaussian, rescored | -28.075 | -25.576 | -26.825 | 1.701 / 2.902 | 2.189 / 3.950 |
| Corrected Gaussian, seed 7 | **-30.416** | **-27.025** | **-28.720** | 1.499 / 2.667 | 2.172 / 3.863 |
| Structured, seed 7 | -25.653 | -24.821 | -25.237 | **1.440 / 2.571** | **1.965 / 3.517** |

The correction improves the Gaussian mean NLL by **1.90 nats** and improves both CRPS and MAE. The old checkpoint still beats the structured model on NLL; the structured model beats both Gaussians on sample CRPS and MAE. This is the requested three-way comparison, and it shows that the likelihood correction did not merely rescore the old model: the corrected training also produced a materially better density.

## Selection NLL (selection partition, lower is better)

| Model | Seed | Epoch | M5 NLL | M15 NLL | Mean |
|---|---:|---:|---:|---:|---:|
| Gaussian reference | 11 | 7 | -30.437 | -27.105 | **-28.771** |
| Structured hurdle-Gamma | 11 | 6 | -25.409 | -24.643 | -25.026 |
| Gaussian reference | 7 | 8 | -30.416 | -27.025 | -28.720 |
| Structured hurdle-Gamma | 7 | 8 | -25.653 | -24.821 | -25.237 |

The NLL ranking is stable across seeds. The Gaussian wins the equal-weight mean by about 3.5 nats on both pairs; per task the seed-11 gaps are 5.71 nats on M5 and 2.52 on M15, which average to 3.74 because the two tasks have equal weight.

## Calibrated assessment (disjoint calibration_assess)

Primary pair, seed 11, 256 samples:

| Metric | Gaussian M5 | Structured M5 | Gaussian M15 | Structured M15 |
|---|---:|---:|---:|---:|
| NLL | **-30.811** | -25.102 | **-27.127** | -24.609 |
| Sample price CRPS | 1.0371 | **1.0274** | 2.1659 | **1.6885** |
| MAE | 1.6436 | **1.4254** | 2.6831 | **2.3604** |
| Persistence MAE | 1.7071 | 1.7071 | 2.9100 | 2.9100 |
| AR(1) MAE | 1.6460 | 1.6460 | 2.7361 | 2.7361 |
| Coverage@90 | 0.9444 | 0.9246 | 0.9477 | 0.9195 |
| Joint coverage@90 | **0.8342** | 0.7836 | **0.8344** | 0.7665 |
| Width@90 (price) | 6.809 | **5.952** | 12.242 | **9.658** |
| Energy score | 2.5082 | **2.4746** | 4.4156 | **4.1812** |
| Log-price variogram | 1.07e-6 | **4.00e-7** | 4.72e-5 | **1.09e-6** |

Paired moving-block bootstrap (400 resamples), Gaussian minus structured:

| Task | NLL delta (95% CI) | CRPS delta | MAE delta | Energy delta |
|---|---:|---:|---:|---:|
| M5 | -5.710 (-5.940, -5.464) | +0.0097 (+0.0060, +0.0133) | +0.218 (+0.204, +0.234) | +0.0337 (+0.0251, +0.0424) |
| M15 | -2.518 (-2.784, -2.256) | +0.477 (+0.226, +0.827) | +0.323 (+0.294, +0.352) | +0.234 (+0.202, +0.266) |

Positive CRPS/MAE/energy delta means the Gaussian is worse. The structured model is better on those sample/point scores with intervals excluding zero, while the Gaussian is decisively better on likelihood.

Seed 7 reproduces the same scorecard direction: Gaussian NLL better by 5.59/2.45; structured CRPS better by 0.0148/0.1899, MAE better by 0.220/0.317, energy better by 0.043/0.202. The Gaussian also has higher marginal coverage (0.947/0.970) and higher joint coverage (0.838/0.906) than structured (0.941/0.941 marginal, 0.838/0.829 joint). Joint coverage therefore favours the Gaussian on both seeds, not the structured model; the margin varies and the Gaussian M15 is over-covered. Do not treat either joint region as calibrated.

## Calibration

Calibration is fitted only on `calibration_fit` and assessed only on `calibration_assess`. It is mean-preserving, not a change of variable.

| Run | Factors M5 | Factors M15 | Assess NLL before -> after (M5 / M15) |
|---|---|---|---|
| Gaussian seed 11 | [2.5, 1.0, 0.8, 0.8] | [2.5, 1.0, 1.0, 1.0] | -29.955 -> -30.811 / -26.714 -> -27.127 |
| Structured seed 11 | [1.35, 1.0, 0.9, 1.0] | [1.35, 1.0, 1.0, 1.0] | -25.079 -> -25.102 / -24.599 -> -24.609 |
| Gaussian seed 7 | [2.5, 1.0, 0.9, 0.8] | [2.5, 1.1, 1.1, 1.0] | -29.883 -> -30.796 / -26.767 -> -27.111 |
| Structured seed 7 | [3.0, 1.0, 1.0, 1.0] | [3.0, 1.1, 1.0, 1.0] | -24.709 -> -25.208 / -24.205 -> -24.661 |

The large Gaussian `g` factor (2.5) and the seed-dependent structured `g` factor (1.35 vs 3.0) show that the signed open-gap marginal is still under-dispersed and not stably calibrated. Calibration repairs marginal coverage but does not make the joint 90% region calibrated: joint coverage is 0.77-0.91 depending on head and seed, and the Gaussian seed-7 M15 reaches 0.906 while structured seed-11 M15 is 0.767. Do not report these as 90% joint regions.

## Wick tails and sample pathology

This is the strongest reason not to judge the models on NLL alone. The Gaussian likelihood is better, but its samples are not usable candles.

Seed 11, 256 samples per target, `calibration_assess`:

| Statistic | Actual | Gaussian | Structured |
|---|---:|---:|---:|
| M5 sampled upper wick mean | 2.08e-4 | 3.04e-4 | 2.21e-4 |
| M5 sampled upper wick p99 | 1.32e-3 | 2.05e-3 | 1.35e-3 |
| M5 sampled upper wick max | 6.92e-3 | **2.331** | **6.35e-3** |
| M5 sample high-low range mean | 3.98 | **336.9** | 19.1 |
| M5 sample range max | 86.65 | **38,419** | 57.7 |
| M15 sampled upper wick mean | 4.23e-4 | 4.76e-3 | 4.23e-4 |
| M15 sampled upper wick max | 6.13e-3 | **9.472** | **1.19e-2** |
| M15 sample range mean | 7.31 | **108,014** | 34.4 |
| M15 sample range max | 86.65 | **53,298,810** | 94.8 |

Seed 7 shows the same pathology (Gaussian M5 range mean 547.8, max 159,763; M15 mean 34,452, max 19,735,728). The structured sampled upper-wick maxima are within a factor of about 1-2 of the observed maxima; the Gaussian maxima are 300-1,500 times the observed wick scale and produce million-dollar ranges. The zero fractions are also informative: structured 0.145/0.108 sampled vs 0.144/0.081 actual on M5/M15; Gaussian 0.111/0.025.

These are draws from the fitted density under the fixed seed, not a decoder bug. A Gaussian on inverse-softplus wicks has genuine heavy mass in the transformed tail; better NLL does not make that tail economically or geometrically plausible.

## Gradients and optimization

| Run | Mean raw norm | Max raw norm | Mean clip ratio | Max clip ratio |
|---|---:|---:|---:|---:|
| Gaussian seed 11 | 6.58 | 25.60 | 1.32 | 5.12 |
| Structured seed 11, `signed_min_scale=1e-4` | 4.41 | 9.03 | 0.88 | 1.81 |
| Gaussian seed 7 | 7.81 | 81.74 | 1.56 | 16.35 |
| Structured seed 7, `signed_min_scale=1e-6` | 30.23 | 96.13 | 6.05 | 19.23 |

`signed_min_scale=1e-4` reduced the structured spike by roughly an order of magnitude; the seed-7 pre-fix run is retained only as replication/ablation evidence and is not the optimization-fixed run. Gradient clipping at 5.0 remains active and is still needed occasionally. The structured seed-11 update norm was 0.012mean/0.034max, comparable to the Gaussian 0.010/0.024.

## Context and component screens

Single-pass 165-step screens (mean selection NLL):

| Screen | Mean NLL |
|---|---:|
| Context 16/8, one pass (300 steps) | -27.791 |
| Context 16/8, fixed 165 steps | -27.373 |
| Context 32/16, one pass (165 steps) | -27.050 |
| Context 64/32, one pass (92 steps) | -26.571 |
| Context 64/32, fixed 165 steps | -27.506 |

At equal target exposure 32/16 beats 64/32; the apparent 64/32 win at fixed steps is just 1.8 passes over the data. 32/16 is retained. Gaussian mixtures: K=1 -26.123, K=2 -26.866, K=4 -27.085. Structured wick components: K=2 -24.430, K=4 -24.373; the difference is small, so two wick components are retained. Mixture weights were not forced uniform.

## CPU benchmark

Validated throughput on this CPU, batch shapes 32/16, NLL forward/backward:

| Head | Batch | Seconds | Candles/s | Parameters |
|---|---:|---:|---:|---:|
| Gaussian | 16 | 0.5092 | 1,508 | 747,896 |
| Gaussian | 32 | 0.9391 | 1,636 | 747,896 |
| Gaussian | 64 | 1.8917 | 1,624 | 747,896 |
| Structured | 16 | 0.3802 | 2,020 | 809,548 |
| Structured | 32 | 0.7707 | 1,993 | 809,548 |
| Structured | 64 | 1.5011 | 2,047 | 809,548 |

The structured head is faster at these batch sizes despite more parameters, because it avoids the full 4-D covariance and evaluates 2-D signed plus 1-D Gamma terms.

## Tests and reproducibility

The full offline suite is **96 passed**. It includes exact one-candle shift, causal prefix isolation, dense coverage/duplicate checks, zero-mass hurdle tests, Gamma density and decoding, finite-difference gradient checks, calibration shape/mean preservation, exact 1-D CRPS, and checkpoint config reconstruction.

Frozen evidence: `artifacts/reports/final_metrics.json`, generated by `scripts/collect_corrected.py`. Paired comparisons: `artifacts/reports/compare_seed7_assess.json`, `compare_seed11_assess.json`. Tail reports: `artifacts/reports/tail_compare.json`, `tail_compare_seed11.json`. Figures: `artifacts/reports/figures/`.

Primary corrected checkpoints (SHA256):

- Gaussian seed 11: `artifacts/multitask_corrected/runs/gauss_ref_seed11-20261201T122759Z/checkpoints/best.pt`, `BA0160F740B4EDEC648EC76418ADCF39D920E86506A4C0CEDE7B7052DC8ADFD1`.
- Structured seed 11: `artifacts/multitask_corrected/runs/struct4_seed11_floor-20261201T123110Z/checkpoints/best.pt`, `283A9398F7C88EECCF626494B56730D236C7E079185132BAE2C08C0C050E1FBE`.

Replication (seed 7) checkpoints and hashes are in `final_metrics.json`.

## What improved, what remains unresolved

**Improved:** likelihood sign and Jacobian; support of the wick density; structured factorization and exact zero hurdle; mean-preserving calibration; signed-covariance gradient stability; tail behaviour; point accuracy; sample CRPS and energy score; deterministic balanced batching; audit scripts and tests.

**Unresolved:** the structured model still loses 5.7/2.5 nats of NLL; joint coverage is not calibrated; calibration factors vary substantially by seed; `signed_min_scale=1e-4` reduces but does not eliminate gradient spikes; the seed-7 structured run is a pre-fix optimization run; there is no test-partition metric, no free-running generation claim, no economic edge and no weekend-open model yet.

**Selection statement:** by the pre-registered mean-validation-NLL rule, the Gaussian reference is the likelihood champion. On the broader requested scorecard (CRPS, MAE, energy, tails) the structured model is the better forecast generator. I am not presenting one as an unconditional winner. Any use of the Gaussian for sampling should be blocked or heavily truncated until its wick tail is fixed; the structured model is the safer candidate for generation.

Test partition status: sealed.