# Research Decisions

This file records choices that constrain what the current OLM can claim. Historical hierarchy decisions are marked obsolete; they are kept because old checkpoints and reports remain in the repository.

## D1. One model, one backbone, two independent heads

**Decision:** train a single shared causal Transformer with independent M5 and M15 adapters and mixture heads. Use one optimizer and `L_total = 0.5 L_M5 + 0.5 L_M15`.

**Why:** the user requirement is one OLM that improves from every parallel task batch, not separate M5 and M15 models. Sharing representations is the transfer mechanism; independent heads preserve different targets and distributions.

**Rejected:** separate daily models, separate optimizers on shared parameters, a parent-child decoder, and parent/child aggregation losses. The earlier hierarchy conditioned the M5 child on the completed future M15 parent, which leaked future information and invalidated clean M5 skill.

## D2. Correct one-step teacher forcing

**Decision:** for a window of actual inputs, target j is input j+1; the last target is the next unseen candle. Training uses dense contiguous blocks of L targets: inputs s-1..s+L-2 predict targets s..s+L-1, with no target overlap, padded/masked partial blocks, and H1/H4 context frozen at the block's first input timestamp.

**Why:** this is the LLM-style next-token objective at candle granularity. It gives the model actual history while never supplying the answer at the same position. Dense blocks make every eligible weekday target contribute once per epoch without a separate context encode per target; freezing context at the block start guarantees point-in-time context for all predictions.

**Rejected:** pairing input `s-W..s-1` with targets `s..s+W-1` (that is a W-step-ahead objective), supplying a completed M15 bar to its M5 children, or using target-time context.

## D3. Invertible candle coordinates

**Decision:** `(g, b, a_u, a_d)` with inverse-softplus wicks and a Jacobian diagnostic.

**Why:** raw OHLC has hard ordering constraints; an unconstrained density on prices assigns mass to invalid candles. The transform is analytically invertible and preserves the joint four-coordinate object.

**Rejected:** clipping raw Gaussian samples as the primary fix, independent per-coordinate heads, Dirichlet-only models.

**Current exception:** the structured head does not use inverse-softplus for wicks. It models raw positive `u,d` with a hurdle-Gamma density, so no wick Jacobian is applied. The Gaussian reference retains the transform and its corrected Jacobian.

## D4. Full-covariance mixtures with a scale floor

**Decision:** `K=4` components, full 4x4 Cholesky covariance, softplus diagonal plus `min_scale`. Use Gaussian as the selected current family; Student-t remains a supported candidate.

**Why:** the four coordinates are dependent (body/wick/cross correlations); a diagonal model loses this. The floor prevents singular covariance and the Cholesky parameterization guarantees positive definiteness. A covariance floor and conditioning diagnostics address the probability/gradient pathology found in the old run.

**Rejected:** a fixed-variance Gaussian, a diagonal-only head as the primary model, and choosing Student-t solely because it improved NLL. In the pilot, Student-t had lower NLL but worse CRPS/calibration, so it was not selected. At the matched 4-epoch budget, full covariance gave mean selection NLL 10.138 and exact encoded CRPS 0.502/0.465; diagonal gave 10.153 and 0.505/0.466. Full covariance is retained, but the difference is small and is not overclaimed.

## D5. Probability repair before model claims

**Decision:** validate the mixture likelihood and calibration with NLL, CRPS, 50/90 coverage, interval widths, PIT, per-coordinate coverage, mixture weights, diagonal scales, Student-t `df`, and covariance condition numbers. Fix aggregation bugs before comparing candidates.

**Why:** an earlier validation report divided batch means by the number of target candles instead of the number of batches, producing impossible `df ~= 0.003`, `coverage ~= 0`, and `width ~= 1e7` values. That was a reporting bug, not a model result. The corrected evaluator divides row sums by rows and batch means by batches.

**Sampling guard:** Student-t diagnostic sampling caps the chi-square scale multiplier at `2.5`. This is sampling-only; the likelihood is untouched. Without it, one near-zero chi-square draw can create a trillion-unit interval and dominate mean width/CRPS.

## D6. No model selection on NLL alone

**Decision:** select checkpoints by mean validation **common-measure** NLL: `0.5 * (NLL_common_M5 + NLL_common_M15)`. CRPS, coverage, widths and PIT are reported for diagnosis, not used for checkpoint choice.

**Why:** the common NLL is the proper likelihood objective in one declared measure and is stable under rare tail draws. It scores the signed body continuously and splits each wick into the exact `W <= 1e-7` event plus the conditional positive density, whose positive branch is the original unconditional positive density (no second `(1-event)` factor). The encoded NLL is kept as a diagnostic but is not comparable across heads. The earlier combined sample-CRPS/coverage score was rejected after a single rare wick draw moved the score from 2.85 to 13.93 while NLL was still improving, selecting epoch 1 instead of the best-likelihood epoch. Selection now uses only the disjoint selection subset; calibration uses different subsets.

## D7. Weekday-only primary training; no invented candles

**Decision:** filter primary M5/M15 target windows to UTC weekdays; retain weekend raw data, report weekend counts separately, and do not fill Friday-to-Monday gaps.

**Why:** XAU/USD is a 24/5 instrument, not 24/7. The provider feed includes weekend sessions from April 2025, creating a large covariate shift (weekend validation share ~28.4%, much lower volatility). Skipping weekend targets for the primary experiment avoids wasting optimization on a different regime while preserving the raw data for later work.

**Rejected:** deleting raw weekend rows, fabricating Monday candles, or pretending the instrument trades continuously.

## D8. Chronological splits, frozen test, validation-only calibration

**Decision:** use the frozen manifest boundaries and embargo; train on training targets, select on validation, never touch test until the architecture/probability/calibration choices are frozen. Fit any covariance multiplier on validation only.

**Why:** random splits and test peeking make claims meaningless. A small set of validation-fitted covariance factors is low-dimensional post-hoc calibration, not a new model search. The five-way split is now explicit: selection, calibration_fit, calibration_assess, test sealed. For the primary seed, factors `[2.3, 0.7, 0.7, 0.9]` (M5) and `[2.0, 0.8, 0.8, 1.0]` (M15) were fitted on calibration_fit and assessed on calibration_assess: NLL improved from 12.341 to 12.054 and 10.167 to 9.652; coverage@90 reached 0.902 and 0.901. Per-coordinate close coverage remains 0.819 / 0.859 and joint coverage@90 is 0.723 / 0.719. These residuals are reported, not hidden.

## D9. Gradient diagnosis, not just clipping

**Decision:** log raw and clipped norms, shared per-task gradient norms, task-gradient cosine, cross-head gradients, head gradients and shared submodule groups. Investigate covariance scale collapse, conditioning, mixture weights and LR before changing a clip threshold.

**Finding:** the old hierarchy run rose from raw norm 151.8 to 1,939.1 with near-universal clipping at 1.0. In the current dense primary run (threshold 50), mean raw norm is 5.66 and max 181.72; 5/1,320 steps were clipped (0.379%). Mean shared-task cosine is 0.009. Clipping is occasional safety, not the training mechanism. Component weights still concentrate (max about 0.80, entropy 0.90-1.00) and some condition numbers reach about 53; these remain open.

## D10. CPU-first efficiency

**Decision:** vectorized sequence windows, 2 CPU threads for the measured benchmark, batch-size comparison at 16/32/64, checkpointing, resume and early stopping. No per-candle Python training loop.

**Benchmark result:** 16 -> 0.192 s/step, 32 -> 0.385 s/step, 64 -> 0.788 s/step, all about 3,900-4,000 target candles/s on the development machine. Batch 32 is the selected compromise; batch 64 gives no throughput gain and raises memory.

## D11. Dense targets and true coverage

**Decision:** build dense blocks that cover every eligible weekday target exactly once per epoch, detect duplicates, and report coverage against the weekday target count. Context overlap is allowed; target overlap is not. Blocks that lack historical inputs are excluded and counted.

**Why:** overlapping sparse windows silently overweight dense periods and make the effective target distribution unverifiable. The audit shows 0 duplicates, 99.406% M5 and 99.408% M15 training coverage, with only 936 M5 / 312 M15 context exclusions; validation and test are 100% covered. The logged target-driven steps are therefore per-epoch target passes, not just optimizer ticks.

## D12. Mean-preserving covariance calibration

**Decision:** fit one factor per OHLC coordinate on calibration_fit, leave component locations fixed, scale each signed/encoded Cholesky row, assess on calibration_assess, and report NLL/CRPS/coverage before and after. For structured wicks, preserve the Gamma mean: divide shape by `s^2`, recompute rate from the unchanged mean, and apply no log-Jacobian. An affine variant that also scaled component locations about the mixture mean was tested and rejected because it degraded held-out NLL without improving coverage.

**Why:** scaling only the covariance repairs marginal intervals while retaining the fitted component locations; it improved both NLL and CRPS on the disjoint assessment blocks. The transform changes correlations by design, and joint coverage is reported, not assumed preserved. The factors are not a guarantee under regime shift; seed 11 produced different factors and over-covered M5 at 90%, which is disclosed.

## D13. Legacy hierarchy

The former `p(P) p(C1|P) p(C2|P,C1) p(C3|P,C1,C2)` decomposition and aggregation loss are **obsolete for current claims**. They remain in code/docs as a historical experiment. Its parent-to-child future conditioning and hierarchy losses are not used by the current multi-task model.

## D14. Historical corrected evidence (superseded by D15)

**Historical — do not cite as final.** The values below predate the final common-measure fix and three-seed runs. The values in D8-D10 are pre-Jacobian historical numbers. The corrected primary pair is seed 11: Gaussian selection mean NLL -28.771, structured -25.026; calibrated assessment Gaussian -30.811/-27.127, structured -25.102/-24.609 on M5/M15; sample price CRPS 1.037/2.166 vs 1.027/1.689; MAE 1.644/2.683 vs 1.425/2.360. Paired bootstrap intervals exclude zero for the NLL, CRPS, MAE and energy differences.

The Gaussian is the pre-registered NLL champion. The structured model is the safer generator: on seed 11 its sampled upper-wick maxima were 0.00635/0.01186 versus actual 0.00692/0.00613, while the Gaussian reached 2.331/9.472 and sampled high-low ranges up to 38,419/53,298,810 price units. No single unconditional winner is claimed.

Corrected gradient policy: clip 5.0. Gaussian seed-11 raw norm mean/max 6.58/25.60; structured seed-11 (signed floor 1e-4) 4.41/9.03. The structured seed-7 run used floor 1e-6 and reached 96.13, so it is pre-fix replication/ablation evidence, not the optimization-fixed run. `signed_min_scale=1e-4` is a large reduction, not a complete cure.

Corrected CPU throughput at batch 32: Gaussian 1,636 candles/s, structured 1,993 candles/s. The earlier 3,900-4,000 figure used a different measurement and is superseded.

## D15. Final three-seed decision (2026-12-01)

**D14's NLL and CRPS numbers are superseded and must not be cited as final.** D14 used the same corrected Jacobian direction but predates the removal of the extra positive-branch `(1-event)` factor, the final common-measure selection, the corrected stratified tail index, and the final three-seed runs. The historical numbers are retained only to show the path.

**Final structured primary:** 4 signed components + 4 wick components, wick-mean ladder, 809,548 parameters. Seeds 17/7/11, 8 epochs / 1,320 steps each, clip 5.0, CRPS weight 0. Checkpoint selection is mean validation common NLL on `selection`.

**Final held-out assessment (structured three-seed mean vs Gaussian reference):**

| metric | structured M5 | Gaussian M5 | structured M15 | Gaussian M15 |
|---|---:|---:|---:|---:|
| common NLL | **-25.0832** | -24.4750 | **-24.6166** | -23.9398 |
| MAE | **1.4247** | 1.6436 | **2.3575** | 2.6831 |
| price CRPS mean | **1.0557** | 1.1597 | **1.7355** | 9.0728 |
| coverage@90 | **0.860** | 0.826 | **0.859** | 0.837 |
| width@90 | **5.74** | 8.96 | **9.42** | 15.08 |

On the selection partition the two are tied (structured -25.0482 vs Gaussian -25.0337); the assessment partition reverses the ordering because the Gaussian degrades more out of sample. The structured head is the primary candidate on the held-out proper scores, but the selection tie is disclosed.

**Range decision:** the old "19.1/34.4 structured range" numbers are withdrawn. They were the mean of per-context maxima over Monte Carlo draws. The corrected 256-draw generated-range means are 4.14/7.58 USD against actual 3.98/7.31. At 4,096 and 16,384 draws the ratios remain about 1.02-1.07. M5 strata are ~4% wide; M15 high-volatility is ~9% wide. Ordinary ranges are not oversized by tens of dollars. The remaining range defects are overpredicted exact-zero atoms and under-covered extreme p999/max events.

**Tail decision:** do not use the Gaussian sampler for risk or range diagnostics. Its 256-draw M15 range mean is 625.9 with p99 318.9 and maximum 130,206,517. Its common NLL remains a useful density reference and is not dismissed, but its sampled tails are unusable.

**Wick-family decision:** Gamma remains primary. The post-hoc positive-residual comparison against unit-mean Weibull is a tie (Gamma wins three sides by 0.0002-0.0034 nats; Weibull wins M5 upper by 0.0123), so there is no evidence strong enough to replace the declared family. A trained Weibull head was not run.

**Calibration decision:** final reported scores are uncalibrated. Old calibration factors were fitted under old scoring and are historical. Any future calibration must be fitted on `calibration_fit` and assessed on `calibration_assess`.

**Open issues:** atom overprediction, M15 high-volatility width, under-covered extreme tails, joint coverage ~0.60, one Gaussian seed, no free-running rollout, no weekend candles / weekend-open prediction, no test-set evidence. No profitability claim.
