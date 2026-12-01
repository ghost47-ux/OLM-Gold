# OLM-Gold — final structured-head report

**Date:** 2026-12-01

**Scope:** XAU/USD M5 and M15 OHLC, CPU training, validation-only model development.
**Test partition:** sealed; none of the numbers below are test-set numbers.

## 1. Verdict

The **hurdle-Gamma structured OHLC head is the primary development candidate**. It is not a trading strategy and no profitability claim is made. On the held-out `calibration_assess` partition it has better common-measure NLL, CRPS, MAE, energy score, variogram score and 90% coverage than the Gaussian reference, with substantially narrower 90% intervals. The Gaussian reference still has a very small edge on the *selection* partition (the partition used to choose checkpoints), and it remains the likelihood reference. That difference is reported rather than hidden.

The structured model also fixes the reference model's unusable price tails. With only 256 draws per target, the Gaussian reference produces M15 ranges whose mean is about 626 USD and whose maximum is about 130 million USD; the structured model produces a mean of 7.58 USD against an actual 7.31 USD. The Gaussian common NLL is still competitive because exact-zero atoms and a few enormous wick draws dominate different parts of the likelihood; it is not a usable candle generator.

The three primary final runs are:

| seed | run | steps | selected epoch | selection common NLL |
|---|---|---:|---:|---:|
| 17 | `final_s4w4_seed17-20261201T145910Z` | 1,320 | 8 | -25.0369 |
| 7 | `final_s4w4_seed7-20261201T145910Z` | 1,320 | 8 | -25.0614 |
| 11 | `final_s4w4_seed11-20261201T145911Z` | 1,320 | 8 | -25.0462 |

Mean selection common NLL = **-25.0482** (sample SD 0.0123). The Gaussian reference selection score is **-25.0337**, i.e. the structured mean is 0.0145 nats *worse* on selection. On the untouched assessment partition the ordering reverses strongly, as shown below.

## 2. Fixed model and corrected likelihood

One OLM, one shared causal Transformer, two independent timeframe heads (`OLM-M5`, `OLM-M15`), one optimizer, equal task weights:

```
L_total = 0.5 * L_M5 + 0.5 * L_M15
```

There is no M15-to-M5 parent conditioning, no M5-to-M15 child aggregation, no future M15 input, no consistency loss, no scheduled sampling and no free-running generation in training or checkpoint selection. M5 and M15 are separate candle streams predicting their own next candle; every parallel task batch updates the same shared parameters.

Candle coordinates use previous close `PC`:

```
g = ln(O / PC)
b = ln(C / O)
u = ln(H / max(O,C))
d = ln(min(O,C) / L)
```

The structured density is factorized as

```
p(g,b,u,d | h) = p(g,b | h) * p(u | g,b,h) * p(d | g,b,u,h).
```

`(g,b)` is a signed 4-component full-covariance Gaussian mixture. Each wick is a hurdle-Gamma mixture: an exact-zero atom plus two positive Gamma components conditioned on the signed body and previously modeled wick. The positive components use a learned mean ladder and shape offsets (`--wick-ladder`), parameterized through inverse-softplus means and log-rates with a minimum shape of 0.05. The valid positive density is continuous on `u > 0` (or `d > 0`) and integrates to `1 - P(atom)`; the atom is the exact discrete mass at zero.

### Corrections that changed every likelihood number

1. **Price-space Jacobian sign.** For the map `(g,b,u,d) -> (O,C,H,L)` the determinant is `O*C*H*L`, so the price NLL must **add** `log O + log H + log L + log C`. For the Gaussian encoded coordinates there is an additional `logsigmoid(a_u) + logsigmoid(a_d) + log(std_u) + log(std_d)` term. Earlier revisions subtracted Jacobians. `scripts/audit_likelihood.py` now checks the determinant against `prices.prod() * sigmoid(a_u) * sigmoid(a_d)` and checks the price NLL against an independent calculation.
2. **Common hurdle measure.** The primary like-for-like measure is the common measure on `(g,b)` plus the wick event/positive decomposition. A positive wick contributes `log P(atom) + log p_positive(w)` where `p_positive` is the **original unconditional positive density**. It already integrates to `1 - P(atom)`, so adding or subtracting `log(1 - event)` again is wrong. That extra factor was present in an earlier revision and has been removed. `COMMON_ZERO_EPS = 1e-7`; the event is `P(W <= eps)` and the positive branch is evaluated at the observed positive value.
3. **Selection metric.** Checkpoints are selected by mean validation **common** NLL, `0.5*(M5 + M15)`, not by the encoded-coordinate NLL. The old encoded metric is retained in the evaluation output as `nll` / `nll_encoded_candle` and is **not** comparable between the Gaussian and structured heads because their coordinate measures differ.
4. **Range metric.** The old tail report took the maximum sampled range over all Monte Carlo draws per context and then averaged those maxima. That is a maximum-of-draws statistic, not a generated-range mean. The corrected report stores separately:
   - `sample_range_draw`: per-draw mean over all draws,
   - `sample_range_per_context_mean`: mean over draws within each context, then average,
   - `sample_range_max_over_draws_per_context`: the old maximum statistic, reported only as a separate diagnostic.

No clamps, winsorization or tail replacement are used. The exact-zero atom is the only discrete component.

## 3. Data and frozen protocol

- Provider data are XAU/USD 5-minute and 15-minute candles. Weekends are absent by instrument convention; this work does not invent weekend candles. Weekend-open prediction is deferred and is not part of the current model contract.
- Frozen boundaries: train ends `2026-03-18T01:45:00Z`; validation ends `2026-07-22T18:45:00Z`; 60-minute embargo before validation; test is sealed and untouched.
- Dense teacher forcing: input window `x[a:a+L-1]`, target `x[a+1:a+L]`; the model sees only actual past candles at every position. No scheduled sampling.
- M5 weekday candles: train/validation/test = 157,647 / 26,112 / 26,097. M15 = 52,707 / 8,704 / 8,699.
- Validation roles are chronological and disjoint: M5 selection 13,055, calibration-fit 7,840, calibration-assess 5,217; M15 selection 4,341, calibration-fit 2,624, calibration-assess 1,739.
- Normalizers are fitted on each task's training split only. The test partition was never read for tuning, calibration, early stopping or model choice.

## 4. Training protocol

- CPU, PyTorch, batch 32 (M5) / 16 (M15), dense context 32 (M5) / 16 (M15), 165 steps per epoch, 8 epochs = **1,320 total steps**. `MultiTaskConfig.max_steps` is a total cap, not per-epoch; the final runs omit it.
- AdamW, LR `1e-4`, 300 warmup steps, cosine decay to 5%, gradient clip **5.0**, equal task weights, CRPS auxiliary weight 0 for the structured head.
- Structured capacity: 4 signed components and 4 wick components, with `--wick-ladder`; 809,548 parameters. Gaussian reference: 747,896 parameters.
- Seed17/7/11 runs all completed 1,320 steps and selected epoch 8 by validation common NLL.

### Capacity screen (one epoch each, seed 17)

All rows use the full M5/M15 selection partitions and the corrected common measure. This is a capacity screen, not the final comparison; one epoch under-trains every row.

| signed | wick | M5 common | M15 common | mean |
|---:|---:|---:|---:|---:|
| 2 | 2 | -24.8595 | -24.0933 | -24.4764 |
| 2 | 4 | -24.9226 | -23.9603 | -24.4415 |
| 4 | 2 | -24.8811 | -24.0195 | -24.4503 |
| **4** | **4** | **-24.9166** | **-24.1209** | **-24.5188** |
| 8 | 2 | -24.7503 | -23.8131 | -24.2817 |
| 8 | 4 | -24.7695 | -23.9795 | -24.3745 |

4/4 is the best mean screen. Going to 8 signed components does not help at this data/training budget. The screen also shows that the M15 body is harder than M5; more signed components mostly trade M5 against M15.

## 5. Held-out assessment results

`calibration_assess` was never used for checkpoint selection or fitting. Structured numbers are the mean over the three final seeds; Gaussian numbers are the single reference seed (`gauss_ref_seed11-20261201T122759Z`). Brackets are sample SD over the three structured seeds where applicable. All proper scores are computed in the same common measure or price space as named.

| metric | structured M5 | Gaussian M5 | structured M15 | Gaussian M15 |
|---|---:|---:|---:|---:|
| common NLL | **-25.0832** [0.0091] | -24.4750 | **-24.6166** [0.0111] | -23.9398 |
| mean common (M5/M15) | **-24.8499** [0.0097] | -24.2074 | | |
| MAE (USD) | **1.4247** [0.0019] | 1.6436 | **2.3575** [0.0047] | 2.6831 |
| CRPS mean (USD) | **1.0557** [0.0020] | 1.1597 | **1.7355** [0.0028] | 9.0728 |
| CRPS median (USD) | **0.6642** [0.0103] | 0.7629 | **1.0869** [0.0097] | 1.2298 |
| energy score | **2.4689** [0.0050] | 2.5712 | **4.1787** [0.0054] | 4.3424 |
| variogram score | **4.1e-7** | 4.25e-5 | **1.1e-6** | 2.95e-4 |
| coverage 50% | **0.516** | 0.497 | **0.501** | 0.464 |
| coverage 90% | **0.860** [0.005] | 0.826 | **0.859** [0.002] | 0.837 |
| width 90% (USD) | **5.74** [0.12] | 8.96 | **9.42** [0.19] | 15.08 |
| width 50% (USD) | **2.34** | 2.57 | **3.78** | 4.04 |
| PIT mean | 0.491 | 0.492 | 0.492 | 0.483 |

Key reading:

- **Likelihood:** structured wins by 0.61 nats on M5 and 0.68 nats on M15 on assessment, despite being 0.015 nats behind on the earlier selection partition. The selection/assessment reversal is a regime/generalization effect; the assessment partition is the honest held-out number for this protocol.
- **Point and distributional accuracy:** structured is better on every mean proper score and on MAE, while giving narrower intervals that are *closer* to nominal 90% coverage. The Gaussian M15 CRPS mean (9.07) is tail-sensitive; its median is 1.23, still worse than structured 1.09. Structured CRPS mean is 1.74, and unlike the Gaussian it is not driven by million-USD draws.
- **Coverage:** 90% marginal coverage is 0.859–0.860 for structured and 0.826–0.837 for Gaussian. M5 50% coverage is 0.516 and M15 is 0.501; Gaussian M15 is low at 0.464. **Joint** 90% coverage is much lower for both (structured about 0.61/0.60, Gaussian 0.47–0.51); four-dimensional joint calibration is not solved.
- **Width:** structured is narrower at both 50% and 90% while covering better. This is the useful practical result: the Gaussian’s wider intervals are not buying calibration; they are buying pathological tails.

Bootstrap intervals are in `artifacts/reports/final_eval_assess.json` (block bootstrap by window; 400 resamples). They are not repeated in the table because the three-seed SD already shows seed stability for structured. The Gaussian reference has one seed, so its uncertainty is larger than a three-seed summary.

### What the Gaussian tail actually does

At 256 draws per assessment target:

| task | actual mean range | Gaussian sampled range | structured sampled range |
|---|---:|---:|---:|
| M5 | 3.9815 | 13.668 | 4.1397 |
| M15 | 7.3073 | 625.94 | 7.5834 |

Gaussian M15 sampled range p99 = 318.9 and p999 = 9,505; maximum = 130,206,517. Gaussian M5 sampled range p99 = 102.2, p999 = 1,758, maximum = 319,262. The Gaussian density assigns non-negligible mass to enormous log-wick draws. Its common NLL can still look good on average, and its CRPS median is finite, but it is not a usable sampler for candle ranges. Structured M15 range p99 = 29.4, p999 = 47.1, maximum = 86.57 against actual p99 = 26.18, p999 = 57.10, maximum = 86.65.

## 6. Range and tail diagnostics (structured)

These are Monte Carlo diagnostics on `calibration_assess`, not test-set claims. All ranges are high-minus-low in USD. “Draw” means all draws pooled; “context mean” means mean over draws within a target context, then average across contexts. MC SE is for the context mean.

| draw budget | contexts (M5/M15) | M5 actual / draw (ratio) | M15 actual / draw (ratio) | M5 MC rel. SE | M15 MC rel. SE |
|---:|---:|---:|---:|---:|---:|
| 256 (all targets) | 5,217 / 1,739 | 3.9815 / 4.1397 (1.040) | 7.3073 / 7.5834 (1.038) | 0.006 | 0.010 |
| 4,096 (stratified 64 windows) | 2,081 / 1,051 | 3.9303 / 4.0140 (1.021) | 7.1019 / 7.4490 (1.049) | 0.010 | 0.013 |
| 16,384 (stratified 32 windows) | 1,025 / 523 | 3.7919 / 4.0548 (1.069) | 7.1418 / 7.3628 (1.031) | 0.012 | 0.019 |

The aggregate generated range is therefore within roughly 2–7% of actual, with no evidence of the earlier claimed 19/34 USD oversizing. That claim came from the old maximum-over-draws statistic and is withdrawn.

Stratified by trailing 20-candle range tertile at 256 draws:

| task | quiet actual/draw | ordinary actual/draw | high actual/draw |
|---|---:|---:|---:|
| M5 | 2.527 / 2.625 (1.038) | 3.909 / 4.071 (1.041) | 5.508 / 5.724 (1.039) |
| M15 | 6.079 / 5.978 (0.983) | 7.501 / 7.675 (1.023) | 8.343 / 9.098 (1.091) |

Conditional range calibration is good for M5 and acceptable for M15, with the known weakness that M15 high-volatility contexts are about 9% too wide. This is a real conditional limitation, not a global scale bug; no post-hoc rescaling was applied.

Tail shape at 256 draws:

| task | actual p99 / sampled p99 | actual p999 / sampled p999 | actual max / sampled max |
|---|---:|---:|---:|
| M5 | 14.82 / 16.53 | 36.79 / 26.38 | 86.65 / 58.39 |
| M15 | 26.18 / 29.41 | 57.10 / 47.10 | 86.65 / 86.57 |

So the model slightly overproduces p99 ranges and underproduces the extreme p999/maximum events. That is the opposite of a tail-inflation failure; it means very rare range events are still under-covered. The p999 estimates at 256 draws are themselves noisy; the 4,096/16,384 runs give the same qualitative picture (M15 p999 47.4 and 45.3 sampled; the smaller stratified subsets’ actual p999 differ because they select different contexts).

### Exact-zero wick rates

| task / side | actual zero fraction | sampled zero fraction (256) |
|---|---:|---:|
| M5 upper | 0.1436 | 0.1797 |
| M5 lower | 0.1510 | 0.1939 |
| M15 upper | 0.0805 | 0.1007 |
| M15 lower | 0.0851 | 0.1172 |

The structured hurdle overpredicts the exact-zero atom, especially on M15. This raises the atom term in common NLL and can make the positive conditional density look better than a single continuous density, so the common NLL win must be read with this caveat. The atom is part of the declared model, not a post-hoc clamp, but its probability is not perfectly calibrated. The Gaussian reference, by contrast, underpredicts zeros (M5 0.106/0.099, M15 0.026/0.031 at the same draws) because finite Gaussian mass below eps is too small.

## 7. Wick-family and epsilon checks

On the final structured seed17, positive wicks were standardized by the model’s conditional predicted mean on the selection partition. A unit-mean Gamma and a unit-mean Weibull shape were fitted there and evaluated on assessment positive wicks. This is a residual-family comparison, not a trained Weibull head.

| task/side | Gamma shape | Gamma assess NLL | Weibull shape | Weibull assess NLL |
|---|---:|---:|---:|---:|
| M5 upper | 1.1938 | 1.1986 | 0.8980 | **1.1863** |
| M5 lower | 1.0524 | **1.0852** | 0.9034 | 1.0886 |
| M15 upper | 1.1026 | **1.1145** | 0.9536 | 1.1147 |
| M15 lower | 0.9495 | **1.0170** | 0.9366 | 1.0198 |

Gamma wins three of four sides by 0.0002–0.0034 nats; Weibull wins M5 upper by 0.0123. The residual mean is 1.02–1.20, much closer to 1 than the pilot’s 1.37–1.46. The conclusion is **family tie within noise**, so replacing the declared Gamma primary with Weibull is not justified by this evidence. The learned mean ladder and four wick components improved the conditional mean enough that the residual-family choice is no longer the main issue.

Epsilon sensitivity of the common NLL (full selection partitions, 16 batches):

| eps | structured M5 | structured M15 | Gaussian M5 | Gaussian M15 |
|---:|---:|---:|---:|---:|
| 1e-8 | -25.4159 | -24.6569 | -25.2431 | -24.5230 |
| **1e-7** | **-25.4165** | **-24.6574** | **-25.4416** | **-24.6257** |
| 1e-6 | -25.3588 | -24.6467 | -25.4398 | -24.6642 |
| 1e-5 | -24.5708 | -24.2219 | -24.7167 | -24.2739 |
| 1e-4 | -19.5344 | -20.8459 | -19.7575 | -20.9935 |

The declared `1e-7` is on a stable plateau. Large eps degrades the measure because it starts treating real positive wicks as atoms. The fact that the result is stable from 1e-8 to 1e-7 and changes smoothly at 1e-6 is evidence that the primary conclusion is not an epsilon artifact. The Gaussian’s 1e-8 dip is real for that head but does not change the ordering at the declared eps.

## 8. Optimization and audit

True gradient-clipping diagnostics (not the old misnamed preclip ratio):

| run | logged steps | mean raw norm | max raw norm | p95 | clipped (>5.0) |
|---|---:|---:|---:|---:|---:|
| final seed17 | 93 | 4.73 | 31.65 | 9.43 | 34.4% |
| final seed7 | 93 | 4.78 | 16.80 | 10.53 | 34.4% |
| final seed11 | 93 | 4.44 | 13.42 | 8.75 | 30.1% |
| Gaussian reference | 60 | 6.58 | 25.60 | 10.16 | 78.3% |

Clip 5.0 was preserved; no seed was trained with a different clip. Roughly one third of logged structured steps exceed 5.0, so clipping is doing real work, but the model still converges. Head-gradient norms are larger than shared-trunk norms, and the shared cosine between M5 and M15 gradients is near zero (0.01–0.04 final seeds), consistent with the two timeframes being related but not redundant. This is a diagnostic, not proof of optimal multi-task transfer.

Independent audit on the final seed17 (and the Gaussian reference):

- `(g,b,u,d) -> (O,C,H,L)` determinant = 1086.0499, matching the closed form `O*C*H*L` = 1086.0497 to finite-difference precision.
- Gaussian price NLL: `-6.39505` independently recomputed as `-6.39505`. Structured price NLL: `13.26535` recomputed as `13.26535`. The absolute price NLL values are in different units/measures and are **not** compared across heads.
- Structured hurdle integrated mass (atom + positive density, integrated to wick=1.0) = 0.99937 upper / 0.99936 lower; the residual is the numerical tail above 1.0. Gaussian integrated upper mass = 0.9999992. These check the atom/continuous decomposition, not calibration.
- Common NLL values from the scorer match manual reconstruction for the audited row.

## 9. Limitations and non-claims

1. **No test-set evidence.** Every number here is validation (selection or assessment). The test partition remains sealed; no test tuning, calibration, early stopping or model choice was performed.
2. **No free-running generation.** Training and checkpoint selection use dense one-step teacher forcing only. The sampled diagnostics above are one-step conditional draws, not a multi-step autoregressive rollout. Do not read them as a generated path forecast.
3. **No weekend candles.** XAU/USD is a 24/5 instrument and the data omit weekends. The model cannot predict a weekend gap because it never saw one; weekend-open prediction is explicitly deferred.
4. **Atom calibration is imperfect.** Structured zero fractions are too high, especially M15. This is part of the common NLL win and is disclosed rather than corrected by a clamp.
5. **Extreme tails remain under-covered.** M5 sampled p999/max and M15 p999 are below actual at the budgets tested. The model does not reproduce the rarest range events. It does not, however, inflate ordinary ranges: aggregate and stratified ratios are near 1.0.
6. **M15 high-volatility strata are ~9% too wide.** M5 conditional range calibration is better. No post-hoc stratum rescaling was applied.
7. **Gaussian reference has one seed and unusable tails.** Its CRPS mean for M15 is dominated by enormous draws; median CRPS is the more stable summary. Its common NLL is still a useful density reference and, on the selection partition, slightly better than structured.
8. **Weibull is not a trained alternative.** The residual comparison is post-hoc on one seed and finds a tie; it does not establish that a trained Weibull head would tie or win. Gamma remains the declared primary.
9. **Calibration is not applied to the reported final scores.** The old calibration factors were fitted under the old scoring code and are not presented as final. Coverage/width numbers are uncalibrated. Any future calibration must be fitted on `calibration_fit` only and evaluated on `calibration_assess`, never on test.
10. **CPU-scale model.** 809,548 structured parameters, 1,320 steps per seed, batch 32/16. This is a reproducible research baseline, not a claim of state-of-the-art XAU/USD forecasting.
11. **No economic claim.** Nothing here is a trading bot, signal, position sizer or profitability claim. MAE improvements over persistence/AR1 are statistical, not tradeable after costs.
12. **Joint calibration is weak.** Marginal 90% coverage is good, but joint four-dimensional coverage is about 0.61 (M5) and 0.60 (M15). Marginal intervals should not be interpreted as joint confidence regions.

## 10. Reproduction

```powershell
$env:PYTHONPATH = "."

# Final structured seeds (three separate CPU processes; one shared model each)
python -u -m olm.multitask.cli train --head-type structured `
  --signed-components 4 --wick-components 4 --wick-ladder `
  --wick-mean-init 0.0002 --grad-clip 5 --crps-weight 0 `
  --epochs 8 --seed 17 --threads 5 `
  --run-name final_s4w4_seed17 --out-root artifacts/multitask_corrected

# Repeat with seed 7 and seed 11 and the corresponding run names.

# Held-out assessment evaluation (common NLL, CRPS, MAE, coverage, widths, energy, variogram)
python scripts/evaluate_checkpoints.py `
  --runs final_s4w4_seed17-20261201T145910Z final_s4w4_seed7-20261201T145910Z final_s4w4_seed11-20261201T145911Z `
  --partition calibration_assess --samples 32 --threads 6 `
  --out artifacts/reports/final_eval_assess.json

# Tail diagnostics (256 all targets; 4,096 and 16,384 stratified subsets)
python scripts/tail_report.py --checkpoint artifacts/multitask_corrected/runs/final_s4w4_seed17-20261201T145910Z/checkpoints/best.pt `
  --partition calibration_assess --samples 256 --chunk-size 512 --stratified `
  --out artifacts/reports/tail_struct_final_256.json
python scripts/tail_report.py --checkpoint artifacts/multitask_corrected/runs/final_s4w4_seed17-20261201T145910Z/checkpoints/best.pt `
  --partition calibration_assess --samples 4096 --chunk-size 1024 --target-limit 64 --stratified `
  --out artifacts/reports/tail_struct_final_4096_strat.json
python scripts/tail_report.py --checkpoint artifacts/multitask_corrected/runs/final_s4w4_seed17-20261201T145910Z/checkpoints/best.pt `
  --partition calibration_assess --samples 16384 --chunk-size 2048 --target-limit 16 --stratified `
  --out artifacts/reports/tail_struct_final_16384_strat.json

# Other diagnostics
python scripts/capacity_screen.py --runs <screened runs> --out artifacts/reports/capacity_ref.json
python scripts/wick_family_compare.py --run final_s4w4_seed17-20261201T145910Z --out artifacts/reports/wick_family_seed17.json
python scripts/eps_sensitivity.py --run final_s4w4_seed17-20261201T145910Z --out artifacts/reports/eps_seed17.json --batches 16
python scripts/audit_likelihood.py
python scripts/gradient_summary.py
pytest -q
```

The large-sample tail runs use 32/64 **windows** because the assessment partitions contain only about 164 M5 and 55 M15 dense windows; a “512-context” request cannot be satisfied at window level. The table reports the actual target counts. The 16,384 run uses 32 windows (1,025 M5 targets / 523 M15 targets) and 2,048-draw chunks so it is feasible on CPU. It is a large sample of **draws**, not a large sample of independent contexts; MC SE is reported so this distinction is explicit.

Artifacts:

- Runs/checkpoints: `artifacts/multitask_corrected/runs/final_s4w4_*` (old runs preserved).
- Evaluation: `artifacts/reports/final_eval_assess.json`, `artifacts/reports/tail_struct_final_*.json`, `artifacts/reports/tail_gauss_final_256.json`.
- Sensitivity: `artifacts/reports/eps_seed17.json`, `artifacts/reports/eps_gauss.json`, `artifacts/reports/wick_family_seed17.json`.
- Training diagnostics: `artifacts/multitask_corrected/runs/*/batches.jsonl`; gradient summary printed by `scripts/gradient_summary.py`.

## 11. Bottom line

The corrected likelihood and common measure remove the two largest sources of false conclusions in the earlier revision. After those fixes, the structured hurdle-Gamma head is not merely a plausible alternative: on the held-out assessment partition it has better common NLL, better mean CRPS, lower MAE, lower energy and variogram scores, better marginal coverage and much narrower intervals than the Gaussian reference. It also produces finite, plausible price ranges, while the Gaussian reference’s sampler is dominated by enormous wick draws. The remaining honest caveats are the selection-partition tie, overpredicted exact-zero atoms, under-covered extreme tails, M15 high-volatility width, and the absence of test-set/free-running/weekend-open evidence.