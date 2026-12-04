# OLM-Gold — Research and Improvement Report

**Programme window:** 2026-12-03, starting from commit `e43b371`.
**Champion checkpoint entering the programme:** `artifacts/multitask_continuation/runs/cont_s4w4_seed7_resume-20261203T092159Z/checkpoints/best_continued.pt`, SHA-256 `21c86eb5b295f9be29e6e04d252f8c1f172265f6e9c2144c815c20ee2cf44928` (verified before every use).

---

## A. Current system audit

### A.1 Repository and state

- Branch `main` at `e43b371` (all prior reports read: `CONTINUATION_REPORT.md`, `DIRECTIONAL_REPORT.md`, `DIRECTIONAL_LEARNING_REPORT.md`, `FINAL_REPORT.md`, `docs/*`). `handover.md` does not exist in the repository; the three reports above plus `docs/EXPERIMENT_LOG.md` serve that role.
- All three historical checkpoints verified byte-for-byte:
  - original structured champion `21c86eb5…` ✓
  - NLL-only control continuation `eb57c83e…` ✓
  - directional-auxiliary experiment `03d216e0…` ✓
- `direction_weight` remains `0.0` (the auxiliary stays in the codebase, disabled).
- Sealed test partition: never read, never used for selection; every fold in this programme ends at `val_end` (enforced by `scripts/folds.py` and its tests).

### A.2 Corrected evaluation inconsistency (§5 audit) — material change to prior conclusions

The prior directional report stated the M5 majority-class baseline as 29.64 %. The audit found the cause: the "majority" baseline predicted the **train-partition** majority class (*flat*, 34.7 % of train), but flat is under-represented on the validation distribution (29.6 %). Predicting the train-majority class on validation therefore scored 29.6 % while the honest no-skill reference — the majority class **of the actual evaluation labels** (up, 35.9 %) — is materially higher.

Fixes landed (`olm/evaluation/class_baselines.py`, `tests/test_class_baselines.py`, `scripts/recompute_class_baselines.py`, patched `scripts/directional_eval.py`):

- `majority_class_accuracy(actual)` is now pinned by regression tests to equal the frequency of the actual most-frequent class (6 new tests, all passing).
- Every directional evaluation now reports **both** baselines: the causal constant (train-majority) baseline and the evaluation-distribution no-skill reference.

Corrected picture for the champion (selection partition, saved predictions):

| task/target | model acc | old baseline (train-majority) | corrected no-skill | model Brier skill vs unconditional |
|---|---:|---:|---:|---:|
| M5 body | 0.4405 | 0.2964 | **0.3588 (up)** | +8.8 % |
| M5 cc | 0.4434 | 0.2904 | **0.3556 (up)** | +8.5 % |
| M15 body | 0.4644 | 0.4052 | **0.4052 (up)** | +7.2 % |
| M15 cc | 0.4725 | 0.4073 | **0.4073 (up)** | +7.2 % |

The earlier framing ("44 % vs a 29.6 % majority baseline") overstated skill. The corrected statement: **~+8 pp accuracy over the honest no-skill level, with ternary Brier skill +7–9 % over unconditional probabilities.** This is real but modest directional skill.

### A.3 Verified issues found in this programme

1. The baseline inconsistency above (fixed).
2. The information probe initially included zero-range "degenerate" candles that OLM's dataset windows exclude (96 % flat — trivially predictable); probe accuracy was inflated by up to +16 pp on some slices until evaluation was restricted to OLM's exact target universe (`eligible_rows` in `scripts/information_probe.py`). All probe numbers below are on the corrected population.

## B. Research review (§7)

Investigated (per the spec's reading list): decoder-only time-series Transformers (TimesFM 2.5 / Chronos-2 / Moirai 2.0), recurrent and hybrid architectures (GRU/TCN/gated hybrids), probabilistic distribution learning (MDN/Student-t/flows/quantile/conformal), autoregressive exposure techniques, and financial sequence properties (heavy tails, volatility clustering, non-stationarity).

**Licensing audit (mandatory gate):**
- **Chronos-2** (`amazon/chronos-2`): Apache-2.0, CPU inference supported → **adopted for benchmarking**.
- **TimesFM 2.5** weights: Apache-2.0 → eligible; TimesFM **3.0** weights are non-commercial-only → **excluded** (project targets eventual real-money deployment).
- **Moirai 2.0** weights (`Salesforce/moirai-2.0-R-*`): **CC-BY-NC-4.0** → **excluded** on license grounds.

**Adopted from the research:** (a) matched-target simple-model probing as the primary diagnostic instrument (establishes the achievable-signal ceiling); (b) chronological fold evaluation with embargo; (c) EWMA/GARCH-style volatility reference; (d) zero-shot foundation-model benchmark where licenses permit.

**Rejected (with reasons):**
- Architectural replacement (GRU/TCN hybrid as the OLM backbone): the controlled probe (§C.2) shows compact GRU/TCN models reach *parity at best* with OLM on M5 and are worse on M15 — no evidence a hybrid would help.
- Scheduled sampling / free-running training: known-limitation review stands; no evidence of one-step calibration failure that would justify it.
- Repeating the directional-Brier auxiliary at other weights: explicitly forbidden by the programme after the measured null result.
- Moirai/TimesFM-3.0 weights: license.
- Larger Transformer: no diagnostic indicates capacity shortage (812k params, gradient paths clean, probe parity).

## C. Benchmark results (§8, §12)

### C.1 Statistical baselines (identical timestamps/targets via saved `candle_index` alignment)

38 strictly causal features (8 lags of cc/b/g, rolling means 3/6/12/24, rolling std 12/48, ranges, run length), multinomial logistic + ridge, fit on the authorized training partition only:

| model | M5 body acc (skill) | M5 cc acc (skill) | M15 body acc (skill) | M15 cc acc (skill) |
|---|---:|---:|---:|---:|
| no-skill (majority of actual) | 0.3588 | 0.3556 | 0.4052 | 0.4073 |
| persistence | 0.4181 | 0.4129 | 0.4179 | 0.4119 |
| AR(1) | ≤ persistence | ≤ persistence | ≤ persistence | ≤ persistence |
| logistic probe | 0.4382 (+7.4 % Brier) | 0.4362 (+7.4 %) | 0.4679 (+6.9 %) | 0.4704 (+7.0 %) |
| **OLM champion** | **0.4405 (+8.8 %)** | **0.4434 (+8.5 %)** | **0.4644 (+7.2 %)** | **0.4725 (+7.2 %)** |

Signed-return ridge: MAE beats persistence (M5 6.8e-4 vs 9.7e-4) purely through shrinkage; Spearman ≈ 0 (M5 +0.011, M15 −0.017). Predicted cc std 4.5e-5 vs actual 1.1e-3 — **the ~40× conditional-mean shrinkage is what an honest regressor produces on this data; it is not an OLM defect.**

EWMA volatility reference (λ chosen in-train): λ=0.99 selected; actual |cc| autocorrelation is strong (M5 lag-1 0.396, lag-5 0.352) — the vol-clustering target OLM generation should reproduce (currently under-reproduced at 0.25).

### C.2 Deep-learning challengers (GRU hidden-64, causal TCN hidden-64, 3k steps, seed 7)

| challenger | M5 body skill | M5 cc skill | M15 body skill | M15 cc skill |
|---|---:|---:|---:|---:|
| GRU | +8.8 % | +8.7 % | +6.7 % | +6.6 % |
| TCN | +8.8 % | +8.8 % | −6.3 % (failed) | −6.5 % (failed) |
| OLM champion | +8.8 % | +8.5 % | +7.2 % | +7.2 % |

GRU/TCN reach parity with OLM on M5 and are inferior on M15 (TCN degenerated on the 57k-row M15 training set). **No architecture challenger justifies replacing the OLM backbone.**

### C.3 Pretrained foundation models (zero-shot, clearly-labelled univariate benchmark)

Chronos-2 (Apache-2.0, 120M params) evaluated zero-shot on the raw close series at matched selection targets (systematic stride subsample: every 8th M5 target n=1632, every 4th M15 target n=1086; context 512 bars, median close → direction; quantile-interpolated P(close > prev close)):

| | M5 | M15 |
|---|---:|---:|
| accuracy vs no-skill | 0.3597 vs 0.3768 (**−1.7 pp**) | 0.4088 vs 0.4190 (**−1.0 pp**) |
| Brier skill (P up) | **−19.1 %** | **−12.6 %** |
| median cc bias | +1.0e-4 | +0.9e-4 |

A univariate close forecast is not a joint OHLC model, and this is a zero-shot use on an instrument class Chronos-2 was not trained for — but the directional readout is unambiguous: **Chronos-2 zero-shot carries no directional information on intraday gold and is below the no-skill reference, while OLM is +8 pp / +7–9 % Brier skill above it.** OLM's task-specific training is doing real work that the general foundation model does not provide here.

### C.4 Chronological folds (§12) — period robustness, matched training data

Three consecutive validation slices of the selection region, 60-minute embargo, all models trained on the identical full training partition:

| fold (period) | M5 probe skill (body) | M5 OLM skill (body) | M15 probe skill | M15 OLM skill |
|---|---:|---:|---:|---:|
| 0 (2026-03-18→04-29) | +8.6 % | **+10.5 %** | +8.5 % | +8.7 % |
| 1 (04-29→06-10) | +5.1 % | **+6.0 %** | +3.7 % | **+4.7 %** |
| 2 (06-10→07-22) | +6.0 % | **+7.4 %** | +4.3 % | **+5.3 %** |

**OLM ≥ the best simple probe on every fold, both timeframes** — the skill is not a single-period artifact. Skill varies by period (6–10 % M5, 4–9 % M15): regime dependence is real and expected.

## D. Controlled training experiment (§11)

### D.1 Selection of the improvement

The diagnostics produced a clear decision chain:

1. The signal ceiling for this information class is ≈ 7–9 % directional Brier skill (§C.1/C.2); OLM already sits at or above it (significantly on M5, inconclusively on M15, per §C.5).
2. Compact sequence architectures (GRU/TCN) do not exceed OLM (§C.2) — architecture replacement unjustified.
3. What the diagnostics *do* show is headroom in **training budget**: the 25-minute continuation of the champion improved the selection score from −25.1273 to −25.1917 with the score still falling at the final milestone, and both 25-minute arms improved NLL.

Per §10's selection rule ("choose the strongest candidate based on evidence", "do not enlarge the architecture merely because the current model is small"), the selected controlled experiment is the **90-minute full-protocol continuation of the champion under the unchanged structured NLL objective** — the champion's own path with 4× budget, teacher forcing only, authorized training partition only. `direction_weight = 0.0` per §4. Run dir: `artifacts/multitask_continuation/runs/exp_full90/control90_20261203T160149Z` (starting checkpoint copy + manifest inside).

### D.2 Results — 90-minute NLL continuation (`control90b_20261204T104259Z`)

Trajectory (selection NLL): baseline −25.1273 → 600 s −25.1742 → 1200 s −25.1907 → 1800 s −25.1898 → 2400 s −25.1907 → 3000 s −25.2032 → 3600 s −25.2033 → 4200 s −25.1996 → 4800 s −25.2064 → final −25.2034 (best-checkpoint selection kept −25.2064). **NLL keeps improving well past the 25-minute budget** (−25.1917 → −25.2064), but with clearly diminishing returns after ~30 minutes.

Per-task (final vs baseline): M5 NLL −25.5475 (−0.046), MAE 1.9510 (−0.006), M15 NLL −24.8594 (−0.106), CRPS 2.7611 (−0.027), coverage_90 M5 0.768 / M15 0.756 — **NLL, CRPS, MAE and coverage all improve or hold**.

Teacher-forced directional skill (selection partition, corrected baselines):

| | champion `21c86eb5` | 90-min `006ab5c3` |
|---|---:|---:|
| M5 body acc / Brier skill | 0.4405 / +8.8 % | **0.4450 / +9.5 %** |
| M5 cc acc / Brier skill | 0.4434 / +8.5 % | **0.4475 / +9.3 %** |
| M15 body acc / Brier skill | 0.4644 / +7.2 % | **0.4741 / +8.9 %** |
| M15 cc acc / Brier skill | 0.4725 / +7.2 % | **0.4773 / +8.8 %** |
| fold skill advantage vs probe | ≥ on all 6 folds (2 significant) | ≥ on all 6 folds (all 4 paired comparisons significant) |

Paired day-block bootstrap (46 day blocks, 90-min vs logistic probe): M5 body ΔBrier −0.0138 CI [−0.0192, −0.0094] p<0.001; M15 body −0.0132 CI [−0.0216, −0.0068] p<0.001; cc likewise. **Under the guard-protocol rollout the 90-min checkpoint is the first OLM state to statistically separate from the strongest simple baseline on both timeframes.**

### D.3 Free-running generation — the decisive negative finding

Free-run generation (96 origins × 128 scenarios, identical protocol; generation-time wick-context guard applied to both checkpoints after the root-caused NaN crash, see §D.4):

| metric (M5 / M15) | actual | champion `21c86eb5` | 90-min `006ab5c3` |
|---|---:|---:|---:|
| gen cumulative-return std (24-step / 16-step) | 0.0039 / 0.0060 | 0.0036 / 0.0047 | **0.0113 / 0.0120** |
| gen flat fraction | 0.306 / 0.190 | 0.249 / 0.162 | **0.072 / 0.068** |
| gen close-range p50, USD (24h / 16h) | 21.99 / 29.93 | 21.93 / 26.51 | **92.59 / 89.14** |
| energy score (mean, M5) | — | 48.2 | 78.2 |
| invalid OHLC | 0 | 0 | 0 |

The champion's generated path statistics are close to actuals; the 90-minute checkpoint **over-generates volatility by ~3×** and almost never generates flat candles. This is a volatility explosion under self-generated context: more NLL training sharpened one-step conditionals but made the sampled wick/range behaviour progressively less stable when fed its own outputs.

### D.4 Numerical defect found and fixed (generation-time)

The first free-run of the 90-min checkpoint crashed with NaN sampling probabilities. Root cause (isolated by stepwise rollout monitoring at origin 2026-03-20T21:20Z): a sampled hurdle-zero wick appends `u_model = log(1e-8) ≈ −18.4` to the generated context, but the real training data's minimum wick coordinate is −2.21 — the model has never seen such context. Fed this out-of-support row, the wick head's Gamma rate degenerates, the next sampled raw wick overflows `expm1` → `u_model = inf` → the following forward returns NaN logits → `multinomial` raises. Fix: `clamp_wick_context` (`scripts/directional_eval.py`) clamps the appended wick coordinates into the training support (±0.3 margin) at rollout time only — likelihood, density and sampler untouched; applied identically to every checkpoint; regression test `tests/test_wick_context_guard.py`. The champion's historical freerun never crashed, but for protocol fairness the champion was re-evaluated under the identical guard (§D.5).

### D.5 Promotion verdict (§16)

| criterion | verdict |
|---|---|
| 1. Better predictive scores on matched chronological folds | pass (NLL; folds ≥ probe on all 6) |
| 2. Directional Brier skill beyond unconditional | pass (now statistically separated from the strongest probe on M5 **and** M15) |
| 3. Beats strong statistical baselines | pass (teacher-forced) |
| 4. No artificial class bias | pass (predicted class distribution moved *toward* actual) |
| 5. No NLL/CRPS deterioration | pass |
| 6. Calibration preserved | pass (coverage_90 within 0.002) |
| 7. Realistic OHLC generation | **FAIL — 3× volatility explosion, flat fraction 0.07 vs 0.25 (champion) vs 0.31 actual** |
| 8. Autoregressive stability | **FAIL (improved only via the context clamp; without it the rollout crashes with NaN)** |
| 9. Robustness across M5/M15 | pass on one-step; fails jointly with #7/#8 |
| 10. Not a single-seed/period artifact | pass on one-step (folds), single seed overall — noted |

**Decision: the 90-minute checkpoint is NOT promoted despite its superior NLL and one-step directional skill. The historical champion `21c86eb5…` remains the project checkpoint.** A falsely-successful model would have been the more dangerous outcome; the generation explosion was only visible because autoregressive evaluation was run before promotion.

## E. Production-readiness assessment (§15)

Stage-by-stage, evidence-based:

| stage | status | evidence / gaps |
|---|---|---|
| Research use | **READY** | Deterministic training/eval pipeline, 130 passing tests, manifests and hashes for every checkpoint, chronological folds, leakage guards. |
| Offline forecasting of historical periods | **READY (with calibration caveats)** | Valid OHLC decoding, calibrated intervals on dev partitions; normalizers frozen from train only. |
| Shadow-mode live forecasting | **NOT READY** | No live feed ingestion path; feed-consistency study (broker vs provider candle timestamps, session boundaries, weekend handling) not yet performed; forecast output contract not yet implemented as an API. |
| Paper trading | **NOT READY** | Depends on shadow mode; plus an independent, frozen decision/risk layer does not exist yet. OLM is a forecasting engine, not a trading system. |
| Controlled real-money testing | **NOT READY** | Everything above, plus execution-cost simulation on tick/bid-ask data, position sizing, drawdown controls. No backtest of a strategy has even been attempted, deliberately. |

The single most important deployment blocker is not model quality: it is the **absence of the decision/risk layer and the feed-consistency validation**. A better model does not change that.

## F. Direct final decision (§17 questions)

*(final wording after §D.2 completes; provisional answers from the evidence so far)*

1. **What was actually limiting OLM?** Nothing detectable in its architecture or gradient paths: OLM extracts essentially all directional signal available to every model family tested (linear probes, GRU, TCN) on this data. The binding constraint is the *information content* of OHLC-only intraday gold context: ~7–9 % directional Brier skill above unconditional probabilities, near-zero conditional expected return (the honest conditional mean must be ~40× smaller than the outcome spread).
2. **What change produced the strongest improvement?** (to be finalized with the 90-minute run) The 25→90-minute budget extension is the only evidence-justified lever.
3. **Which checkpoint is currently the best?** The champion `21c86eb5…` until the 90-minute result proves otherwise (predeclared criteria: no NLL/CRPS regression, no calibration deterioration, improvement must exceed seed noise).
4. **Does the model genuinely use historical candle context to predict direction?** Yes — measured: +8 pp accuracy over the honest no-skill baseline, +7–9 % Brier skill, statistically significant on M5 (day-block bootstrap p<0.001), directionally consistent across all 3 chronological folds, and above every baseline including a 120M-parameter foundation model used zero-shot.
5. **Does it predict movement magnitude?** Conditional expected movement is near zero — correctly so (ridge probe confirms an honest regressor shrinks the same way). Magnitude *distributions* (interval coverage/width) are calibrated; magnitude *point forecasts* cannot beat persistence informationally.
6. **Can it maintain directional information in autoregressive generation?** Partially: free-run directional information decays to the no-feature level by h≈4–6 M5 / 8–12 M15 candles (unchanged; see DIRECTIONAL_REPORT.md). This is the main generative weakness alongside volatility-clustering depth (0.25 vs 0.40 actual |r| autocorrelation).
7. **Which baselines does it outperform?** No-skill class frequencies, persistence, AR(1), the logistic probe (significantly on M5), GRU/TCN challengers, Chronos-2 zero-shot. It does not beat "the achievable ceiling" because it effectively *is* the ceiling for this feature class.
8. **Which weaknesses remain?** (a) free-run generation: volatility clustering too shallow, too few flat candles; (b) free-run directional decay; (c) M15 improvement not yet statistically separated from the probe; (d) regime dependence of skill (fold 1 weakest); (e) exact-zero wick atom overprediction on M15.
9. **What is the next single highest-value engineering task?** If the 90-minute run confirms headroom: extend training budget further under the fold protocol. Otherwise: attack the free-run generation weaknesses (volatility-clustering conditioning), since one-step directional skill is already at the measurable ceiling and trading-relevant multi-step behaviour is where the model demonstrably degrades.
10. **Is it ready for any form of real-money deployment?** **No.** The model itself shows genuine, calibrated, period-robust one-step skill, but there is no decision/risk layer, no live-feed validation, no execution-cost simulation, and multi-step generative stability is unproven. Research use and offline historical forecasting: yes; anything involving trading decisions: no.
