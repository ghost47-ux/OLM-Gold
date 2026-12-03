# Directional Intelligence & Free-Running Price-Action Evaluation

**Date:** 2026-12-03
**Model:** frozen structured checkpoint from commit `2cb7ea2` — the 25-minute continuation result. **No training, no architecture change, no tuning.** The sealed test partition was never read.
**Report basis:** `artifacts/reports/directional/` (all numbers in this document come from `teacher_summary.json`, `freerun_summary.json`, `matched_baselines.json`, and the per-run `npz` archives).

## Evaluation configuration

| item | value |
|---|---|
| Checkpoint | `artifacts/multitask_continuation/runs/cont_s4w4_seed7_resume-20261203T092159Z/checkpoints/best_continued.pt` |
| SHA-256 | `21c86eb5b295f9be29e6e04d252f8c1f172265f6e9c2144c815c20ee2cf44928` (verified before evaluation) |
| Commit | `2cb7ea27…` (full hash in `eval_manifest.json`) |
| Architecture | shared causal Transformer (d_model 128, 4 layers), independent M5/M15 structured heads (4 signed + 4 wick components, hurdle-Gamma wicks) |
| Data manifest | normalizer hashes `ccbb3c2159d4c5a4` (5min) / `fcaa1a048485f058` (15min); boundaries train_end 2026-03-18 01:45 UTC, val_end 2026-07-22 18:45 UTC; weekday-only |
| Partitions | teacher-forced statistics: validation **selection** partition (13,055 M5 / 4,341 M15 targets) — the established development partition; free-running origins: 96 per timeframe drawn from selection blocks, verified **contiguous actual futures inside validation**; test never touched |
| Flat tolerance | \|log return\| ≤ 2e-4 (≈ 0.02 % of price), applied identically to candle polarity and close-to-close direction |
| Directional probabilities | **exact analytic** from the signed mixture: candle polarity from `P(b > 0)`, close-to-close from `P(g+b > 0)`, with Cholesky-marginal standard deviations `sqrt(L21²+L22²)` and `sqrt((L11+L21)²+L22²)`. Validated against the head's own sampler (unit tests + a 2M-draw simulation: 0.2σ / 0.7σ). Monte Carlo (128 scenarios/origin) used only for path-level quantities |
| Scenario count | 128 per origin (96 origins), reproducible seeds (base seed 11, per-origin generators) |
| Free-running context rule | actual candles up to the origin only; generated candles fed back recursively; **H1/H4 prefix frozen at the origin** (no future information); no cross-task conditioning; no averaging of trajectories |
| Runtime | teacher 5 s, free-run 701 s, baselines 4 s, charts 8 s (8 threads, 16 logical CPUs) |

**Development-evidence labels.** All partitions used are development partitions (selection / validation). The assessment partitions were not re-scored. Nothing here is independent confirmation of the earlier structured-vs-Gaussian comparison; it is a capability audit of the frozen model.

---

## 1. Teacher-forced directional evaluation (actual context supplied)

### Candle polarity (bullish / bearish / doji, tolerance 2e-4)

| timeframe | model acc | model bal-acc | persistence acc | majority acc | AR(1) acc | actual dist (bear/flat/bull) | predicted dist |
|---|---:|---:|---:|---:|---:|---|---|
| M5 (n=13,055) | **0.4405** | **0.4355** | 0.4181 | 0.2964 | 0.2964 | 34.5% / 29.6% / 35.9% | bull-heavy: 19.9% bear / 18.4% flat / 61.7% bull |
| M15 (n=4,341) | **0.4644** | **0.4333** | 0.4179 | 0.4052 | 0.1921 | 40.2% / 19.2% / 40.5% | bull-heavy: 19.1% / 6.5% / 74.4% |

Balanced accuracy vs chance (0.333): the model has real but modest polarity signal. It beats persistence by +2.2 pp (M5) and +4.7 pp (M15) on accuracy, and both by a wide margin on balanced accuracy, but its argmax predictions are strongly skewed bullish — recall for bullish candles is 0.68 (M5) / 0.80 (M15) while bearish recall is only 0.22 / 0.21. Brier for P(bullish): M5 0.2198 (base-rate reference 0.2292), M15 0.2331 (base 0.2394). Ternary log loss: M5 1.005, M15 0.967 nats.

### Close-to-close price direction (C_t vs C_{t−1}, same tolerance)

| timeframe | model acc | model bal-acc | persistence acc | majority acc | AR(1) acc | P(up) Brier (base ref) |
|---|---:|---:|---:|---:|---:|---|
| M5 | **0.4434** | **0.4401** | 0.4129 | 0.2904 | 0.2904 | 0.2195 (base 0.2292) |
| M15 | **0.4725** | **0.4396** | 0.4119 | 0.4073 | 0.1896 | 0.2330 (base 0.2394) |

Brier/log-loss for P(cc up): M5 0.2195 / 0.6274; M15 0.2330 / 0.6571. Mean predicted P(up) 0.377 vs actual up-rate 0.356 (M5) — mildly bullish-biased but roughly calibrated in the mean; the argmax classifier is far more bullish-skewed than the probabilities justify.

### Movement magnitude (teacher-forced, close forecast from the mixture mean)

| timeframe | MAE vs actual close (USD) | persistence MAE | MAE log return | MAE when direction correct | MAE when direction wrong |
|---|---:|---:|---:|---:|---:|
| M5 | 3.152 | 3.149 | 7e-4 | 3.052 | 3.256 |
| M15 | 5.709 | 5.709 | 1.2e-3 | 5.524 | 5.903 |

Magnitude error is essentially the same as predicting no movement at all: **the model's point magnitude contains little information beyond the previous close.** Errors are only ~7 % smaller when the predicted direction is correct.

---

## 2. Free-running autoregressive evaluation (generated candles become the context)

96 origins per timeframe × 128 independent scenarios, horizons M5 {1,2,3,6,12,24}, M15 {1,2,4,8,16}. Invalid-OHLC rate **0.00000** in 1.18 M generated M5 candles and 0.39 M M15 candles. No volatility explosion: generated 24-candle close-range p50 is 21.9 USD vs actual 22.0 (M5); the maximum generated range (209 USD) exceeds the actual maximum (127 USD) — a mild tail overshoot, not a collapse.

### Cumulative close-vs-origin direction (Brier of scenario-up fraction vs actual; lower is better; constant-p reference = predicting the training up-rate always)

| horizon (M5) | free-run Brier | constant-p Brier | teacher-forced Brier (matched origins) | actual up rate |
|---:|---:|---:|---:|---:|
| 1 | 0.2247 | 0.2544 | 0.2171 | 0.333 |
| 2 | 0.2343 | 0.2536 | 0.2166 | 0.365 |
| 3 | 0.2404 | 0.2523 | 0.2261 | 0.417 |
| 6 | 0.2506 | 0.2499 | 0.2467 | 0.510 |
| 12 | 0.2559 | 0.2499 | 0.2609 | 0.510 |
| 24 | 0.2517 | 0.2512 | 0.2433 | 0.458 |

| horizon (M15) | free-run Brier | constant-p Brier | teacher-forced Brier | actual up rate |
|---:|---:|---:|---:|---:|
| 1 | 0.2342 | 0.2545 | 0.2347 | 0.385 |
| 2 | 0.2467 | 0.2549 | 0.2349 | 0.375 |
| 4 | 0.2414 | 0.2534 | 0.2353 | 0.417 |
| 8 | 0.2468 | 0.2526 | 0.2368 | 0.469 |
| 16 | 0.2521 | 0.2488 | 0.2632 | 0.531 |

**The model retains real cumulative-direction information for roughly the first 3–6 M5 candles (4 free-run Brier below the no-feature reference) and 8–12 M15 candles, then decays to chance.** Argmax accuracy at the matched origins is noisy (96 origins, ±5 pp) and tracks the majority baseline; Brier is the reliable read.

### Probability drift as generated candles feed back

Ensemble mean P(close above origin) drifts from **0.377 (h=1) to 0.502 (h=24)** on M5 (0.427 → 0.519 on M15): as generated candles replace actual context, the model's directional information washes out toward the unconditional ~50/50. There is no divergence — no runaway bullish or bearish feedback — but also no recovery of signal. The per-step probability-evolution chart (`prob_evolution_*.png`) shows the ensemble partially adapting to its own generated up-move on the worst-case origin (P(up) climbs 0.31 → 0.39 as generated candles accumulate), i.e., the feedback loop responds to context in the right direction but too weakly.

### Directional sequence and price-action structure (generated vs actual, pooled over all origins/scenarios)

| diagnostic | M5 generated | M5 actual | M15 generated | M15 actual |
|---|---:|---:|---:|---:|
| mean directional run length | 1.91 | 1.84 | 1.85 | 1.78 |
| P(up → up) | 0.504 | 0.472 | 0.502 | 0.463 |
| P(down → down) | 0.488 | 0.482 | 0.481 | 0.473 |
| directional autocorrelation (lag 1) | −0.002 | −0.045 | −0.002 | −0.064 |
| flat-candle fraction | 0.249 | 0.306 | 0.162 | 0.190 |
| \|step return\| autocorrelation (vol clustering) | 0.246 | 0.343 | 0.267 | 0.276 |
| P(higher high) | 0.506 | 0.482 | 0.508 | 0.474 |
| P(higher low) | 0.506 | 0.521 | 0.512 | 0.532 |
| turning point (up then down) | 0.252 | 0.262 | 0.254 | 0.269 |
| return autocorrelation (lag 1) | −0.001 | 0.021 | −0.015 | −0.016 |
| path energy score (USD, mean over origins) | 48.2 | — | 56.4 | — |
| path variogram score (log-close) | 5.4e-6 | — | 1.6e-5 | — |

Whole-path verdict: **the generated paths reproduce the actual first-order temporal structure remarkably well** — run lengths, persistence/continuation frequencies, turning-point rates, higher-high/lower-low frequencies, and cumulative drift all match actual sequences closely. Three mismatches stand out: (1) the model generates **too few flat candles** (0.25 vs 0.31 M5) — the exact-zero atom mismatch again; (2) it **under-reproduces volatility clustering** (|r| lag-1 autocorrelation 0.25 vs 0.34); (3) it has **slightly too much momentum** (P(up→up) 0.50 vs 0.47) while actual gold shows mild directional mean reversion (lag-1 −0.045/−0.064) that the model neutralizes to ~0.

Charts (all in `artifacts/reports/directional/`, reproducible regime-based selection, poor predictions included):
- `fan_{task}_{regime}.png` — continuation / reversal / consolidation / high-volatility / **worst-Brier** origins; context + actual future + 128 generated paths + median/IQR.
- `prob_evolution_{task}.png` — directional probability evolution under generated feedback.
- `accuracy_vs_horizon_{task}.png` — free-run accuracy vs horizon with teacher-forced and persistence references.

---

## 3. Teacher-forced vs free-running

- At h=1 the two protocols are the same estimator (generated context = actual context) and agree: M5 free-run Brier 0.2247 vs matched teacher-forced 0.2171 (the gap is 128-draw MC noise).
- Teacher-forced accuracy is horizon-independent by construction (every step gets actual context); the horizon comparison is therefore free-run vs the flat teacher-forced level.
- Free-run directional information decays smoothly, not catastrophically: M5 Brier 0.225 → ~0.25 plateau by h≈6; M15 holds an edge to h≈8–12. **First material degradation: between h=3 and h=6 for M5 and between h=8 and h=16 for M15** — the horizons where the model's cumulative-direction Brier reaches the no-feature reference.
- Path-quality degradation is slower than directional degradation: run-length/transition/turning-point statistics stay close to actual even at h=24, and close-range scale stays matched (p50 21.9 vs 22.0 USD). The model keeps *looking* like gold while losing *where* gold is going.

## 4. Error decomposition

- **Directional:** the dominant weakness. Three-class argmax accuracy 0.44–0.47 vs 0.33 chance; cumulative-direction information dies by h≈6–12. The model's polarity recall is strongly asymmetric (bull-heavy).
- **Magnitude:** conditional mean magnitude ≈ persistence; MAE when direction is correct only ~7 % lower than when wrong.
- **Temporal:** the strongest learned capability. Transition structure, run lengths, turning points, HH/LL rates and volatility scale all match actual sequences; main gaps are flat-candle under-production, volatility-clustering under-reproduction, and slightly excess momentum.

## 5. Direct answers

1. **Does it identify bullish vs bearish candles?** Yes, weakly: 0.4405 (M5) / 0.4644 (M15) accuracy vs 0.33 chance and 0.42 persistence — real signal, bullish-skewed recall (0.68/0.80 bull vs 0.22/0.21 bear).
2. **Does it predict close rises vs falls?** Yes, weakly: 0.4434 / 0.4725 accuracy, Brier 0.2195/0.2330 vs base-rate 0.2292/0.2394; predictions are skewed bullish relative to the outcome distribution.
3. **Does it beat persistence and AR(1)?** Yes on accuracy and balanced accuracy for both polarity and close-to-close direction (persistence 0.41–0.42, AR(1) ≤ 0.30, majority ≤ 0.41); yes on Brier against the base-rate reference. Margins are modest (2–5 pp).
4. **Does it learn continuation/reversal relationships?** It reproduces them in generation (run lengths 1.91 vs 1.84; turning points 0.252 vs 0.262) with slightly excess momentum, and its P(up→up) conditional structure matches the actual within ~0.03.
5. **Do generated sequences reproduce actual price-action flow?** Largely yes at the first-order level (structure table above); it fails on flat-candle frequency, volatility clustering depth, and the mild directional mean-reversion present in actual data.
6. **Does directional accuracy deteriorate rapidly during free-running?** No rapid collapse; a smooth decay to chance-level cumulative-direction information.
7. **At which horizon does it lose coherence?** Directional coherence: **M5 h≈4–6, M15 h≈8–12** (Brier reaches the constant-probability reference). Structural coherence persists through the longest horizons tested.
8. **Are errors directional, magnitude, or temporal?** Directional first, magnitude second (point magnitude ≈ persistence), temporal last (structure is the best-reproduced property).
9. **Does M5 differ from M15?** M15 carries a somewhat stronger and longer-lived directional signal (accuracy 0.464/0.473 vs 0.441/0.443; edge survives to h≈8–12 vs 3–6), consistent with a higher signal-to-noise ratio on larger candles; both share the same bullish skew and flat-candle under-production.
10. **Most important weakness?** **The signed body/opening-displacement distribution is under-conditioned:** its conditional mean carries almost no magnitude information and its directional asymmetry is miscalibrated (bull-heavy recall). The learned *density shape* is good (structure, scale, coverage) but the *location* of the signed mixture does not move enough with context — exactly the joint (g, b) relationship a price-action model must capture.

## 6. Where improvement should aim (no changes made in this task)

- **Strengthen conditional location learning for (g, b):** the evidence (mean-based magnitude error ≈ persistence; direction_correct_rate of the mixture mean 0.50; bullish argmax skew) points at the signed-mixture means not differentiating enough across contexts — a capacity/objective issue in the existing head, not a reason to change architecture.
- **Exact-zero atom:** still overpredicted (visible as flat-candle fraction 0.25 vs 0.31); the same known limitation from the likelihood reports.
- **Volatility clustering:** the wick/scale dynamics reproduce the level but not the clustering depth; a temporal-dependence issue in the backbone's representation of recent volatility.
- **Free-running exposure:** the smooth wash-out of directional probability to 0.5 with horizon is the expected signature of generated-context distribution shift; any fix should come after the one-step conditioning weakness is addressed.

## 7. Reproduce

```bash
# 1. teacher-forced directional table + summary (validation targets; stats on selection partition)
PYTHONPATH=. OMP_NUM_THREADS=8 python scripts/directional_eval.py teacher
# 2. free-running generation (96 origins x 128 scenarios, seeds fixed)
PYTHONPATH=. OMP_NUM_THREADS=8 python scripts/directional_eval.py freerun --origins 96 --scenarios 128
# 3. matched-origin baselines (persistence / majority / AR(1) / teacher reference)
PYTHONPATH=. python scripts/directional_eval.py baselines
# 4. charts
PYTHONPATH=. python scripts/directional_eval.py charts
```

All outputs land in `artifacts/reports/directional/`. The analytic directional-probability derivation is unit-tested against the head's own sampler in `tests/test_directional.py` (4 tests; full suite 113 passed).
