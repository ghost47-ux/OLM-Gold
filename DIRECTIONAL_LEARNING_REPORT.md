# Directional Learning Report — Auxiliary Three-Class Brier Experiment

**Base:** commit `a11f2cb`, checkpoint `best_continued.pt`
(SHA-256 `21c86eb5b295f9be29e6e04d252f8c1f172265f6e9c2144c815c20ee2cf44928`, verified before use).
**This document answers §1–§9 of the directional-learning specification.**
Supporting artifacts: `artifacts/reports/directional_learning/` (diagnosis JSONs, per-arm evaluation) and `artifacts/multitask_continuation/runs/exp_dirbrier/` (both arms).

---

## 1. Diagnosis: why the signed mixture's conditional location is under-responsive

Full numbers in `signed_location_diagnosis_baseline.json` and `DIAGNOSIS.md`; summary:

| quantity (selection partition) | M5 (n=13,055) | M15 (n=4,341) |
|---|---:|---:|
| std of predicted conditional cc-mean across origins | 3.0e-5 | 4.8e-5 |
| std of actual cc outcomes | 1.11e-3 | 2.05e-3 |
| location under-response ratio | ~37× | ~43× |
| mean predicted aleatoric sd(cc) | 9.6e-4 | 1.6e-3 |
| Spearman corr(predicted cc-mean, actual cc) | +0.0005 | +0.027 |
| per-position norm of component-weight stds | 0.363 | 0.361 |

**Mechanism.** The predicted location moves 30–43× less than the outcomes vary; its correlation with the realized outcome is ≈ 0. Context-dependence is carried almost entirely by the mixture **weights** (they respond strongly — std ≈ 0.36 across origins — while component means barely move) and by **scale** (predicted sd(cc) ≈ the full outcome spread). There is no component collapse (pairwise component-mean distances 8–10e-5). P(up) varies with context (deciles 0.17→0.45 on M5), so the directional information that exists lives in the weights, not the location.

**No implementation bug.** Gradient norms of the joint NLL on real training batches are finite and non-zero on every path (signed means 240/338, logits 6.8e-3/1.3e-2, Cholesky 482/670, backbone hidden 3.0e-2/4.0e-2, wick nets 1.9/2.2, task-head weights 6.8/9.4 for M5/M15); there is no stop-gradient, no detached target, no saturated non-linearity in the signed path. The weakness is statistical: the likelihood's mean-gradient is the residual `(x−μ)/σ²`, which for a low-SNR target is nearly unbiased noise, and the likelihood alone contains no term that rewards calibrated directional class probabilities.

## 2. The auxiliary objective (math)

For one bivariate-normal signed component (μ_k, Cholesky L_k) and projection `s = a·(g,b)`,
`s` is normal with mean `a·μ_k` and sd `||L_k^T a||_2` (marginals of `L L^T`, exact). The three class
probabilities of a component come from the normal CDF with the documented flat tolerance `|log ret| ≤ 2e-4`;
the mixture probabilities are the weight-weighted combination. The per-position loss is the mean of two
three-class Brier scores, one on candle polarity (`a=(0,1)`, via `b`), one on close-to-close direction
(`a=(1,1)`, via `g+b`); labels are derived from de-normalized targets with the same tolerance:

    L_dir = 0.5 · [ Brier(p_body, y_body) + Brier(p_cc, y_cc) ],   Brier(p, y) = Σ_c (p_c − y_c)²

    L_total = L_NLL + λ · L_dir          (per task; task weights unchanged at 0.5/0.5)

The quantity is differentiable end-to-end through μ_k and L_k — no detach, no point-mean shortcut, no
reparameterization of the existing distribution. Implementation: `olm/multitask/directional_loss.py`.
The original encoded-candle NLL, the structured heads, the Jacobian correction, and the wick factorization
are untouched; `direction_weight=0.0` (the new default) reproduces the previous objective exactly
(tested bitwise, see §4).

## 3. Frozen λ

Measured gradient-norm ratios ∇L_dir/∇L_NLL on real training batches (8 per task) at the starting checkpoint:

| | signed means | signed logits | signed Cholesky | backbone hidden | task-head weights |
|---|---:|---:|---:|---:|---:|
| M5 | 0.273 | 0.125 | 0.177 | 0.234 | 0.190 |
| M15 | 0.235 | 0.086 | 0.086 | 0.228 | 0.146 |

**λ = 0.25, frozen before the experiment**: the auxiliary then contributes ≈ 6.8 % (M5) / 5.9 % (M15) of
the NLL gradient on the signed means and ≈ 5.7–5.9 % on the backbone — inside the required 5–10 % band.
The auxiliary's per-step loss values are logged in `steps.jsonl` (`dir_m5`, `dir_m15`).

## 4. Tests (all pass; full suite 113 + 8 = 121 passed)

`tests/test_directional_loss.py`:
1. class probabilities sum to 1 and lie in [0,1] (polarity and close-to-close);
2. analytic probabilities match a 20,000-draw Monte-Carlo of the model sampler (atol 0.016);
3. flat tolerance is the documented 2e-4 and behaves consistently at the band edge;
4. gradients reach signed means, logits, Cholesky and the backbone representation (head-shaped fixture where the signed parameters are linear in the hidden state, like the real `signed_net`), all finite;
5. `direction_weight=0` reproduces the existing objective (combined loss is bitwise the NLL);
6. the NLL of the same output is bitwise identical before/after evaluating the auxiliary (no in-place mutation; the price-space Jacobian path is untouched);
7. increasing a component's b-mean moves P(bullish) up and P(bearish) down (correct sign);
8. masked mean reduces to the unmasked mean and is differentiable.

## 5. Two-arm controlled experiment

**Protocol.** Both arms start from the same hash-verified checkpoint (`21c86eb5…`), same seed/data/order,
teacher forcing only, authorized train partition only, 1,500 s active optimizer budget each, LR warm-up
30 s → 2e-5, cosine to the 5e-6 continuation floor, validation on the selection partition every 300 s.
Arm control: `--direction-lambda 0`. Arm experimental: `--direction-lambda 0.25`.
Run dirs: `exp_dirbrier/control_20261203T124606Z` and `exp_dirbrier/dirbrier_20261203T124606Z`
(both contain the starting checkpoint copy and its SHA-256 in the manifest).

**Selection-partition results** (lower NLL/Brier is better; baseline = starting checkpoint):

| metric | baseline | control (λ=0) | experimental (λ=0.25) |
|---|---:|---:|---:|
| mean NLL (selection score) | −25.1273 | **−25.1917** | −25.1765 |
| M5 NLL | −25.5012 | −25.5534 | −25.5414 |
| M15 NLL | −24.7534 | −24.8299 | −24.8116 |
| M5 Brier P(cc up) | 0.2195 | **0.2189** | 0.2191 |
| M15 Brier P(cc up) | 0.2330 | **0.2325** | 0.2329 |
| M5 Brier P(bullish) | 0.2198 | **0.2192** | 0.2194 |
| M15 Brier P(bullish) | 0.2331 | **0.2324** | 0.2330 |
| M5 ternary log loss (body) | 1.005 | **0.9993** | 1.0010 |
| M15 ternary log loss (body) | 0.967 | **0.9575** | 0.9597 |
| M5 body argmax acc | 0.4405 | 0.4422 | 0.4441 |
| M15 body argmax acc | 0.4644 | **0.4727** | 0.4704 |
| M5/M15 CRPS | 1.5928 / 2.7880 | 1.5883 / 2.7792 | 1.5918 / 2.7883 |
| M5/M15 coverage_90 | 0.770 / 0.756 | 0.776 / 0.763 | 0.774 / 0.766 |

**Location responsiveness after training** (cc-mean spread across origins, selection partition):

| | baseline | control | experimental |
|---|---:|---:|---:|
| M5 | 3.02e-5 | 3.46e-5 | 3.19e-5 |
| M15 | 4.79e-5 | 5.28e-5 | 5.29e-5 |
| Spearman corr(mean cc, actual cc) M5 | +0.0005 | +0.0039 | +0.0063 |
| M15 | +0.0265 | +0.0299 | +0.0285 |

## 6. Verdict against the predeclared criteria

- **No NLL regression:** satisfied — the experimental arm improved NLL (−25.1765 vs −25.1273), as did the control.
- **No bearish-regression:** satisfied — M5 predicted-bearish count rose 2,574→2,859 (argmax) and M5 body balanced accuracy improved 0.4382→0.4400; M15 balanced accuracy moved −0.0039 (within noise, n=4,341).
- **Calibration improvement beyond the control arm:** **not met.** Every directional metric of the experimental arm is within one standard error of the control arm (Brier differences ≤ 5e-4 with n = 13,055 / 4,341; SE ≈ 3.6e-3), and ternary log losses are slightly *worse* than control. The auxiliary consumed ≈ 6 % of the gradient budget and produced no directional gain attributable to it; the modest directional gains both arms show over the baseline (Brier −0.0005, ternary −0.006) are explained by 25 more minutes of NLL training, which the control arm obtained for free.

**Decision recorded here:** `direction_weight` therefore stays at its default `0.0` — the auxiliary module, its tests, and its logging remain in the codebase but are disabled. The directional weakness (§1) is unchanged; the likelihood-only objective continues to hedge location through mixture weights and scale.

## 7. Checkpoints and hashes

| artifact | SHA-256 |
|---|---|
| `best_continued.pt` (starting point, original preserved) | `21c86eb5b295f9be29e6e04d252f8c1f172265f6e9c2144c815c20ee2cf44928` |
| control arm `best_continued.pt` | `eb57c83e9c747a514c8b297832533ecb8c23ec068a2d7bea693f9adb874967fa` |
| experimental arm `best_continued.pt` | `03d216e0ca7389b0a36d8e48258eb2d02c041c493c8522247420923fcf5f1451` |

Neither arm's checkpoint is adopted as the project checkpoint: both are retained as experiment evidence under `artifacts/` (gitignored), with manifests inside each run dir.

## 8. Remaining weaknesses (measured, unchanged)

1. Conditional location of the signed mixture still moves ~30–40× less than outcomes vary; a 25-minute budget at the required 5–10 % gradient share cannot fix a statistical signal deficit of this size. Raising λ beyond the specified band or extending the budget would need new authorization.
2. Exact-zero atom overprediction on M15 wicks (predicted 0.10–0.12 vs actual 0.064–0.085) — untouched by this phase.
3. Free-run volatility clustering remains shallower than actual (|r| autocorrelation 0.25 vs 0.34); too few flat candles generated (0.25 vs 0.31).
4. Cumulative free-run directional information still decays to the no-feature level by h≈4–6 M5 / 8–12 M15 candles.

## 9. Disclosures

- All diagnostics and evaluations in this phase used only the labelled development partitions (train + validation-selection) with the established protocols; the sealed test partition was never read, used for selection, or touched by any script.
- The diagnostic and evaluation scripts are deterministic given their seeds (11 / default) and recorded in the JSON manifests; no external training process was running during either arm (both arms ran sequentially, single process, `OMP_NUM_THREADS=8`).
- The one deviation from a clean single run: the first experimental launch crashed at step 0 with a shape error in the not-yet-hardened auxiliary (windowed vs flattened mixture tensors); the module was fixed, re-tested, and the arm relaunched from the same hash-verified starting checkpoint into a fresh run dir. The control arm was unaffected (it never evaluates the auxiliary).
- Per-step auxiliary values for the experimental arm: mean dir Brier 0.6166 (M5) alongside mean NLL −26.50 in the same log (`steps.jsonl`).
