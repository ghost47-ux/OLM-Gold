# Architecture

## 1. Current scope

OLM-Gold currently models two independent next-candle distributions, one for M5 and one for M15, on the same historical XAU/USD stream. They are not separate models: a single shared Transformer backbone produces representations for both tasks, and each task has its own adapter and mixture-density head.

```
            shared historical encoders
                 /            \
          M5 adapter      M15 adapter
              |                |
         M5 head           M15 head
              |                |
      p(C_{t+1}|...)     p(C_{t+1}|...)
```

There is **no parent-child prediction dependency** and **no parent-child aggregation loss** in the current objective. An M15 target is never supplied to the M5 decoder, and an M5 child is never supplied to the M15 decoder.

## 2. Sequence and teacher forcing

For either task, a training window contains `W` actual input candles and `W` one-step targets:

```
inputs   = x[a], x[a+1], ..., x[a+W-1]
targets  = x[a+1], x[a+2], ..., x[a+W]
```

Therefore for every in-window position j, target[j] == input[j+1]. The hidden state at input position j predicts the actual candle at j+1; at the next position the model receives that actual candle as teacher forcing. The final target is the candle immediately after the window.

Training uses dense blocks, not one sparse window per target. A block of L targets starting at target index s consumes inputs s-1 .. s+L-2 and predicts targets s .. s+L-1. The block is shifted by exactly one candle and target runs do not overlap. A final partial block is padded and masked. This makes each eligible weekday target contribute once per epoch while amortising context-encoding cost. Blocks whose required historical inputs do not exist are excluded and counted in data_audit.json.

The H1 and H4 context tokens are chosen at the **first input timestamp**, not at each target timestamp and not from the completed future window. This guarantees that context is historical for every prediction in the sequence.

## 3. Candle encoding

For previous close `PC` and candle `(O, H, L, C)`:

```
g = ln(O / PC)
b = ln(C / O)
u = ln(H / max(O, C))
d = ln(min(O, C) / L)
```

`g` and `b` are unconstrained. `u` and `d` are non-negative and are mapped to unconstrained coordinates by an inverse softplus:

```
a_u = log(exp(u + eps) - 1)
a_d = log(exp(d + eps) - 1)
```

Decoding clamps at zero only after the softplus. The Jacobian `-log sigmoid(a)` per wick is available for candle-space diagnostics. The Gaussian reference trains on standardized model coordinates. The structured head instead trains on the raw coordinates `(g, b, u, d)`, with `u >= 0` and `d >= 0`; price-space metrics decode predictions and actuals with the same normalizer (Gaussian) or with no normalizer (structured).

## 4. Shared backbone and independent heads

- `CandleEncoder`: project the four candle coordinates to `d_model`.
- `TemporalEncoder`: project the 14 clock/session features.
- Timeframe embedding: one embedding for M5 and one for M15.
- Static H1/H4 context encoders with their own normalizers and clock features.
- Causal pre-LN Transformer with sinusoidal positions, residual blocks, GELU feed-forward and dropout.
- Task adapters: independent linear projections for the M5 and M15 token streams.
- Task heads: independent K-component densities. The Gaussian reference is a 4-D Gaussian mixture with a location, full Cholesky covariance and mixture logit (14 numbers per component; Student-t adds one degrees-of-freedom parameter). The structured head factors `p(g,b,u,d|h) = p(g,b|h) p(u|g,b,h) p(d|g,b,u,h)`: a full-covariance bivariate Gaussian mixture for signed `(g,b)` and conditional hurdle-Gamma mixtures for positive `u` and `d`.

The shared parameters are the encoders, temporal projection, timeframe embedding and Transformer trunk. Adapters and heads are task-specific. Both task losses update the shared trunk, which is the intended transfer mechanism.

## 5. Objective

```
L_task = mean -log p_task(target | inputs, H1, H4)
       + crps_weight * mean CRPS_task
L_total = 0.5 * L_M5 + 0.5 * L_M15
```

Each task term is normalized by its number of valid masked targets, so unequal M5/M15 block counts do not silently reweight a task. The CRPS weight is 0.10 and CRPS is the exact coordinate-wise Gaussian-mixture CRPS, not a sampled approximation. One optimizer and one scheduler step update the combined graph. The trainer probes both task gradients before the combined backward to report shared-gradient norms, their cosine and cross-head gradients. Cross-head gradients are exactly zero because the heads are disconnected except through the shared trunk; task imbalance is handled by equal task weights and normalized losses, not by a consistency loss.

## 6. Data contract

- Current windows are labelled by target timestamps so that no target crosses a split boundary.
- Weekday-only primary training and validation; raw weekend rows remain in the source and are not filled or synthesised.
- Chronological train/validation/test boundaries come from the frozen data manifest; a 60-minute embargo separates splits.
- Normalizers are fit only on each resolution's training rows. H1/H4 have their own normalizers.
- The test split is sealed: no architecture selection, early stopping, calibration or threshold tuning reads it.

## 7. Probability families

### Gaussian mixture

`K=4`, full covariance via `scale_tril = diag(softplus(raw_diag) + min_scale) + strictly_lower(raw)`. The diagonal floor prevents singular covariance. This is the **likelihood reference** and retains the encoded-coordinate density/Jacobian. It is no longer the primary development candidate; the structured hurdle-Gamma head is primary (see `FINAL_REPORT.md`).

### Structured signed + hurdle-Gamma head

This is the correct-support alternative to the 4-D Gaussian. `(g,b)` is a full-covariance bivariate Gaussian mixture. The wick coordinates are raw non-negative `u,d`; each conditional density is a hurdle-Gamma mixture with an exact-zero point mass and positive Gamma components:

```
p(u|g,b,h) = pi0(g,b,h) * delta_0(u)
           + (1 - pi0(g,b,h)) * sum_k w_k(g,b,h) Gamma(u; shape_k, rate_k)
p(d|g,b,u,h) = pi0(g,b,u,h) * delta_0(d)
             + (1 - pi0(d)) * sum_k v_k(g,b,u,h) Gamma(d; shape_k, rate_k)
```

The Gamma shape is `min_shape + softplus(raw)`, so the density can concentrate mass near zero, which is where small wicks live. `d` is evaluated conditional on the observed `u`. The likelihood is a density on raw `u,d`, so it requires no softplus Jacobian; the price-space likelihood adds only `log O + log H + log L + log C`. The zero point mass is evaluated at `u <= 1e-7`; that floor is a numerical support boundary, not a clamp on sampled prices or wicks. Sampling converts the positive draws to model coordinates with `a = log(expm1(u + 1e-8))` before decoding.

### Multivariate Student-t mixture

Each component uses the same Cholesky scale matrix and a learnable degrees-of-freedom parameter `df > 2.05`. The log density is

```
log N(x; mu, L L^T) - 0.5 * (df + D) * log1p(mahalanobis / df) + normalization(df)
```

with the appropriate Student-t normalizer. Sampling uses a Gamma draw for the chi-square divisor. A numerical cap (`2.5`) is applied to the scale multiplier **only during diagnostic sampling**, never to the likelihood, to keep a single near-zero chi-square draw from producing a meaningless trillion-dollar diagnostic interval.

## 8. Validation and selection

Validation is one-step teacher-forced only. No free-running rollout training and no scheduled sampling are used. Checkpoint selection uses mean validation **common-measure** NLL:

```
score = 0.5 * (NLL_common_M5 + NLL_common_M15)
```

The common measure scores `(g,b)` on the same continuous measure for both heads, then decomposes each wick into the exact `W <= 1e-7` event plus the conditional positive density. The positive density is the original unconditional positive density and already integrates to `1 - P(event)`; it must **not** be multiplied by another `(1 - event)` factor. The encoded-coordinate NLL is retained as `nll`/`nll_encoded_candle` but is not comparable across heads. Sample CRPS, price-space CRPS, coverage, width and PIT are reported for diagnosis, not used to pick the checkpoint. The earlier combined sample-CRPS/coverage score was rejected after a rare wick draw selected an early, worse-likelihood checkpoint.

Validation is split chronologically into selection, calibration_fit and calibration_assess target sets with zero target overlap. Checkpoint selection uses only selection; calibration factors are fitted only on calibration_fit and assessed only on calibration_assess. The test split remains sealed.

## 9. Covariance calibration

Calibration is fitted on calibration_fit and assessed on calibration_assess. It is mean-preserving: component locations, wick means and mixture weights are unchanged. For the Gaussian/structured signed covariance, each Cholesky row is multiplied by a per-coordinate factor; if the original covariance is Sigma = L L^T and D = diag(factors), the calibrated covariance is D Sigma D. For the structured hurdle-Gamma, shape is divided by `s^2` and the rate is recomputed from the unchanged mean, so the wick mean is preserved and only its variance changes. This is a variance/interval calibration, not a change of variable, so no log-Jacobian is applied. It preserves positive-definite Cholesky structure but intentionally changes marginal scales and correlations, so joint scores are recomputed rather than assumed.

The earlier affine variant also scaled component locations about the mixture mean. It made a coordinate-wise affine transform mathematically exact but degraded held-out NLL substantially on both seeds, so it was rejected.

**Status after the 2026-12-01 likelihood corrections:** the old calibration factors above were fitted under the old encoded/price scoring and are retained only as experiment history. They are not applied to the final reported scores. The final evaluation reports uncalibrated coverage and widths. Any future calibration must be refitted on `calibration_fit` and assessed on `calibration_assess`; it must never use the test split.

## 10. Historical hierarchy (obsolete)

The `olm/models/olm.py` parent-child implementation and the hierarchy docs/checkpoints are retained only as research history. Its M5 decoder was conditioned on a completed M15 parent, which supplied future information to the child and makes its M5 results unsuitable as evidence for clean independent M5 skill. Do not use that checkpoint for the current model claims.

## 11. Corrected 2026-12-01 likelihood audit

The current implementation fixes two defects that invalidated earlier likelihood comparisons:

1. **Price Jacobian sign.** The coordinate map `(g,b,u,d)->(O,C,H,L)` contributes `+log O + log H + log L + log C` to the price NLL, plus `logsigmoid(a_u)+logsigmoid(a_d)+log(std_u)+log(std_d)` for the Gaussian encoded head. The old code subtracted Jacobians. `scripts/audit_likelihood.py` checks the determinant against the closed form and checks the price NLL against a manual calculation.
2. **No second hurdle factor.** In the common measure, the positive wick branch is the original unconditional positive density. It already integrates to `1 - P(event)`. Adding or subtracting `log(1 - event)` normalizes it twice and artificially improves both heads. This factor has been removed; `COMMON_ZERO_EPS=1e-7`.

Checkpoint selection now uses the common NLL. The structured head is the primary development candidate; the Gaussian is the likelihood reference. `FINAL_REPORT.md` contains the final three-seed assessment numbers, the corrected range diagnostics and the limitations (atom overprediction, under-covered extreme tails, M15 high-volatility width, no test/free-running/weekend evidence).
