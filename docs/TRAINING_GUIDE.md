# Training Guide

This guide covers the current independent M5/M15 multi-task OLM. The old hierarchy CLI is retained only for audit history.

## 1. Environment

    py -3.13 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
    .\.venv\Scripts\python.exe -m olm verify-environment --json

CPU PyTorch is supported. The primary run used four threads; the benchmark used two.

## 2. Data and coverage

The frozen manifest is data/manifests/prepared_XAU_USD.json. Raw staged rows after the frozen boundaries:

- M5: 172,304 train / 36,465 validation / 36,465 test
- M15: 57,791 / 12,156 / 12,155

Weekday rows are M5 157,647 / 26,112 / 26,097 and M15 52,707 / 8,704 / 8,699. Weekend raw rows are retained; they are not filled, interpolated or synthesized. The primary model is weekday-only. Weekend-open prediction is not implemented in this experiment.

The dense target audit is authoritative at artifacts/multitask_dense/data_audit.json:

- M5: 5,250 train blocks / 156,710 targets; 817 / 26,112 validation; 816 / 26,097 test.
- M15: 3,430 / 52,394; 545 / 8,704; 545 / 8,699.
- Duplicate targets: 0.
- Train coverage: 99.406% M5, 99.408% M15. The only exclusions are 936 M5 and 312 M15 targets with insufficient historical context. Validation/test coverage is 100%.

Provider-sourced training requires the authorization gate in .env (never committed):

    TD_MODEL_TRAINING_APPROVED=true

The CLI raises PermissionError for non-synthetic data when the gate is false. The manifest must record synthetic: false and source: twelvedata for real training. Do not bypass the gate.

## 3. Prepare

    $env:PYTHONPATH = "."
    .\.venv\Scripts\python.exe -m olm.multitask.cli prepare --data-root data --out-root artifacts/multitask_dense --train-stride 8 --val-stride 0

The audit records raw, weekday and dense-block counts. The train stride controls context sampling, not whether a target is trained: dense blocks cover every eligible weekday target once. Adjacent blocks may share context; they never share a target.

## 4. Dense geometry

Defaults:

    M5 window 32, M15 window 16
    H1 context 32, H4 context 16
    d_model 128, layers 4, heads 4, d_ff 384
    4 signed/encoded mixture components, full Cholesky covariance, min_scale 0.05
    M5 batch 32, M15 batch 16, eval batch 128, eval samples 256
    gradient clip 5.0

A dense block of L targets starting at s consumes inputs s-1 .. s+L-2 and predicts s .. s+L-1. The shift is exactly one candle. A final partial block is padded and masked, never filled with invented candles. H1/H4 context is indexed at the block's first input timestamp and is frozen for the block.

## 5. Train from a fresh initialization

    .\.venv\Scripts\python.exe -m olm.multitask.cli train --data-root data --out-root artifacts/multitask_corrected --run-name gauss_seed11 --train-stride 8 --epochs 8 --patience 99 --head-type gaussian --components 4 --covariance full --min-scale 0.05 --lr 0.0001 --warmup-steps 300 --min-lr-ratio 0.05 --grad-clip 5 --batch-size 32 --m15-batch-size 16 --eval-batch-size 128 --eval-samples 256 --crps-weight 0.10 --log-every 20 --diag-every 50 --checkpoint-every-steps 165 --threads 4 --seed 11

Structured variant (the required architecture):

    .\.venv\Scripts\python.exe -m olm.multitask.cli train --data-root data --out-root artifacts/multitask_corrected --run-name struct_seed11 --train-stride 8 --epochs 8 --patience 99 --head-type structured --signed-components 4 --wick-components 2 --signed-min-scale 1e-4 --crps-weight 0 --lr 0.0001 --warmup-steps 300 --min-lr-ratio 0.05 --grad-clip 5 --batch-size 32 --m15-batch-size 16 --eval-batch-size 128 --eval-samples 256 --log-every 20 --diag-every 50 --checkpoint-every-steps 165 --threads 4 --seed 11

Corrected primary is seed 11; seed 7 is the replication and, for the structured head, a pre-optimization-fix run (`signed_min_scale=1e-6`). Do not silently resume an old checkpoint after an objective or data-contract change. To resume deliberately:

    .\.venv\Scripts\python.exe -m olm.multitask.cli train ... --resume-from artifacts/multitask_corrected/runs/<run>/checkpoints/last.pt

### Loss and optimizer

    L_task = mean(-log p_task(target | inputs, H1, H4)) + crps_weight * mean(CRPS_task)
    L_total = 0.5 * L_M5 + 0.5 * L_M15

Each task term is normalized by its valid target count. One AdamW optimizer and one scheduler update the shared trunk and both heads. Every step performs both task forwards and backward through the shared graph; there is no separate M5/M15 model, no parent future conditioning and no consistency loss. The Gaussian reference trains with a 0.10 exact-CRPS auxiliary; the structured hurdle-Gamma head trains on its factorized likelihood with `crps_weight=0`.

### Gradient policy

Raw norms are logged before clipping. Corrected runs use threshold 5.0. This is a safety net, not the training mechanism, but it is still active: seed-11 Gaussian clip ratio reached 5.12 and structured reached 1.81. Structured spikes originate in the signed-GMM Cholesky output; `signed_min_scale=1e-4` reduced the maximum raw norm from about 96 (at `1e-6`) to 9, not to zero. Monitor raw_grad_norm, shared_grad_cosine, per-head and per-task shared norms in batches.jsonl.

## 6. Validation, selection and sealed test

Validation is split chronologically into disjoint target sets: selection (checkpoint choice), calibration_fit (factor fitting), calibration_assess (factor report). Counts:

- M5: 13,055 / 7,840 / 5,217 targets; 0 target overlap.
- M15: 4,341 / 2,624 / 1,739 targets; 0 target overlap.

Checkpoint selection uses mean validation **common-measure** NLL on selection only:

    score = 0.5 * (NLL_common_M5 + NLL_common_M15)

The common measure scores the signed body in one continuous measure and decomposes the wicks into the `W <= 1e-7` event plus the conditional positive density. The positive branch is the original unconditional positive density (it already integrates to `1 - P(event)`); do not apply another `(1-event)` factor. The old sample-CRPS/coverage score was rejected because rare wick draws could select an early, worse-likelihood checkpoint. Sample CRPS and price-space CRPS remain diagnostics; the encoded-coordinate NLL is not comparable across heads.

Evaluate raw validation:

    .\.venv\Scripts\python.exe -m olm.multitask.cli evaluate --data-root data --checkpoint artifacts/multitask_corrected/runs/<run>/checkpoints/best.pt --split val --partition calibration_assess --eval-samples 256 --threads 4

The CLI only accepts --split val. The test split is sealed; do not evaluate it until architecture, probability family, selection metric and calibration are frozen.

## 7. Probability calibration

Per-coordinate covariance factors are fitted on calibration_fit only and assessed on calibration_assess only. The transform is mean-preserving: component locations are unchanged, and each Cholesky row is multiplied by its coordinate factor, giving covariance D Sigma D. This preserves positive-definite Cholesky structure but intentionally changes marginal scales and correlations; joint scores are recomputed on the assessment block.

    .\.venv\Scripts\python.exe scripts/calibrate.py --checkpoint artifacts/multitask_corrected/runs/<run>/checkpoints/best.pt --out artifacts/reports/calibration_<run>.json --eval-samples 256 --threads 4

The utility chooses one factor per OHLC coordinate from a 16-value grid by coverage error, weighting 90% coverage first and 50% second, for three coordinate-descent rounds, and reports before/after NLL, CRPS, coverage and per-coordinate coverage.

**Historical status:** the old factors (Gaussian M5 [2.5, 1, 0.8, 0.8] / M15 [2.5, 1, 1, 1], structured M5 [1.35, 1, 0.9, 1] / M15 [1.35, 1, 1, 1]) were fitted under the old encoded/price scoring. They are not applied to the final `FINAL_REPORT.md` numbers, and their old aggregate coverage claims should not be presented as final. After the 2026-12-01 likelihood corrections, calibration must be refitted on `calibration_fit` before any calibrated claim. The final reported coverage/widths are uncalibrated.

An affine variant that also scaled component locations about the mixture mean was tested and rejected: it degraded held-out NLL without improving coverage. Do not fit calibration on test and do not reuse assess to tune factors.

## 8. Outputs

    artifacts/multitask_dense/
      data_audit.json
      runs/<run-name>-<timestamp>/
        batches.jsonl
        train_epochs.jsonl
        validation.jsonl
        status.json
        summary.json
        learning_curves.svg
        calibration.json
        checkpoints/best.pt, last.pt, epoch_XX.pt
        evaluation_calibration_assess.json

status.json is written atomically and may briefly be unavailable on Windows. Read batches.jsonl or validation.jsonl for progress. Learning curves are dependency-free SVG. The best checkpoint is selected by mean validation **common** NLL, not by the final epoch automatically.

## 9. Tests

    .\.venv\Scripts\python.exe -m pytest tests\test_multitask.py -q
    .\.venv\Scripts\python.exe -m pytest -q

The multitask suite covers next-candle shift, absence of a parent key, weekday filtering, causal-prefix isolation, dense coverage and duplicate detection, positive-support wicks, CRPS against a closed form, probability normalization, gradient isolation, calibration disjointness, checkpoint config and reconstruction. Run the full offline suite before publishing metrics.

## 10. Current limitations

- Marginal 90% coverage is close to nominal for the final structured head (0.859-0.860), but the joint four-dimensional region is not calibrated (joint 90% coverage about 0.60); close coverage is weak.
- Price-space CRPS is heavy-tailed for the Gaussian reference; its mean is not a stable risk summary. The structured head's CRPS mean is stable but still tail-sensitive.
- Seed variance is real. Three final structured seeds and one Gaussian seed are reported; this is not a large sweep.
- Component-weight collapse and occasionally high covariance condition numbers remain.
- CPU training is practical at this scale but not for large-scale pretraining.
- The model is research software, not a trading system; it does not place orders and no economic edge is claimed.
