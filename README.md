# OLM-Gold

OLM-Gold is a CPU-trainable, autoregressive probabilistic model for **XAU/USD OHLC candles**. The current research model is an independent multi-timeframe learner: one shared causal Transformer backbone and two separate prediction heads for M5 and M15. The heads share representations but have independent targets, teacher-forcing sequences, distributions and losses.

> **2026-12-01 correction in force.** The price-space Jacobian and the common hurdle-measure positive-density normalisation were wrong in earlier revisions. The corrected definitions, the unchanged test partition, and the current three-seed results are in [`FINAL_REPORT.md`](FINAL_REPORT.md). Historical numbers in older notes that use the old encoded measure are not comparable.

## Current result at a glance

On the held-out `calibration_assess` partition (validation only; test sealed), the structured hurdle-Gamma head is the primary candidate. Three structured seeds vs one Gaussian reference, mean proper scores:

| metric | structured M5 | Gaussian M5 | structured M15 | Gaussian M15 |
|---|---:|---:|---:|---:|
| common NLL | **-25.083** | -24.475 | **-24.617** | -23.940 |
| MAE (USD) | **1.425** | 1.644 | **2.358** | 2.683 |
| CRPS mean (USD) | **1.056** | 1.160 | **1.736** | 9.073 |
| coverage@90 | **0.860** | 0.826 | **0.859** | 0.837 |
| width@90 (USD) | **5.74** | 8.96 | **9.42** | 15.08 |

The Gaussian is marginally better on the **selection** partition (where checkpoints were chosen): -25.034 vs structured -25.048. The ordering reverses on held-out assessment. The Gaussian sampler has catastrophic price tails (M15 256-draw mean range 625.9 USD, maximum 130 million USD); the structured 256-draw mean is 7.58 USD against actual 7.31. See `FINAL_REPORT.md` for the corrected range/tail diagnostics, atom overprediction, under-covered extreme tails, capacity screen and limitations. No profitability claim, no free-running rollout, no test-set tuning.

> **Research software, not a trading system.** It does not place orders, size positions, or claim an economic edge. Probabilistic forecasts are research output, not investment advice. The bundled synthetic fixture is explicitly synthetic and must never be presented as market history.

## Current model contract

For each task `r` in `{M5, M15}` the model learns

```
p(x_{t+1} | x_{<=t}, H1_{<=t}, H4_{<=t}, clock_t)
```

where `x` is that task's own candle stream and the H1/H4 context is frozen at the **first input candle** of the sequence. The M5 head never receives an M15 target or a future M15 parent, and the M15 head never receives M5 children. There is no parent/child aggregation loss in the current objective.

Training uses one shared backbone and two independent mixture-density heads:

```
L_total = 0.5 * L_M5 + 0.5 * L_M15
```

Each task term is normalized by its valid target count. The Gaussian reference uses a 0.10-weight exact CRPS auxiliary; the structured head trains on its factorized likelihood only. Both losses backpropagate through the same parameters and are applied by one AdamW optimizer step. M5 and M15 are separate historical streams, not separate models, and every parallel task batch improves the same shared OLM.

## Correct teacher forcing

For a window of `W` actual candles, the input at position `j` predicts actual candle `j+1`:

```
actual C1, C2, C3, C4  ->  predict C5
actual C2, C3, C4, C5  ->  predict C6   (the teacher forces C5)
```

In tensor terms, `target[j] == x[j+1]` for every in-window position. The final target is the candle immediately after the window. The earlier hierarchy experiment instead supplied a completed future M15 parent to its M5 child decoder; that design is retained only as historical research and is **not** the current architecture.

## Candle representation

For previous close `PC` and candle `(O, H, L, C)`:

```
g = ln(O / PC)
b = ln(C / O)
u = ln(H / max(O, C))
d = ln(min(O, C) / L)
```

`u` and `d` are non-negative. The Gaussian reference maps them to unconstrained coordinates with an inverse-softplus and includes the corresponding Jacobian in its encoded likelihood. The structured head models raw `u,d` directly with a hurdle-Gamma density and applies no wick Jacobian. Each resolution is standardized with a normalizer fitted **only** on its own training split.

## What is implemented

- `olm/multitask/`: the current model, dataset, trainer, evaluation and CLI.
- One shared pre-LN causal Transformer, timeframe embedding, static point-in-time H1/H4 context tokens, task adapters and independent M5/M15 mixture heads.
- Gaussian and multivariate Student-t mixture heads with Cholesky covariance, four components, a positive scale floor and a diagnostic cap on Student-t sampling tails.
- Structured signed + hurdle-Gamma head: full-covariance bivariate Gaussian mixture for `(g,b)`, exact-zero hurdle plus conditional Gamma mixtures for positive `u,d`, and no softplus Jacobian.
- Mean-preserving validation calibration for both heads, including Gamma shape/rate calibration that leaves the wick mean unchanged.
- One optimizer, one scheduler, combined multi-task backward pass, gradient-conflict probes, per-task head gradients, raw/clipped gradient logging.
- Chronological splits with a 60-minute embargo, weekday-only primary training/validation and a sealed test partition.
- Validation-only one-step teacher forcing. No free-running rollout training and no scheduled sampling in the current experiment.
- Persistence and AR(1) baselines on matching timestamps; predictive-mean MAE is the predeclared point headline.
- JSONL batch, epoch and validation logs; persistent status; dependency-free SVG learning curves; resumable checkpoints.
- CPU batch-size benchmark (16/32/64) and a validation-only covariance calibration utility.
- Legacy hierarchy modules, reports and checkpoints remain in the repository for audit history; they are not the current model.

## Quick start (Windows, CPU)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m olm verify-environment --json
```

Prepare and inspect the current multi-task data view:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe -m olm.multitask.cli prepare --data-root data --out-root artifacts/multitask_dense --train-stride 8
```

Train the Gaussian reference from a fresh initialization:

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.cli train `
  --data-root data --out-root artifacts/multitask_corrected --run-name gauss_seed7 `
  --train-stride 8 --epochs 8 --head-type gaussian --components 4 --covariance full `
  --min-scale 0.05 --lr 0.0001 --warmup-steps 300 --min-lr-ratio 0.05 --grad-clip 5 `
  --batch-size 32 --m15-batch-size 16 --eval-batch-size 128 --eval-samples 256 `
  --crps-weight 0.10 --log-every 20 --diag-every 50 --checkpoint-every-steps 165 `
  --threads 4 --seed 7
```

Train the structured signed + hurdle-Gamma model (required architecture):

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.cli train `
  --data-root data --out-root artifacts/multitask_corrected --run-name struct_seed11 `
  --train-stride 8 --epochs 8 --head-type structured `
  --signed-components 4 --wick-components 2 --signed-min-scale 1e-4 --crps-weight 0 `
  --lr 0.0001 --warmup-steps 300 --min-lr-ratio 0.05 --grad-clip 5 `
  --batch-size 32 --m15-batch-size 16 --eval-batch-size 128 --eval-samples 256 `
  --log-every 20 --diag-every 50 --checkpoint-every-steps 165 `
  --threads 4 --seed 11
```

Evaluate validation only (the test split is deliberately sealed):

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.cli evaluate `
  --data-root data --checkpoint artifacts/multitask_corrected/runs/.../checkpoints/best.pt `
  --split val --partition calibration_assess --eval-samples 256
```

Apply the frozen validation calibration when evaluating that checkpoint:

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.cli evaluate `
  --data-root data --checkpoint artifacts/multitask_corrected/runs/.../checkpoints/best.pt `
  --split val --partition calibration_assess --eval-samples 256 `
  --calibration artifacts/reports/calibration_<run>_only.json
```

Fit validation-only per-coordinate covariance factors on calibration_fit (no test data):

```powershell
.\.venv\Scripts\python.exe scripts/calibrate.py `
  --checkpoint artifacts/multitask_corrected/runs/.../checkpoints/best.pt `
  --out artifacts/reports/calibration_<run>.json
```

Benchmark CPU batch sizes:

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.benchmark --threads 2 --repeats 3
```

The benchmark and training commands write their measured evidence to `artifacts/multitask_dense/`. Numbers in this README are only a guide; always read the generated JSONL/JSON for a specific run.

## Data and leakage controls

- Frozen chronological boundaries from `data/manifests/prepared_XAU_USD.json`: train ends `2026-03-18T01:45:00Z`; validation ends `2026-07-22T18:45:00Z`; 60-minute embargo.
- Raw staged rows after the frozen boundaries: **M5 172,304 train / 36,465 validation / 36,465 test**; **M15 57,791 / 12,156 / 12,155**. Weekday rows are **M5 157,647 / 26,112 / 26,097** and **M15 52,707 / 8,704 / 8,699**.
- The dense target view, audited in `artifacts/multitask_dense/data_audit.json`, has **M5 5,250 train blocks / 156,710 targets**, **817 / 26,112 validation**, **816 / 26,097 test**; **M15 3,430 / 52,394**, **545 / 8,704**, **545 / 8,699**. Duplicate targets: **0**. Train coverage is **99.406% / 99.408%**; the only exclusions are **936 M5 / 312 M15** targets lacking enough historical context. Validation and test coverage are **100%**.
- Weekday-only primary training and validation. Weekend raw rows are retained; no Friday-to-Monday fill, no invented candles, no synthetic bridge. The weekend open is not modelled yet.
- Dense blocks use the exact shift `inputs a:a+L-1 -> targets a+1:a+L`; every eligible weekday target contributes once per epoch. H1/H4 context is selected at the block's first input timestamp.
- Normalizers are fitted only on training rows. Validation is split into disjoint chronological `selection`, `calibration_fit` and `calibration_assess` target sets (M5 **13,055 / 7,840 / 5,217**; M15 **4,341 / 2,624 / 1,739**; target overlap **0**). The test partition is sealed.

## Current evidence

These are development results, not a claim of market skill. The corrected primary pair is seed 11: one shared backbone, M5/M15 heads, 8 epochs, 1,320 steps, context 32/16, batch 32/16, LR `1e-4` with 300 warmup and cosine decay to 5%, gradient clip **5.0**, 256 evaluation samples. The Gaussian reference has **747,896** parameters; the structured signed + hurdle-Gamma head has **809,548**.

| Selection (mean validation NLL) | Seed 11 | Seed 7 |
|---|---:|---:|
| Gaussian, M5 / M15 | -30.437 / -27.105 | -30.416 / -27.025 |
| Gaussian mean | **-28.771** | **-28.720** |
| Structured, M5 / M15 | -25.409 / -24.643 | -25.653 / -24.821 |
| Structured mean | -25.026 | -25.237 |

The pre-correction Gaussian checkpoint, rescored on the identical selection targets with the corrected likelihood, has mean NLL **-26.825** and M5/M15 CRPS **1.701/2.902**, MAE **2.189/3.950**. The correction improves Gaussian mean NLL by **1.90** and improves CRPS/MAE. The old Gaussian still has lower NLL than structured, while structured has lower CRPS and MAE than both Gaussians. Full three-way table in `FINAL_REPORT.md`.

On the disjoint calibrated `calibration_assess` blocks, seed 11:

| Metric | Gaussian M5 | Structured M5 | Gaussian M15 | Structured M15 |
|---|---:|---:|---:|---:|
| NLL | **-30.811** | -25.102 | **-27.127** | -24.609 |
| Sample price CRPS | 1.0371 | **1.0274** | 2.1659 | **1.6885** |
| MAE | 1.6436 | **1.4254** | 2.6831 | **2.3604** |
| Persistence / AR(1) MAE | 1.7071 / 1.6460 | same | 2.9100 / 2.7361 | same |
| Coverage@90 | 0.9444 | 0.9246 | 0.9477 | 0.9195 |
| Joint coverage@90 | **0.8342** | 0.7836 | **0.8344** | 0.7665 |
| Width@90 | 6.809 | **5.952** | 12.242 | **9.658** |
| Energy score | 2.5082 | **2.4746** | 4.4156 | **4.1812** |
| Log-price variogram | 1.07e-6 | **4.00e-7** | 4.72e-5 | **1.09e-6** |

Paired moving-block bootstrap (400 resamples), Gaussian minus structured: M5 NLL **-5.710** (-5.940, -5.464), CRPS **+0.0097** (+0.0060, +0.0133), MAE **+0.218** (+0.204, +0.234), energy **+0.0337** (+0.0251, +0.0424); M15 NLL **-2.518** (-2.784, -2.256), CRPS **+0.477** (+0.226, +0.827), MAE **+0.323** (+0.294, +0.352), energy **+0.234** (+0.202, +0.266). Positive CRPS/MAE/energy means the Gaussian is worse. Seed 7 has the same direction for NLL, CRPS, MAE and energy.

Calibration is fitted on `calibration_fit`, assessed on `calibration_assess`, and is mean-preserving. Seed-11 factors are Gaussian `[2.5, 1.0, 0.8, 0.8]` / `[2.5, 1.0, 1.0, 1.0]`, structured `[1.35, 1.0, 0.9, 1.0]` / `[1.35, 1.0, 1.0, 1.0]`. Assess NLL improves from -29.955 to -30.811 (Gaussian M5), -26.714 to -27.127 (Gaussian M15), -25.079 to -25.102 (structured M5) and -24.599 to -24.609 (structured M15). The Gaussian `g` factor and the structured `g` factor vary with seed; marginal coverage is repaired, the joint 90% region is not (0.77-0.91 across heads and seeds, with the Gaussian higher on both seeds).

The likelihood winner is also the unsafe sampler. At 256 samples on seed 11, Gaussian sampled upper-wick maxima are **2.331** (M5) and **9.472** (M15) in log units versus actual maxima **0.00692 / 0.00613**; sampled M5/M15 high-low ranges average **336.9 / 108,014** price units (actual 3.98 / 7.31), with maxima **38,419 / 53,298,810**. Structured maxima are **0.00635 / 0.01186**, with range means **19.1 / 34.4** and maxima **57.7 / 94.8**. The structured zero fractions are 0.145 / 0.108 versus actual 0.144 / 0.081. NLL alone would have selected the pathological tail.

Gradient diagnostics: Gaussian seed 11 mean/max raw norm **6.58 / 25.60**, clip mean/max **1.32 / 5.12**; structured seed 11 with `signed_min_scale=1e-4` **4.41 / 9.03**, clip **0.88 / 1.81**. The seed-7 structured run used the old `1e-6` floor and reached **96.13** (clip **19.23**); it is retained as pre-fix replication/ablation evidence, not as the optimization-fixed run. `signed_min_scale=1e-4` is a large improvement, not a complete cure, and clipping is still needed.

Context and component screens: 32/16 beats 64/32 at equal target exposure; 16/8 is worse. Gaussian K=1/2/4 gives -26.123 / -26.866 / -27.085; structured wick K=2/4 gives -24.430 / -24.373. Four signed components and two wick components are retained; weights are learned, not forced uniform.

CPU validation throughput (NLL, batch shapes 32/16): Gaussian **1,636 candles/s**, structured **1,993 candles/s** at batch 32. Full table in `FINAL_REPORT.md`.

Tests: **96 passed**. Frozen evidence is in `artifacts/reports/final_metrics.json`; paired comparisons in `compare_seed7_assess.json` / `compare_seed11_assess.json`; tails in `tail_compare.json` / `tail_compare_seed11.json`; figures in `artifacts/reports/figures/`.

**Selection statement:** the pre-registered NLL rule selects the Gaussian reference. The structured model is better on sample CRPS, MAE, energy, variogram and tail containment on both seeds, but loses 5.71/2.52 nats of NLL on M5/M15 and has lower joint coverage. Both are frozen; neither is an unconditional winner. The Gaussian should not be used for free sampling without truncation; the structured model is the safer generation candidate.

## Repository layout

```
olm/
  multitask/       current independent M5/M15 model, data, trainer, evaluation, CLI
  data/            ingestion, encoding, validation, aggregation, splits, normalizers
  models/          shared candle/timeframe/temporal encoders, Transformer, probability heads
  training/        legacy trainer plus reusable scheduler/checkpoint helpers
  evaluation/      legacy metrics, baselines, blocks, reports
  inference/       legacy API and forecaster (not part of the current experiment)
  monitoring/      prediction logging and drift checks
  experiments/     run tracking and champion registry
configs/           legacy YAML configuration
tests/             offline tests, including independent-head leakage tests
docs/              architecture, decisions, audit, data dictionary, experiment log
artifacts/         checkpoints, reports, current and historical runs
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Research decisions](docs/RESEARCH_DECISIONS.md)
- [Data dictionary](docs/DATA_DICTIONARY.md)
- [Training guide](docs/TRAINING_GUIDE.md)
- [Experiment log](docs/EXPERIMENT_LOG.md)
- [Audit report](docs/AUDIT_REPORT.md)
- [Final report](FINAL_REPORT.md)
- [Data license and provider notes](docs/DATA_LICENSE_AND_PROVIDER_NOTES.md)

## Known limitations

- The model is a research prototype. It is not yet a validated forecaster, and no free-running generative claim is made.
- The current validation MAE is only modestly better than persistence/AR(1). The paired assessment intervals exclude zero, but the margins are small (M5 is only about 0.011 better than AR(1)); this is not proof of useful economic forecast skill.
- Aggregate coverage@90 is **0.919-0.948** and per-coordinate close coverage is **0.899-0.961**, but the intersection of the four marginal intervals is only **0.766-0.906**. The Gaussian is higher on both seeds and is over-covered at M15 seed 7; do not call either joint region calibrated.
- Calibration is a mean-preserving covariance rescaling fitted on one disjoint validation block and assessed on another; it is not a guarantee under regime shift. The affine location-scaling variant was rejected because it degraded assessment NLL without improving coverage.
- Sample-based CRPS is unstable because rare far mixture components produce heavy-tailed draws; exact encoded CRPS is the primary score, and the sample mean is reported only as a diagnostic.
- Seed 11 was better than the primary seed on selection NLL and calibrated assessment, especially for M5. Seed variance is a real limitation; the primary run was not reselected after the replication.
- The legacy hierarchy checkpoint is invalid for clean independent M5 skill because it conditioned the M5 child decoder on a completed future M15 parent. It is retained only as a negative result.
- CPU training is practical at this scale but not for large-scale pretraining. Weekend distribution shift, weekend-open prediction and component collapse remain open research issues.
- Provider entitlements, rate limits and written permissions still control whether real-data training is allowed. The training CLI enforces the authorization gate.