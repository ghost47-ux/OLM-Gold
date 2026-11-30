# OLM-Gold

OLM-Gold is a CPU-trainable, autoregressive probabilistic model for **XAU/USD OHLC candles**. The current research model is an independent multi-timeframe learner: one shared causal Transformer backbone and two separate prediction heads for M5 and M15. The heads share representations but have independent targets, teacher-forcing sequences, distributions and losses.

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

Each task term is normalized by its valid target count and includes a 0.10-weight exact CRPS auxiliary. Both losses backpropagate through the same parameters and are applied by one AdamW optimizer step. M5 and M15 are separate historical streams, not separate models, and every parallel task batch improves the same shared OLM.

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

`u` and `d` are non-negative; they are mapped to unconstrained coordinates with an inverse-softplus. The mapping is invertible and the wick Jacobian is available for candle-space likelihood diagnostics. Each resolution is standardized with a normalizer fitted **only** on its own training split.

## What is implemented

- `olm/multitask/`: the current model, dataset, trainer, evaluation and CLI.
- One shared pre-LN causal Transformer, timeframe embedding, static point-in-time H1/H4 context tokens, task adapters and independent M5/M15 mixture heads.
- Gaussian and multivariate Student-t mixture heads with Cholesky covariance, four components, a positive scale floor and a diagnostic cap on Student-t sampling tails.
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

Train the current model from a fresh initialization:

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.cli train `
  --data-root data --out-root artifacts/multitask_dense --run-name dense_seed7 `
  --train-stride 8 --epochs 8 --family gaussian --covariance full `
  --min-scale 0.05 --lr 0.0001 --warmup-steps 300 --min-lr-ratio 0.05 --grad-clip 50 `
  --batch-size 32 --m15-batch-size 21 --eval-batch-size 128 --eval-samples 128 `
  --crps-weight 0.10 --log-every 20 --diag-every 50 --checkpoint-every-steps 165 `
  --threads 4 --seed 7
```

Evaluate validation only (the test split is deliberately sealed):

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.cli evaluate `
  --data-root data --checkpoint artifacts/multitask_dense/runs/.../checkpoints/best.pt `
  --split val --partition calibration_assess --eval-samples 256
```

Apply the frozen validation calibration when evaluating that checkpoint:

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.cli evaluate `
  --data-root data --checkpoint artifacts/multitask_dense/runs/.../checkpoints/best.pt `
  --split val --partition calibration_assess --eval-samples 256 `
  --calibration artifacts/multitask_dense/runs/.../calibration.json
```

Fit validation-only per-coordinate covariance factors on calibration_fit (no test data):

```powershell
.\.venv\Scripts\python.exe -m olm.multitask.calibration `
  --checkpoint artifacts/multitask_dense/runs/.../checkpoints/best.pt `
  --out artifacts/multitask_dense/runs/.../calibration.json --eval-samples 256 --threads 4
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

These are development results, not a claim of market skill. The current model is one shared backbone with independent M5 and M15 heads, **747,896 parameters**. The predeclared primary run is seed 7, 8 epochs, 1,320 steps, batch 32 (M5) / 21 (M15), LR `1e-4` with 300 warmup steps, cosine decay to 5%, gradient clip 50, `crps_weight=0.10`, full covariance.

- Selection (mean validation NLL, 128 samples): M5 **11.087**, M15 **9.015**, mean **10.051**. The same checkpoint on the disjoint assessment blocks: M5 MAE **1.635** vs persistence **1.707** and AR(1) **1.646**; M15 MAE **2.690** vs persistence **2.910** and AR(1) **2.736**. Exact encoded CRPS: M5 **0.511**, M15 **0.443**.
- Paired moving-block bootstrap (400 resamples) on those assessment blocks: M5 minus persistence **-0.0718** (95% CI **-0.0765, -0.0673**), minus AR(1) **-0.0108** (**-0.0140, -0.0078**); M15 minus persistence **-0.2202** (**-0.2358, -0.2064**), minus AR(1) **-0.0463** (**-0.0571, -0.0364**). The intervals exclude zero on these blocks, but the point margins are small and this is not an economic-skill claim. Energy score is **2.497 / 4.199**; log-price variogram score is **4.31e-6 / 1.13e-5** (lower is better).
- Calibration is fitted on `calibration_fit` only and assessed on `calibration_assess` only. Mean-preserving covariance factors are M5 `[2.3, 0.7, 0.7, 0.9]` and M15 `[2.0, 0.8, 0.8, 1.0]`. Assessment NLL improves from **12.341 to 12.054** (M5) and **10.167 to 9.652** (M15); exact CRPS from **0.517 to 0.511** and **0.447 to 0.443**. Coverage@90 goes from **0.849 to 0.902** (M5) and **0.851 to 0.901** (M15); joint 90% coverage is **0.723 / 0.719**, not a 90% joint region. Close coverage remains weak: M5 close **0.819**, M15 close **0.859**. Coverage@50 is **0.517 / 0.494**.
- Sample-based CRPS is tail-sensitive and is not used for selection: on the raw selection set it averages **2.592 / 2.769**, while exact encoded CRPS is **0.502 / 0.463**. The exact coordinate-wise mixture CRPS is the reported probabilistic score; sample tails are retained as a diagnostic.
- Replication seed 11 (same architecture/data, fresh initialization): selection mean NLL **9.735** (M5 **10.475**, M15 **8.996**), calibrated assessment mean NLL **10.252**; M5/M15 MAE **1.642 / 2.680**, exact encoded CRPS **0.504 / 0.444**. Seed variance is real, especially in M5; the primary seed was not swapped after seeing this.
- Controlled epoch-4 ablations: full covariance + CRPS gives mean NLL **10.138**; diagonal covariance **10.153**; NLL-only **10.250**. At the same budget, exact encoded CRPS is **0.502/0.465** (full+CRPS), **0.505/0.466** (diagonal), **0.504/0.467** (NLL-only). Full covariance and the CRPS term are retained, but the differences are small; this is not evidence of a large effect.
- Gradient diagnostics for the primary run: mean raw norm **5.66**, max **181.72**; **5 / 1,320** steps reached the clip threshold (**0.379%**), so clipping is occasional safety rather than the training mechanism. Mean shared-task cosine is **0.009**. Component weights still concentrate (max weight about **0.80**, entropy about **0.90-1.00**), and some full covariances remain ill-conditioned (max condition number about **53**). These are open limitations, not fixed.
- Tests: **80 passed** in the full offline suite; the 19-test multitask suite covers leakage, causal masking, exact one-candle shift, dense coverage/duplicates, probability normalization, CRPS, reconstruction, gradients, calibration disjointness and checkpoint config.
- Frozen evidence is collected in `artifacts/multitask_dense/final_summary.json` by `scripts/collect_final.py`. Primary checkpoint SHA256 `56A350E40E95860A9F04560FCD3DB3DE96B11FA24CBA8B1DA99A65DAAAF5D528`; replication checkpoint SHA256 `51FC22212F152D54EE1DD9E8E651E30E274DD08E82BD6E8FC904BCFE78305C9D`.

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
- Aggregate coverage@90 is calibrated to about **0.90**, but the intersection of the four marginal intervals is only about **0.72**. Per-coordinate close coverage remains about **0.82-0.86**, and coverage@50 is about **0.49-0.52**. Do not call the joint region calibrated.
- Calibration is a mean-preserving covariance rescaling fitted on one disjoint validation block and assessed on another; it is not a guarantee under regime shift. The affine location-scaling variant was rejected because it degraded assessment NLL without improving coverage.
- Sample-based CRPS is unstable because rare far mixture components produce heavy-tailed draws; exact encoded CRPS is the primary score, and the sample mean is reported only as a diagnostic.
- Seed 11 was better than the primary seed on selection NLL and calibrated assessment, especially for M5. Seed variance is a real limitation; the primary run was not reselected after the replication.
- The legacy hierarchy checkpoint is invalid for clean independent M5 skill because it conditioned the M5 child decoder on a completed future M15 parent. It is retained only as a negative result.
- CPU training is practical at this scale but not for large-scale pretraining. Weekend distribution shift, weekend-open prediction and component collapse remain open research issues.
- Provider entitlements, rate limits and written permissions still control whether real-data training is allowed. The training CLI enforces the authorization gate.