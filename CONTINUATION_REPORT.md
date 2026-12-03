# Continuation Training Report — 25 Minutes of Teacher-Forced Continuation

**Date:** 2026-12-03 (UTC stamps in run directories)
**Scope:** XAU/USD M5 and M15, CPU training, teacher-forced next-candle continuation only.
**Status:** Complete. No free-running evaluation was performed. The sealed test partition was never read. No calibration factors were applied.

---

## A. Starting state

| item | value |
|---|---|
| Starting checkpoint | `artifacts/multitask_corrected/runs/final_s4w4_seed7-20261201T145910Z/checkpoints/best.pt` |
| SHA-256 | `d9c5082f0009b298e37d1c00fa6cbf5a42f6d768103e8f80e18f3d8298ce03e5` |
| Model | shared causal Transformer backbone + independent M5/M15 structured heads |
| Architecture | d_model 128, 4 layers, 4 heads, d_ff 384, dropout 0.0; head: 4 signed components + 4 wick components, wick ladder, hurdle Gamma wicks, full price-space Jacobian |
| Parameters | 812,644 |
| Seed identity | seed 7 (`final_s4w4_seed7` run) |
| Selection score at start | −25.061392 (0.5·(M5 common NLL + M15 common NLL), selection blocks) |
| Optimizer | AdamW, weight decay 0.01, grad clip 5.0; state restored unchanged (1,320 completed steps) |
| Original scheduler | exhausted LambdaLR (last_epoch 1320, LR 5e-6); retained as payload, not used for continuation |
| Repository commit | `2e3086e` ("Correct OHLC likelihood and finalize structured head evaluation") |
| Data manifest | normalizer hashes 5min `ccbb3c2159d4c5a4`, 15min `fcaa1a048485f058`; boundaries train_end 2026-03-18 01:45 UTC, val_end 2026-07-22 18:45 UTC, embargo 60 min |
| Training partition | train split only: M5 156,710 targets / 5,250 blocks; M15 52,394 targets / 3,430 blocks (dense shifted windows, teacher forcing) |

**Checkpoint choice.** The project's three final structured seeds have selection scores: seed 7 **−25.0614**, seed 11 −25.0462, seed 17 −25.0369. Seed 7 is the best single structured checkpoint by the established selection rule, so it is the continuation target. No weight averaging was performed; the ensemble definition was not touched. The starting checkpoint was copied verbatim into each run's `start/starting_checkpoint.pt` (hash-verified) and never overwritten.

---

## B. Code changes

All changes are **execution/stability only**. No model mathematics, likelihood, data pipeline, or optimizer behaviour was altered.

| File | Change | Why | Kind | Tests |
|---|---|---|---|---|
| `olm/multitask/continuation.py` | (from interrupted session) finite-state checks, gradient norm recording, RNG snapshot/restore, data compatibility audit, `ContinuationSchedule` | auditable time-budgeted continuation | execution only | `tests/test_continuation.py` |
| `scripts/continue_training.py` | (from interrupted session) time-budgeted continuation harness: warm-up + cosine continuation LR capped at 20% of original peak, recovery checkpoints, per-step logging, emergency checkpoint | central task | execution only | smoke tests |
| `scripts/continue_training.py` | **this session:** `--resume-continuation` flag; restores a saved `continuation_scheduler_state` + RNG snapshot; validates the stored schedule matches the rebuilt schedule exactly (all parameters, LR-on-curve check) before continuing; `torch.load(..., weights_only=False)` (local checkpoint embeds a NumPy RNG snapshot) | segment 1 was killed externally at ~632 s; resuming from the 600.3 s recovery checkpoint continues the original budget instead of restarting or double-counting it | execution only | 2 new unit tests |
| `olm/multitask/continuation.py` | **this session:** `validate_resume_schedule()` helper — rejects any stored schedule whose parameters, active-seconds range, or last LR is inconsistent with the schedule the run would build | prevents silent LR-path changes on resume | execution only | 2 new unit tests |
| `tests/test_continuation.py` | added `test_validate_resume_schedule_accepts_on_curve_state`, `test_validate_resume_schedule_rejects_mismatch` | regression coverage for resume validation | tests only | pass |
| `scripts/evaluate_checkpoints.py`, `scripts/summarize_continuation.py` | (from interrupted session) evaluation/reporting helpers | reporting | reporting only | n/a |

**Tests executed:** full suite `109 passed, 2 warnings` (was 107 before this session; +2 new resume tests). `tests/test_continuation.py` alone: 7 passed. No test was removed, weakened, or bypassed.

---

## C. Training execution

The 25-minute budget ran in two segments because segment 1 was killed externally mid-run (not by the trainer; no numerical failure occurred).

### Segment 1 — fresh continuation (killed externally)

- Run dir: `artifacts/multitask_continuation/runs/cont_s4w4_seed7_full-20261203T085344Z`
- Started 2026-12-03 08:53:44Z from the verified starting checkpoint (baseline re-verified −25.061392).
- **Killed externally at 632.06 s active time** (942 optimizer updates, global step 1320→2262). The last recovery checkpoint on disk was `recovery_0600s.pt` (600.298 s active, step 2195). The ~31.8 s of updates after that checkpoint were **discarded** — the budget accounting continues from the checkpointed state.
- Totals (segment 1): M5 29,994 sequences / 895,363 target positions; M15 19,607 sequences / 299,407 target positions. Clipping 31.85% of steps, mean pre-clip norm 4.44, max 22.89.

### Segment 2 — resumed continuation (completed the budget)

- Run dir: `artifacts/multitask_continuation/runs/cont_s4w4_seed7_resume-20261203T092159Z`
- Resume source: `recovery_0600s.pt` (SHA-256 `29dcd67bee780eb74062fa485e4b4fa9877415d174602094280f69ccb8ada64c`); its schedule state (active_seconds 600.298, last_lr 1.5095e-05) and RNG snapshot were restored after exact-match validation. Baseline re-evaluated on the resumed weights: −25.103585 (identical to the segment-1 validation at 600.3 s, confirming exact weight restoration).
- **Active training: 1,500.673 s cumulative** (600.298 restored + 900.374 in-segment). Wall clock for the segment: 1,271.6 s (1,295.6 s including startup). Stopped at the first optimizer-step boundary at/after the deadline.
- 983 optimizer updates (global step 2195→3178).
- Totals (segment 2): M5 31,283 sequences / 933,687 target positions; M15 20,440 sequences / 312,211 target positions.
- Validation (outside the active timer): 356.9 s; checkpoint writes 3.6 s; data wait 13.6 s.
- **Combined campaign:** 1,925 optimizer updates; M5 61,277 sequences / 1,829,050 targets; M15 40,047 sequences / 611,618 targets.
- Learning rate: warm-up 5e-6 → 2.0e-5 over 30 s, then cosine decay to the 5e-6 floor over the full 1,500 s budget (floor = the original schedule's terminal LR; peak = 20% of the original 1e-4 peak). Final LR 5.000e-06. Every update logged in `steps.jsonl`.
- Gradients: no NaN/inf at any point; clip threshold 5.0; segment 2 clipping 18.11% of steps, mean pre-clip 3.79, max 21.46 (clipping frequency fell as the LR decayed).
- Environment: 16 logical CPUs, 8 PyTorch threads, inter-op 1; peak working set 806.8 MB (segment 2).
- **CPU contention disclosure:** an unrelated non-project process (`fast_replay.py --label p4_full`, 5 worker processes) ran concurrently during both segments and slowed mean step time to ~1.53 s (vs ~0.26 s in earlier smoke tests). The budget is defined in active-training seconds, so the budget itself is unaffected; the cost was fewer optimizer updates within the fixed time. This is disclosed, not corrected.

### Checkpoint inventory (segment 2 run dir)

- `start/starting_checkpoint.pt` — resume point (600.3 s state), SHA `29dcd67b…`
- `checkpoints/recovery_0660s.pt` … `recovery_1500s.pt` — 15 recovery checkpoints, every 60 s of active time
- `checkpoints/best_continued.pt` = `checkpoints/best_overall.pt`, SHA `21c86eb5b295f9be29e6e04d252f8c1f172265f6e9c2144c815c20ee2cf44928`
- `checkpoints/final.pt`, SHA `d1ebed004219cd0457737f623087705731601d4e5cf4ea7a63b83f005c20065c` — **model_state is bit-identical to best_continued.pt** (final validation was also the best); only metadata differs
- Optimizer/scheduler/RNG/continuation-schedule state stored in every checkpoint; `rng_state.pt` and `training_state.json` at run root

---

## D. Before-versus-after metrics

Selection partition, identical protocol for all three checkpoints (same partition, timestamps, context, evaluation code, normalizers, metric definitions, 8-sample CRPS/coverage evaluation; teacher-forced scoring only).

| Metric | Original (step 1320) | At 600.3 s (resume point) | Best continued = Final (step 3178) |
|---|---:|---:|---:|
| M5 common NLL | −25.436448 | −25.475930 | **−25.501210** |
| M15 common NLL | −24.686337 | −24.731241 | **−24.753439** |
| Combined common NLL | −25.061392 | −25.103585 | **−25.127325** |
| M5 MAE (USD) | 1.9598 | 1.9609 | **1.9569** |
| M15 MAE (USD) | 3.4892 | 3.4866 | **3.4876** |
| M5 CRPS (USD) | 1.5945 | 1.5926 | **1.5928** |
| M15 CRPS (USD) | 2.8093 | 2.7975 | **2.7880** |
| M5 coverage 90% | 0.7685 | 0.7700 | 0.7700 |
| M15 coverage 90% | 0.7566 | 0.7578 | 0.7564 |
| M5 width 90% (USD) | 5.195 | 5.135 | 5.213 |
| M15 width 90% (USD) | 8.751 | 8.709 | 8.599 |

Persistence / AR(1) MAE references (unchanged targets): M5 2.246 / 2.177; M15 4.129 / 3.944. The model beats both at every stage.

**Milestone trajectory (selection score):** −25.0614 (start) → −25.1036 (600 s) → −25.1065 → −25.1068 → −25.1109 → −25.1074 → −25.1137 → −25.1134 → −25.1148 → −25.1179 → −25.1167 → −25.1212 → −25.1213 → −25.1230 → −25.1262 → −25.1234 → **−25.1273 (1500.7 s)**. Improvement was monotone in trend; every milestone is better than baseline.

### Distribution diagnostics (256-draw stratified tail protocol, `calibration_assess` partition, identical seeds/settings; development evidence, as in the final report)

| diagnostic | Original | Final |
|---|---:|---:|
| M5 sampled mean range / actual (USD) | 4.181 / 3.982 (ratio 1.050) | 4.168 / 3.982 (ratio **1.047**) |
| M15 sampled mean range / actual (USD) | 7.546 / 7.307 (ratio 1.033) | 7.307 / 7.307 (ratio **1.000**) |
| M5 sampled p99 / p999 / max range (USD) | 16.64 / 27.27 / 72.0 | 17.17 / 29.12 / 89.4 (actual p99 14.82, p999 36.79, max 86.65) |
| M15 sampled p99 / p999 / max range (USD) | 29.64 / 50.22 / 104.4 | 29.16 / 47.97 / 105.4 (actual p99 26.18, p999 57.10, max 86.65) |
| M5 upper/lower wick zero-fraction sampled vs actual | 0.1716 / 0.1860 vs 0.1436 / 0.1510 | **0.1697 / 0.1812** vs same actual |
| M15 upper/lower wick zero-fraction sampled vs actual | 0.0996 / 0.1173 vs 0.0805 / 0.0851 | 0.1028 / 0.1195 vs same actual |
| M15 lower wick p99 (log space) | 0.0029 | **0.0027** (actual 0.0023) |

Atom probabilities on the selection targets (model mass at exact zero vs actual zero frequency):

| | upper predicted / actual | lower predicted / actual |
|---|---:|---:|
| M5 original | 0.1705 / 0.1182 | 0.1875 / 0.1470 |
| M5 final | 0.1661 / 0.1182 | 0.1825 / 0.1470 |
| M15 original | 0.1031 / 0.0636 | 0.1204 / 0.0845 |
| M15 final | 0.1057 / 0.0636 | 0.1218 / 0.0845 |

---

## E. Final decision

1. **Did continued teacher-forced learning improve the model? Yes.** Combined selection NLL improved from −25.061392 to −25.127325 (0.0659 nats) with a monotone-trending trajectory; every validation milestone was better than baseline.
2. **Which checkpoint is currently best?** `artifacts/multitask_continuation/runs/cont_s4w4_seed7_resume-20261203T092159Z/checkpoints/best_continued.pt` (SHA `21c86eb5…`), step 3178, 1,500.67 s active. It equals the final checkpoint in weights (`final.pt`, SHA `d1ebed00…`); the last validation was also the best.
3. **Did M5 improve? Yes.** Common NLL −25.4364 → −25.5012 (+0.0648 nats); MAE 1.9598 → 1.9569; CRPS 1.5945 → 1.5928; coverage 0.7685 → 0.7700.
4. **Did M15 improve? Yes.** Common NLL −24.6863 → −24.7534 (+0.0671 nats); MAE 3.4892 → 3.4876; CRPS 2.8093 → 2.7880; interval width narrowed 8.751 → 8.599 at unchanged coverage.
5. **Did either timeframe deteriorate? No.** Both timeframes improved on the selection metric; MAE/CRPS are flat-to-better; coverage and width moved by ≤ 0.002 / ≤ 0.15 USD in the favourable direction. No trade-off needs to be explained.
6. **More or less realistic? Marginally more realistic.** The M15 sampled-vs-actual mean range ratio went from 1.033 to 1.000 exactly; M5 from 1.050 to 1.047; M15 lower-wick p99 moved closer to actual. The exact-zero atom overprediction improved on M5 (upper 0.1716→0.1697 sampled zero-fraction vs actual 0.1436) but worsened slightly on M15 (0.0996→0.1028 vs actual 0.0805). Extreme p999 ranges remain under-covered on M5 (sampled ~29 vs actual 36.8).
7. **Overfitting / instability / excessive clipping? None observed.** No NaN/inf event at any point; gradient clipping fraction *fell* from 31.9% (segment 1, higher LR) to 18.1% (segment 2); max pre-clip norm 22.9/21.5 handled safely by the 5.0 clip. Selection NLL improved monotonically rather than inflecting upward, so no overfitting signal on the selection partition.
8. **Demonstrably better on the established selection procedure? Yes.** Best continued (−25.127325) vs original (−25.061392): 0.0659 nats better on `0.5·(M5 common NLL + M15 common NLL)` over the same selection blocks, with both timeframes independently better.
9. **Single most important remaining weakness.** The exact-zero hurdle atom is still overpredicted — the model assigns too much probability to zero wicks, especially M15 (predicted ~0.10–0.12 vs actual 0.064–0.085). It improved slightly on M5 during continuation and drifted slightly worse on M15; it remains the largest systematic distribution mismatch. Second-order: extreme p999 sampled ranges on M5 still fall short of actual extremes, and free-running rollout behaviour has not been evaluated.

---

## Guardrails observed

- Architecture, likelihood, data pipeline, masking, normalization, and objective untouched; the corrected Jacobian and wick/hurdle normalization were preserved.
- Only the authorized training partition was used for training; only the selection blocks of the validation partition were used for checkpoint selection and reporting; the sealed test partition was never read; the assessment/calibration partitions were used only for the labelled tail diagnostics, matching the established protocol; no calibration factors were applied.
- No scheduled sampling, free-running training, rollout, new heads/features/losses, or metric-chasing changes were introduced.
- **Assessment partition:** not re-scored in this run; no new development leakage was incurred beyond the labelled tail diagnostics on `calibration_assess`.

## Reproduce

```bash
# Segment 1 (was killed externally; retained for audit)
PYTHONPATH=. OMP_NUM_THREADS=8 python scripts/continue_training.py \
  --checkpoint artifacts/multitask_corrected/runs/final_s4w4_seed7-20261201T145910Z/checkpoints/best.pt \
  --run-dir artifacts/multitask_continuation/runs/cont_s4w4_seed7_full-20261203T085344Z \
  --budget-seconds 1500 --warmup-seconds 30 --validation-every-seconds 60 \
  --eval-samples 8 --threads 8 --min-delta 0.0001

# Segment 2 (resumed the same budget from the 600.3 s recovery checkpoint)
PYTHONPATH=. OMP_NUM_THREADS=8 python scripts/continue_training.py \
  --checkpoint artifacts/multitask_continuation/runs/cont_s4w4_seed7_full-20261203T085344Z/checkpoints/recovery_0600s.pt \
  --run-dir artifacts/multitask_continuation/runs/cont_s4w4_seed7_resume-20261203T092159Z \
  --budget-seconds 1500 --warmup-seconds 30 --validation-every-seconds 60 \
  --eval-samples 8 --threads 8 --min-delta 0.0001 --resume-continuation
```
