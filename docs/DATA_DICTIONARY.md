# Data Dictionary

## Identity

| Field | Value |
| --- | --- |
| Instrument | `XAU/USD` spot gold |
| Provider | Twelve Data |
| Exchange label | `Commodity Aggregate` |
| Timezone | UTC |
| Primary task intervals | `5min` and `15min` (independent heads) |
| Context intervals | `1h`, `4h` |
| History intervals ingested | `1min`, `5min`, `15min`, `1h`, `4h` |

Do not substitute another gold instrument or feed. `XAU/USD` on the provider's `Commodity Aggregate` venue is the only identity this project validates. If an account or plan serves a different venue, the ingestion probe records the returned `meta.exchange`; a mismatch must be resolved before training.

## Canonical OHLC frame

Every raw, staged and derived frame uses the same canonical columns:

| Column | Type | Nullable | Meaning |
| --- | --- | --- | --- |
| `timestamp` | UTC datetime | no | **Bar open time**, not close time |
| `open` | float | no | First traded price in the bar |
| `high` | float | no | Highest price in the bar |
| `low` | float | no | Lowest price in the bar |
| `close` | float | no | Last traded price in the bar |
| `symbol` | string | raw/staged only | `XAU/USD` |
| `interval` | string | raw/staged only | `5min`, `15min`, `1h`, `4h` |
| `source` | string | raw/staged only | Provider/venue label, or `synthetic` |

Invariants for every row: prices finite and strictly positive; `high >= max(open, close)`; `low <= min(open, close)`; timestamps unique and sorted ascending; spacing equals the interval except for genuine market closures.

## Raw and staged layout

```
<data-root>/
  raw/
    XAU_USD/5min/20250101T0000_20250201T0000.parquet  # immutable request windows
    XAU_USD/15min/...
    XAU_USD_synthetic_5min.parquet                   # only when source=synthetic
  staged/
    XAU_USD_5min.parquet                             # deduplicated union of raw partitions
  manifests/
    ingest_XAU_USD_5min.json                         # completed windows + provider metadata
    prepared_XAU_USD.json                            # tensor build + hashes
```

Raw partitions are written atomically and never edited. `rebuild_staged` concatenates partitions, sorts by timestamp, keeps the last duplicate and writes atomically. The prepared manifest records source, row counts, split sizes, temporal width, normalizer statistics and array hashes.

Synthetic fixtures use `XAU_USD_synthetic_*` paths and `source='synthetic'`; they can never be confused with `XAU_USD_*` provider files.

## Encoded coordinates

| Coordinate | Definition | Model-space transform |
| --- | --- | --- |
| `g` | `ln(open / previous_close)` | standardized |
| `b` | `ln(close / open)` | standardized |
| `a_u` | inverse-softplus of `ln(high / max(open, close))` | standardized |
| `a_d` | inverse-softplus of `ln(min(open, close) / low)` | standardized |

`previous_close` is the close of the immediately preceding bar at the same resolution, never the previous target. For the first row of a frame there is no predecessor, so it is excluded during preparation.

## Temporal features (14 dimensions)

With the default `configs/temporal.yaml` (`include_sessions=true`, `include_events=false`):

| Index | Feature |
| --- | --- |
| 0 | `hour_sin` |
| 1 | `hour_cos` |
| 2 | `dow_sin` |
| 3 | `dow_cos` |
| 4 | `session_asia` |
| 5 | `session_london` |
| 6 | `session_new_york` |
| 7 | `session_overlap` |
| 8 | `asia_since_open` |
| 9 | `asia_until_close` |
| 10 | `london_since_open` |
| 11 | `london_until_close` |
| 12 | `new_york_since_open` |
| 13 | `new_york_until_close` |

Session clocks use `zoneinfo` (Tokyo, London, New York), so DST is handled by the IANA database. Event features add `2 * len(CATEGORIES)` columns when `include_events=true`; the checkpoint records the temporal width and inference refuses a mismatch.

## Sample indexing

One sample is one independent task window. For task `r` in `{m5, m15}` and first input index `a`:

| Key | Meaning |
| --- | --- |
| `a` | index of the first input candle |
| `x` | actual input coordinates `(W, 4)` |
| `x_temporal` | clock features for the input candles `(W, 14)` |
| `target` | actual normalized next candles `(W, 4)`, with `target[j] == x[j+1]` in-window |
| `target_prices` | decoded actual OHLC `(W, 4)` |
| `target_prev_close` | previous close for each target `(W,)` |
| `target_ts` | UTC bar-open timestamps of the targets `(W,)` |
| `h1` / `h4` | historical context tokens |
| `h1_temporal` / `h4_temporal` | context clock features |

The H1/H4 indices are frozen at `a`, the first input candle, not at each target. There is no parent, M15-child, aggregation or future-parent key in a task sample.

## Split manifest

`prepared_XAU_USD.json` contains:

```json
{
  "source": "twelvedata",
  "provider": "Twelve Data",
  "synthetic": false,
  "rows": {"5min": 245258, "15min": 82110, "1h": 20594, "4h": 4853},
  "boundaries": {"train_end": "2026-03-18T01:45:00Z", "val_end": "2026-07-22T18:45:00Z", "embargo_minutes": 60},
  "normalizer": {"mean": ["..."], "std": ["..."]},
  "hashes": {"normalizer": "e0c186f2f0b1ae3d"}
}
```

The prepared manifest records total staged rows and frozen boundaries, not a single split count. Split row counts differ by resolution: M5 has about three times as many rows as M15, and weekday filtering differs. `artifacts/multitask_dense/data_audit.json` is the authoritative source for raw, weekday, dense-block and target counts. Dense coverage is M5 5,250 train blocks / 156,710 targets, 817 / 26,112 validation, 816 / 26,097 test; M15 3,430 / 52,394, 545 / 8,704, 545 / 8,699. Duplicates are 0; training coverage is 99.406% / 99.408%, with only context-insufficient exclusions. Validation/test coverage is 100%. The manifest is versioned by array hashes, not by wall-clock time alone.

## Forecast log

`artifacts/predictions/predictions.jsonl` is append-only. Record types:

- `forecast`: `forecast_id`, `as_of`, `model_version`, full forecast payload, UTC timestamp, content hash.
- `actual`: the three realized M5 children.
- `evaluation`: scenario-ensemble mean MAE per coordinate, scenario count, and an explicit note that it is a point score.

API keys and provider secrets are redacted before any log write. Forecast ids are 24 hex characters; the redactor intentionally masks 32-hex strings, so a 32-hex id would be corrupted.
