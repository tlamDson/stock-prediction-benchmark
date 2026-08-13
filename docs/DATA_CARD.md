# Data Card - Daily stock prices, 25 tickers

## Summary

| | |
|---|---|
| **Contents** | Daily OHLCV plus adjusted prices for 25 US equities |
| **Tickers** | `AAPL`, `AMZN`, `AVGO`, `CAT`, `CVX`, `DIS`, `GOOGL`, `HD`, `JNJ`, `JPM`, `KO`, `LLY`, `MA`, `MCD`, `META`, `MSFT`, `NFLX`, `NVDA`, `ORCL`, `PG`, `TSLA`, `UNH`, `V`, `WMT`, `XOM` |
| **Date range** | 2017-01-03 to 2026-08-13 (2,416 trading sessions) |
| **Rows** | 60,400 (2,416 per ticker) |
| **Source** | Yahoo Finance, via the `yfinance` library 1.6.0 |
| **Scraped at** | 2026-08-13T15:13:22+00:00 |
| **Price unit** | USD |
| **Time zone** | `date` is a US market session date, timezone-naive |

## Files

| File | Description |
|---|---|
| `data/processed/prices.parquet` | Primary file. `pd.read_parquet(...)` |
| `data/processed/prices.csv` | Identical contents, for tools without parquet support |
| `data/raw/*.csv` | Per-ticker raw data, used for incremental updates |
| `data/metadata/scrape_log.json` | Provenance of the most recent scrape |

**If you read the CSV, use:**

```python
pd.read_csv("data/processed/prices.csv", parse_dates=["date"],
            float_precision="round_trip")
```

Without `float_precision="round_trip"`, pandas' default float parser is off by
1 ULP on a large fraction of cells -- numerically harmless, but the CSV then
no longer matches the parquet bit-for-bit. With it, the two files match exactly.
Reading the parquet remains the safest option.

## Column reference

| Column | Type | Meaning |
|---|---|---|
| `date` | date | Trading session date |
| `ticker` | string | Ticker symbol |
| `open` `high` `low` `close` | float | Session prices. **Split-adjusted, NOT dividend-adjusted** |
| `volume` | int | Shares traded, scaled by the split ratio |
| `adj_open` `adj_high` `adj_low` `adj_close` | float | **Fully adjusted** for both splits and dividends |
| `adj_factor` | float | `= adj_close / close` |
| `dividends` | float | Dividend paid that day (USD/share), `0` if none |
| `stock_splits` | float | Split ratio that day, `0` if none |

**0 NaN cells**, **0 duplicate** `(date, ticker)` rows.

---

## Shared rules for this repository

This repo is set up for several people to contribute models. To keep results
comparable, the rules of the game are locked in [`task.py`](../task.py) --
**do not edit that file**:

| | |
|---|---|
| **Target** | `log(adj_close[t+14] / adj_close[t])` -- 14-session log return |
| **Gap** | 14 sessions between splits |
| **Boundaries** | train <= `2024-08-07`, val <= `2025-08-05` (hard-coded) |

| Split | Range | Rows |
|---|---|---|
| train | 2017-01-03 to 2024-08-07 | 47,775 |
| val | 2024-08-28 to 2025-08-05 | 5,850 |
| test | 2025-08-26 to 2026-07-24 | 5,725 |

The boundaries are **hard-coded rather than percentage-based**: the dataset grows
with every scrape, so percentage splits would drift and results produced today
would not be comparable with results produced next month.

Score your model with `python evaluate.py models/<file>.py`.

---

## Things to know before you train

### 1. Use `adj_*`, not `close`

The `close` column is split-adjusted but **not dividend-adjusted**. The lowest
`adj_factor` in this dataset is **0.6592**, a gap of
34.1%. Any return-based feature must be
computed from `adj_close`.

### 2. Predict *returns*, not *prices*

With an absolute price target, a model scores R^2 ~ 0.99 just by repeating
today's price -- impressive and meaningless. `task.make_target()` handles this
correctly for you.

### 3. You can still leak data inside your own model

`task.split()` handles the split correctly, but the `BaseModel` interface hands
you a raw DataFrame, so leakage remains possible. The three common mistakes:

- Fitting a scaler or imputer on the full dataset instead of on `train` only
- Rolling features without `.shift(1)` after `.rolling()`, so the window includes
  the very day being predicted
- Using the `target` column as a feature (it is present in the frame passed to
  `predict`)

### 4. There are far fewer independent samples than 60,400

At a 14-session horizon the prediction windows overlap heavily --
there are only about **172 non-overlapping windows per
ticker**. The validation split alone has roughly
16 independent windows per ticker.

The 25 tickers are also correlated with one another: the mean pairwise
correlation of daily log returns is **0.34** (min 0.06,
max 0.90). These are nowhere near 25 independent series.

Practical consequence: prefer simple models over deep learning, and treat a
few-percent metric difference between two models as probable noise.

### 5. Survivorship bias

These 25 tickers were chosen in 2026 -- that is, chosen with the benefit
of knowing they did well. Nothing in the dataset went bankrupt or was delisted. A
model evaluated here will look better than the same model applied to a basket
selected at the start of the period. This is not a data defect, but it must be
stated when reporting results.

### 6. This is a point-in-time snapshot

Yahoo **restates historical prices retroactively**: when a new split occurs, the
entire history for that ticker is rescaled. Re-scraping months from now may
therefore return different historical values than this file.

That is why the data is committed to the repository. Use the committed snapshot
rather than re-scraping, or your results will not be comparable with anyone
else's.

---

## Corporate actions handled

| Ticker | Date | Ratio |
|---|---|---|
| AAPL | 2020-08-31 | 4:1 |
| TSLA | 2020-08-31 | 5:1 |
| NVDA | 2021-07-20 | 4:1 |
| AMZN | 2022-06-06 | 20:1 |
| GOOGL | 2022-07-18 | 20:1 |
| TSLA | 2022-08-25 | 3:1 |
| WMT | 2024-02-26 | 3:1 |
| NVDA | 2024-06-10 | 10:1 |
| AVGO | 2024-07-15 | 10:1 |
| NFLX | 2025-11-17 | 10:1 |

Verified: `adj_close` is **continuous** across all 10 splits.

Dividend payments in range:

| Ticker | Count |
|---|---|
| AAPL | 39 |
| AMZN | 0 |
| AVGO | 38 |
| CAT | 39 |
| CVX | 38 |
| DIS | 12 |
| GOOGL | 9 |
| HD | 38 |
| JNJ | 38 |
| JPM | 39 |
| KO | 38 |
| LLY | 38 |
| MA | 39 |
| MCD | 38 |
| META | 10 |
| MSFT | 38 |
| NFLX | 0 |
| NVDA | 38 |
| ORCL | 39 |
| PG | 39 |
| TSLA | 0 |
| UNH | 38 |
| V | 39 |
| WMT | 38 |
| XOM | 38 |

## Quality checks

The dataset passes every **error**-severity gate in [`validate.py`](../validate.py): no
duplicates · no NaNs · OHLC consistency · non-negative volume · even session coverage
across tickers · `adj_*` consistent with `adj_close`. Calendar gaps and single-session
moves beyond `|log return| > 0.25` are reported as
**warnings** (printed by `build_dataset.build()`) rather than blocking the build --
at this universe size and time range, genuine >25% sessions are expected, and each one
should be reconcilable with a real market event (an earnings surprise, a crash).

The largest single-session move in the dataset is **NFLX** on
**2022-04-20** (43.3%), which is a real move rather than a data error.
