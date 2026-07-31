# Data Card - Daily stock prices, 5 tickers

## Summary

| | |
|---|---|
| **Contents** | Daily OHLCV plus adjusted prices for 5 US equities |
| **Tickers** | `AAPL`, `AMZN`, `GOOGL`, `JPM`, `MSFT` |
| **Date range** | 2020-01-02 to 2026-07-30 (1,652 trading sessions) |
| **Rows** | 8,260 (1,652 per ticker) |
| **Source** | Yahoo Finance, via the `yfinance` library 1.5.2 |
| **Scraped at** | 2026-07-31T10:04:59+00:00 |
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
1 ULP on roughly 6,500 of 8,260 cells -- numerically harmless, but the CSV then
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
| train | 2020-01-02 to 2024-08-07 | 5,785 |
| val | 2024-08-28 to 2025-08-05 | 1,170 |
| test | 2025-08-26 to 2026-07-10 | 1,095 |

The boundaries are **hard-coded rather than percentage-based**: the dataset grows
with every scrape, so percentage splits would drift and results produced today
would not be comparable with results produced next month.

Score your model with `python evaluate.py models/<file>.py`.

---

## Things to know before you train

### 1. Use `adj_*`, not `close`

The `close` column is split-adjusted but **not dividend-adjusted**. The lowest
`adj_factor` in this dataset is **0.8356**, a gap of
16.4%. Any return-based feature must be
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

### 4. There are far fewer independent samples than 8,260

At a 14-session horizon the prediction windows overlap heavily --
there are only about **118 non-overlapping windows per
ticker**. The validation split alone has roughly
16 independent windows per ticker.

The five tickers are also highly correlated: the mean pairwise correlation of
daily log returns is **0.52** (min 0.29, max
0.65). These are nowhere near five independent series.

Practical consequence: prefer simple models over deep learning, and treat a
few-percent metric difference between two models as probable noise.

### 5. Survivorship bias

These five tickers were chosen in 2026 -- that is, chosen with the benefit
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
| AMZN | 2022-06-06 | 20:1 |
| GOOGL | 2022-07-18 | 20:1 |

Verified: `adj_close` is **continuous** across all 3 splits.

Dividend payments in range:

| Ticker | Count |
|---|---|
| AAPL | 26 |
| AMZN | 0 |
| GOOGL | 9 |
| JPM | 27 |
| MSFT | 26 |

## Quality checks

The dataset passes all 8 gates in [`validate.py`](../validate.py): no duplicates ·
no NaNs · OHLC consistency · non-negative volume · even session coverage across
tickers · no unexpected calendar gaps · no `|log return| > 0.25` · `adj_*`
consistent with `adj_close`.

The largest move in the dataset is the March 2020 COVID crash
(+/-16.6%), which is a real move rather than a data error.
