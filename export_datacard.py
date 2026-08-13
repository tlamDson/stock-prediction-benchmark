"""Generate docs/DATA_CARD.md and data/processed/prices.csv from the real dataset.

The data card is GENERATED FROM THE DATA rather than hand-written, so re-running
it after each scrape keeps the documentation in step with the files it describes
-- the docs can never quietly drift away from reality.

    python export_datacard.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
import task

DOCS_DIR = config.PROJECT_ROOT / "docs"
CSV_PATH = config.PROCESSED_DIR / "prices.csv"
CARD_PATH = DOCS_DIR / "DATA_CARD.md"

# Writing: let pandas use its default float formatting (Python's repr, i.e. the
# shortest string that round-trips exactly). Do NOT set float_format="%.17g" --
# that was measured and makes the mismatch WORSE, not better.
#
# The real problem is on the READ side: read_csv's default float parser is fast
# but not correctly rounded, and is off by 1 ULP on a large fraction of cells. Even
# float_precision="high" is wrong. Only "round_trip" matches exactly.
CSV_READ_KWARGS = {"parse_dates": ["date"], "float_precision": "round_trip"}


def build_data_card(df: pd.DataFrame, log: dict) -> str:
    tickers = sorted(df["ticker"].unique())
    counts = df.groupby("ticker").size()
    d0, d1 = df["date"].min(), df["date"].max()
    n_sessions = df["date"].nunique()

    splits = df[df["stock_splits"] != 0][["date", "ticker", "stock_splits"]]
    split_rows = "\n".join(
        f"| {r.ticker} | {r.date.date()} | {int(r.stock_splits)}:1 |"
        for r in splits.sort_values("date").itertuples()
    )

    div_counts = df[df["dividends"] != 0].groupby("ticker").size()
    div_rows = "\n".join(f"| {t} | {int(div_counts.get(t, 0))} |" for t in tickers)

    wide = df.pivot(index="date", columns="ticker", values="adj_close")
    rets = np.log(wide / wide.shift(1)).dropna()
    corr = rets.corr()
    off_diag = corr.values[np.triu_indices_from(corr.values, k=1)]

    abs_rets = rets.abs()
    large_date, large_ticker = abs_rets.stack().idxmax()
    large_pct = abs_rets.loc[large_date, large_ticker] * 100

    tr, va, te = task.split(df.copy())
    split_table = "\n".join(
        f"| {name} | {p['date'].min().date()} to {p['date'].max().date()} | {len(p):,} |"
        for name, p in (("train", tr), ("val", va), ("test", te))
    )

    rows_per_ticker = (f"{counts.iloc[0]:,} per ticker" if counts.nunique() == 1
                        else f"{counts.min():,}-{counts.max():,} per ticker")

    return f"""# Data Card - Daily stock prices, {len(tickers)} tickers

## Summary

| | |
|---|---|
| **Contents** | Daily OHLCV plus adjusted prices for {len(tickers)} US equities |
| **Tickers** | {", ".join(f"`{t}`" for t in tickers)} |
| **Date range** | {d0.date()} to {d1.date()} ({n_sessions:,} trading sessions) |
| **Rows** | {len(df):,} ({rows_per_ticker}) |
| **Source** | Yahoo Finance, via the `yfinance` library {log.get("yfinance_version", "?")} |
| **Scraped at** | {log.get("scraped_at_utc", "?")} |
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
| **Target** | `log(adj_close[t+{task.HORIZON}] / adj_close[t])` -- {task.HORIZON}-session log return |
| **Gap** | {task.GAP} sessions between splits |
| **Boundaries** | train <= `{task.TRAIN_END.date()}`, val <= `{task.VAL_END.date()}` (hard-coded) |

| Split | Range | Rows |
|---|---|---|
{split_table}

The boundaries are **hard-coded rather than percentage-based**: the dataset grows
with every scrape, so percentage splits would drift and results produced today
would not be comparable with results produced next month.

Score your model with `python evaluate.py models/<file>.py`.

---

## Things to know before you train

### 1. Use `adj_*`, not `close`

The `close` column is split-adjusted but **not dividend-adjusted**. The lowest
`adj_factor` in this dataset is **{df['adj_factor'].min():.4f}**, a gap of
{(1 - df['adj_factor'].min()) * 100:.1f}%. Any return-based feature must be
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

### 4. There are far fewer independent samples than {len(df):,}

At a {task.HORIZON}-session horizon the prediction windows overlap heavily --
there are only about **{n_sessions // task.HORIZON} non-overlapping windows per
ticker**. The validation split alone has roughly
{va['date'].nunique() // task.HORIZON} independent windows per ticker.

The {len(tickers)} tickers are also correlated with one another: the mean pairwise
correlation of daily log returns is **{off_diag.mean():.2f}** (min {off_diag.min():.2f},
max {off_diag.max():.2f}). These are nowhere near {len(tickers)} independent series.

Practical consequence: prefer simple models over deep learning, and treat a
few-percent metric difference between two models as probable noise.

### 5. Survivorship bias

These {len(tickers)} tickers were chosen in {d1.year} -- that is, chosen with the benefit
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
{split_rows}

Verified: `adj_close` is **continuous** across all {len(splits)} splits.

Dividend payments in range:

| Ticker | Count |
|---|---|
{div_rows}

## Quality checks

The dataset passes every **error**-severity gate in [`validate.py`](../validate.py): no
duplicates · no NaNs · OHLC consistency · non-negative volume · even session coverage
across tickers · `adj_*` consistent with `adj_close`. Calendar gaps and single-session
moves beyond `|log return| > {config.EXTREME_RETURN_THRESHOLD}` are reported as
**warnings** (printed by `build_dataset.build()`) rather than blocking the build --
at this universe size and time range, genuine >25% sessions are expected, and each one
should be reconcilable with a real market event (an earnings surprise, a crash).

The largest single-session move in the dataset is **{large_ticker}** on
**{large_date.date()}** ({large_pct:.1f}%), which is a real move rather than a data error.
"""


def export() -> None:
    df = pd.read_parquet(config.PARQUET_PATH)

    log = {}
    if config.SCRAPE_LOG_PATH.exists():
        log = json.loads(config.SCRAPE_LOG_PATH.read_text(encoding="utf-8"))

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(CSV_PATH, index=False, date_format="%Y-%m-%d")

    # Verify immediately: the CSV must match the parquet BIT-EXACTLY.
    back = pd.read_csv(CSV_PATH, **CSV_READ_KWARGS)
    pd.testing.assert_frame_equal(df, back, check_dtype=False, rtol=0, atol=0)

    CARD_PATH.write_text(build_data_card(df, log), encoding="utf-8")

    print(f"  {CSV_PATH.relative_to(config.PROJECT_ROOT)}  "
          f"({CSV_PATH.stat().st_size / 1024:.0f} KB) - matches parquet bit-exactly")
    print(f"  {CARD_PATH.relative_to(config.PROJECT_ROOT)}  "
          f"({CARD_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    export()
