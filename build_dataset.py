"""Combine raw CSVs into a long-format, adjusted dataset and write it as parquet.

On price adjustment: Yahoo already applies split adjustment to the close column,
and supplies 'Adj Close' adjusted for both splits and dividends. So rather than
reconstructing CRSP-style factors ourselves (easy to get wrong), we take the
factor straight from Yahoo:

    adj_factor = adj_close / close

and apply it to open/high/low. This guarantees the adjusted OHLC is always
consistent with adj_close, and check_adjustment_consistency() in validate.py
verifies exactly that.

Volume needs no further adjustment: Yahoo already scales it by the split ratio
(e.g. AAPL 2020-08-28 returns 187.6M, which is the actual 46.9M times 4).
"""

from __future__ import annotations

import sys

import pandas as pd

import config
import validate
from scraper import load_existing


def load_long(tickers: list[str]) -> pd.DataFrame:
    """Read every raw CSV and combine them into long format."""
    frames = []
    missing = []
    for ticker in tickers:
        df = load_existing(ticker)
        if df is None or df.empty:
            missing.append(ticker)
            continue
        df = df.reset_index()
        df.insert(1, "ticker", ticker)
        frames.append(df)

    if missing:
        raise FileNotFoundError(
            f"No raw data for: {missing}. Run `python run_scrape.py` first."
        )

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)


def add_adjusted(df: pd.DataFrame) -> pd.DataFrame:
    """Derive adj_open / adj_high / adj_low from Yahoo's own adjustment factor."""
    out = df.copy()
    factor = out["adj_close"] / out["close"]
    for col in ("open", "high", "low"):
        out[f"adj_{col}"] = out[col] * factor
    out["adj_factor"] = factor
    return out


COLUMN_ORDER = [
    "date", "ticker",
    # Base prices (split-adjusted by Yahoo, not dividend-adjusted) -- for cross-checking.
    "open", "high", "low", "close", "volume",
    # Fully adjusted prices -- USE THESE for modelling.
    "adj_open", "adj_high", "adj_low", "adj_close",
    "adj_factor",
    "dividends", "stock_splits",
]


def build(tickers: list[str] | None = None, *, strict: bool = True) -> pd.DataFrame:
    """Read raw -> adjust -> validate -> write parquet. Returns the final frame."""
    tickers = tickers or config.TICKERS

    df = load_long(tickers)
    df = add_adjusted(df)
    df = df[COLUMN_ORDER]

    issues = validate.run_all(df)
    passed = validate.report(issues)

    if not passed and strict:
        print("\nNOT writing parquet: the data failed validation.")
        print("Re-run with --no-strict if you have reviewed and accepted the errors above.")
        raise SystemExit(2)

    config.ensure_dirs()
    df.to_parquet(config.PARQUET_PATH, engine="pyarrow",
                  compression="snappy", index=False)

    print(f"\nWrote {config.PARQUET_PATH}")
    print(f"  {len(df):,} rows x {len(df.columns)} columns")
    print(f"  Date range: {df['date'].min().date()} .. {df['date'].max().date()}")
    print(f"  Rows per ticker: {df.groupby('ticker').size().to_dict()}")
    return df


if __name__ == "__main__":
    build(strict="--no-strict" not in sys.argv)
