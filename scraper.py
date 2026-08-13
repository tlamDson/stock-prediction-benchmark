"""Fetch price data from Yahoo Finance. Safe to run repeatedly (idempotent).

Important note on price adjustment
----------------------------------
Yahoo returns SPLIT-ADJUSTED prices even when called with auto_adjust=False.
For example AAPL split 4:1 on 2020-08-31: the close for 2020-08-28 comes back as
124.80, not the price actually traded that day (~499). The 'Adj Close' column is
adjusted for both splits and dividends.

Consequence: there is NO way to obtain truly raw prices. Every time a new split
occurs, the entire history is rescaled. That makes detect_drift() below a
mandatory safety net, not an optional extra: it compares the overlapping window
against stored data, detects the rescale, and forces a full re-fetch of that
ticker. Skip it and the dataset gains a fake price jump at the split date that
is very hard to spot by eye.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf
from yfinance.exceptions import YFRateLimitError

import config

# Map Yahoo column names to snake_case.
_COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "stock_splits",
}

STORED_COLUMNS = [
    "open", "high", "low", "close", "adj_close",
    "volume", "dividends", "stock_splits",
]


class ScrapeError(RuntimeError):
    """An unrecoverable failure while fetching a ticker."""


def _with_retry(fn, *, what: str):
    """Call fn() with exponential backoff. Yahoo throttles easily, so this matters."""
    last_exc: Exception | None = None
    for attempt in range(config.MAX_RETRIES):
        try:
            return fn()
        except YFRateLimitError as exc:
            last_exc = exc
            wait = config.RETRY_BACKOFF_BASE ** (attempt + 1)
            print(f"  [rate-limit] {what}: waiting {wait}s before retry "
                  f"({attempt + 1}/{config.MAX_RETRIES})")
            time.sleep(wait)
        except Exception as exc:  # network error / malformed JSON / timeout
            last_exc = exc
            wait = config.RETRY_BACKOFF_BASE ** (attempt + 1)
            print(f"  [error] {what}: {type(exc).__name__}: {exc} "
                  f"-> waiting {wait}s ({attempt + 1}/{config.MAX_RETRIES})")
            time.sleep(wait)
    raise ScrapeError(f"Failed after {config.MAX_RETRIES} attempts: {what}") from last_exc


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw yfinance frame into the stable storage format.

    - The index is tz-aware (America/New_York); convert to naive dates so merges
      behave identically across machines in different time zones.
    - Rename columns to snake_case.
    """
    if df.empty:
        return pd.DataFrame(columns=STORED_COLUMNS,
                            index=pd.DatetimeIndex([], name="date"))

    out = df.rename(columns=_COLUMN_MAP).copy()

    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "date"

    missing = [c for c in STORED_COLUMNS if c not in out.columns]
    if missing:
        raise ScrapeError(f"Yahoo returned no data for columns: {missing}")

    out = out[STORED_COLUMNS]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def fetch_ticker(ticker: str, start: str | datetime, end: str | datetime | None = None
                 ) -> pd.DataFrame:
    """Fetch price history for one ticker.

    yfinance treats `end` as exclusive, so we add one day to include the last session.
    """
    end_dt = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
    end_exclusive = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")
    start_str = pd.Timestamp(start).strftime("%Y-%m-%d")

    def _call():
        return yf.Ticker(ticker).history(
            start=start_str,
            end=end_exclusive,
            interval=config.INTERVAL,
            auto_adjust=False,
            actions=True,
        )

    raw = _with_retry(_call, what=f"{ticker} from {start_str}")
    return normalize(raw)


def load_existing(ticker: str) -> pd.DataFrame | None:
    """Read the stored CSV for a ticker, or None if it does not exist yet."""
    path = config.raw_path(ticker)
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col="date", parse_dates=["date"])
    df.index = pd.DatetimeIndex(df.index).normalize()
    df.index.name = "date"
    return df.sort_index()


def merge_incremental(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Merge stored and freshly fetched data, preferring the fresh rows on overlap.

    This is what makes the pipeline idempotent: running it ten times produces
    exactly the same result as running it once.
    """
    if old is None or old.empty:
        return new.sort_index()
    if new.empty:
        return old.sort_index()

    combined = pd.concat([old, new])
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def detect_drift(old: pd.DataFrame, new: pd.DataFrame,
                 tol: float = config.DRIFT_TOLERANCE) -> tuple[bool, str]:
    """Check whether Yahoo has rescaled history, using the overlapping dates.

    Returns (drift_detected, description). Drift means the stored data is stale
    and must be replaced wholesale rather than merged.
    """
    if old is None or old.empty or new.empty:
        return False, ""

    shared = old.index.intersection(new.index)
    if len(shared) == 0:
        return False, ""

    for col in ("close", "adj_close"):
        a = old.loc[shared, col].astype(float)
        b = new.loc[shared, col].astype(float)
        denom = b.abs().where(b.abs() > 0, 1.0)
        rel = ((a - b).abs() / denom)
        worst = rel.max()
        if worst > tol:
            when = rel.idxmax()
            return True, (f"column '{col}' differs by {worst:.4%} on {when.date()} "
                          f"(stored={a.loc[when]:.4f}, fetched={b.loc[when]:.4f})")
    return False, ""


def scrape_ticker(ticker: str, *, start: str | None = None, end: str | None = None,
                  force_full: bool = False) -> dict:
    """Fetch or update one ticker, write its CSV, and return a summary dict."""
    full_start = start or config.START_DATE
    existing = None if force_full else load_existing(ticker)

    if existing is not None and not existing.empty:
        # Re-fetch OVERLAP_DAYS sessions of overlap so drift can be detected.
        overlap_start = existing.index[-config.OVERLAP_DAYS:][0]
        fetch_start = overlap_start
        mode = "incremental"
    else:
        fetch_start = full_start
        mode = "full"

    fresh = fetch_ticker(ticker, fetch_start, end)

    drift, detail = detect_drift(existing, fresh)
    if drift:
        print(f"  [drift] {ticker}: {detail}")
        print(f"  [drift] {ticker}: Yahoo rescaled history -> re-fetching from {full_start}")
        fresh = fetch_ticker(ticker, full_start, end)
        merged = fresh.sort_index()  # replace outright; do NOT merge with stale data
        mode = "full-refetch"
    else:
        merged = merge_incremental(existing, fresh)

    config.ensure_dirs()
    merged.to_csv(config.raw_path(ticker), index=True, date_format="%Y-%m-%d")

    added = len(merged) - (0 if existing is None else len(existing))
    return {
        "ticker": ticker,
        "mode": mode,
        "drift_detected": drift,
        "drift_detail": detail,
        "first_date": merged.index[0].strftime("%Y-%m-%d") if len(merged) else None,
        "last_date": merged.index[-1].strftime("%Y-%m-%d") if len(merged) else None,
        "row_count": int(len(merged)),
        "rows_added": int(added),
    }


def scrape_all(tickers: list[str], *, start: str | None = None, end: str | None = None,
               force_full: bool = False) -> list[dict]:
    """Fetch tickers one at a time.

    Sequential takes a couple of minutes for a few dozen tickers, and unlike
    yf.download() with multiple symbols, one failing ticker does not take down
    the whole batch.
    """
    results = []
    for i, ticker in enumerate(tickers):
        print(f"[{i + 1}/{len(tickers)}] {ticker} ...")
        info = scrape_ticker(ticker, start=start, end=end, force_full=force_full)
        print(f"  -> {info['row_count']} rows ({info['first_date']} .. {info['last_date']}), "
              f"mode={info['mode']}, added {info['rows_added']}")
        results.append(info)
        if i < len(tickers) - 1:
            time.sleep(config.REQUEST_DELAY)
    return results


def plan_scrape(tickers: list[str], *, start: str | None = None,
                force_full: bool = False) -> list[dict]:
    """Work out what would be fetched, without touching the network (for --dry-run)."""
    full_start = start or config.START_DATE
    plan = []
    for ticker in tickers:
        existing = None if force_full else load_existing(ticker)
        if existing is not None and not existing.empty:
            overlap_start = existing.index[-config.OVERLAP_DAYS:][0]
            plan.append({
                "ticker": ticker,
                "mode": "incremental",
                "fetch_from": overlap_start.strftime("%Y-%m-%d"),
                "existing_rows": int(len(existing)),
                "existing_last": existing.index[-1].strftime("%Y-%m-%d"),
            })
        else:
            plan.append({
                "ticker": ticker,
                "mode": "full",
                "fetch_from": full_start,
                "existing_rows": 0,
                "existing_last": None,
            })
    return plan
