"""Tests for the quality gates and for idempotency. No network access."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import validate  # noqa: E402
from build_dataset import add_adjusted  # noqa: E402
from scraper import merge_incremental  # noqa: E402


def make_frame(n: int = 40, ticker: str = "TEST", start_price: float = 100.0
               ) -> pd.DataFrame:
    """A valid price frame: steady rise, consistent OHLC, no corporate actions."""
    dates = pd.bdate_range("2024-01-01", periods=n)
    close = start_price * (1.0 + np.arange(n) * 0.001)
    df = pd.DataFrame({
        "date": dates,
        "ticker": ticker,
        "open": close * 0.998,
        "high": close * 1.005,
        "low": close * 0.995,
        "close": close,
        "volume": np.full(n, 1_000_000, dtype="int64"),
        "adj_close": close,  # no dividends yet, so the factor is 1
        "dividends": 0.0,
        "stock_splits": 0.0,
    })
    return add_adjusted(df)


def errors_of(issues, check_name):
    return [i for i in issues if i.check == check_name and i.severity == "error"]


def test_clean_frame_passes_all_checks():
    issues = validate.run_all(make_frame())
    errors = [i for i in issues if i.severity == "error"]
    assert errors == [], f"clean data reported errors: {[str(e) for e in errors]}"


def test_ohlc_sanity_catches_high_below_low():
    df = make_frame()
    df.loc[5, "high"] = df.loc[5, "low"] - 1.0
    assert errors_of(validate.check_ohlc_sanity(df), "ohlc_sanity")


def test_ohlc_sanity_catches_close_outside_range():
    df = make_frame()
    df.loc[7, "close"] = df.loc[7, "high"] * 2  # close above high
    assert errors_of(validate.check_ohlc_sanity(df), "ohlc_sanity")


def test_no_duplicates_catches_repeated_row():
    df = make_frame()
    df = pd.concat([df, df.iloc[[3]]], ignore_index=True)
    assert errors_of(validate.check_no_duplicates(df), "no_duplicates")


def test_extreme_returns_catches_unadjusted_split_jump():
    """The main trap: a 20x jump with no corresponding split adjustment.

    A warning, not an error -- see check_extreme_returns' docstring -- but it must
    still be surfaced.
    """
    df = make_frame(n=40)
    df.loc[20:, "adj_close"] = df.loc[20:, "adj_close"] * 20
    issues = validate.check_extreme_returns(df)
    assert issues, "failed to catch a 20x jump from an unadjusted split"
    assert issues[0].severity == "warning"
    assert "2024-01-26" in str(issues[0]) or "log return" in str(issues[0])


def test_extreme_returns_allows_covid_scale_crash():
    """A -13% session like March 2020 is real and must not be flagged at all."""
    df = make_frame(n=40)
    df.loc[20:, "adj_close"] = df.loc[20:, "adj_close"] * 0.87
    assert not validate.check_extreme_returns(df)


def test_coverage_catches_missing_rows_in_one_ticker():
    a = make_frame(n=40, ticker="AAA")
    b = make_frame(n=20, ticker="BBB")  # half the rows
    df = pd.concat([a, b], ignore_index=True)
    assert errors_of(validate.check_coverage(df), "coverage")


def test_adjustment_consistency_catches_mismatched_factor():
    df = make_frame()
    df.loc[10, "adj_open"] = df.loc[10, "adj_open"] * 1.5
    assert errors_of(validate.check_adjustment_consistency(df), "adjustment_consistency")


def test_nulls_are_caught():
    df = make_frame()
    df.loc[4, "close"] = np.nan
    assert errors_of(validate.check_no_nulls(df), "no_nulls")


# --- Idempotency ---

def indexed_frame(n: int, start: str = "2024-01-01") -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame(
        {"close": np.arange(n, dtype="float64"), "volume": np.arange(n)},
        index=pd.DatetimeIndex(dates, name="date"),
    )


def test_merge_incremental_is_idempotent():
    old = indexed_frame(30)
    new = indexed_frame(10, start="2024-02-05")

    once = merge_incremental(old, new)
    twice = merge_incremental(once, new)
    thrice = merge_incremental(twice, new)

    pd.testing.assert_frame_equal(once, twice)
    pd.testing.assert_frame_equal(twice, thrice)


def test_merge_incremental_prefers_new_values_on_overlap():
    old = indexed_frame(30)
    new = old.iloc[-5:].copy()
    new["close"] = 999.0

    merged = merge_incremental(old, new)
    assert len(merged) == 30, "an overwrite must not change the row count"
    assert (merged["close"].iloc[-5:] == 999.0).all()


def test_merge_incremental_handles_empty_inputs():
    old = indexed_frame(10)
    empty = old.iloc[0:0]

    pd.testing.assert_frame_equal(merge_incremental(old, empty), old)
    pd.testing.assert_frame_equal(merge_incremental(empty, old), old)
    pd.testing.assert_frame_equal(merge_incremental(None, old), old)


# --- Drift detection ---

def test_detect_drift_flags_retroactive_rescale():
    """Simulates exactly what Yahoo does when a new split occurs."""
    from scraper import detect_drift

    old = pd.DataFrame(
        {"close": [100.0, 101.0, 102.0], "adj_close": [100.0, 101.0, 102.0]},
        index=pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=3), name="date"),
    )
    new = old / 4.0  # a 4:1 split rescales the whole history

    drift, detail = detect_drift(old, new)
    assert drift, "failed to detect Yahoo rescaling history"
    assert "close" in detail


def test_detect_drift_ignores_identical_data():
    from scraper import detect_drift

    old = pd.DataFrame(
        {"close": [100.0, 101.0], "adj_close": [100.0, 101.0]},
        index=pd.DatetimeIndex(pd.bdate_range("2024-01-01", periods=2), name="date"),
    )
    drift, _ = detect_drift(old, old.copy())
    assert not drift


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
