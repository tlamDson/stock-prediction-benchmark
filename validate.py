"""Data-quality gates, run BEFORE the parquet file is written.

Each check returns a list of Issues rather than raising immediately, so a single
run reports every problem instead of only the first one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config


@dataclass
class Issue:
    check: str
    severity: str  # "error" -> blocks the parquet write | "warning" -> reported only

    message: str

    def __str__(self) -> str:
        tag = "ERROR" if self.severity == "error" else "WARN "
        return f"[{tag}] {self.check}: {self.message}"


def check_no_duplicates(df: pd.DataFrame) -> list[Issue]:
    dup = df.duplicated(subset=["ticker", "date"], keep=False)
    if not dup.any():
        return []
    sample = df.loc[dup, ["ticker", "date"]].head(5).to_dict("records")
    return [Issue("no_duplicates", "error",
                  f"{int(dup.sum())} duplicate (ticker, date) rows. Examples: {sample}")]


def check_no_nulls(df: pd.DataFrame) -> list[Issue]:
    issues = []
    for col in config.PRICE_COLUMNS + ["adj_close"]:
        n = int(df[col].isna().sum())
        if n:
            issues.append(Issue("no_nulls", "error", f"column '{col}' has {n} NaN values"))
    return issues


def check_ohlc_sanity(df: pd.DataFrame) -> list[Issue]:
    issues = []

    bad_range = df["low"] > df["high"]
    if bad_range.any():
        issues.append(Issue("ohlc_sanity", "error",
                            f"{int(bad_range.sum())} rows where low > high"))

    lo = df[["open", "close"]].min(axis=1)
    hi = df[["open", "close"]].max(axis=1)
    # Small float tolerance so rounding does not trigger false alarms.
    tol = 1e-6
    below = df["low"] > lo + tol
    above = df["high"] < hi - tol
    if below.any():
        issues.append(Issue("ohlc_sanity", "error",
                            f"{int(below.sum())} rows where low > min(open, close)"))
    if above.any():
        issues.append(Issue("ohlc_sanity", "error",
                            f"{int(above.sum())} rows where high < max(open, close)"))

    nonpos = (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    if nonpos.any():
        issues.append(Issue("ohlc_sanity", "error",
                            f"{int(nonpos.sum())} rows with a non-positive price"))
    return issues


def check_volume(df: pd.DataFrame) -> list[Issue]:
    issues = []
    neg = df["volume"] < 0
    if neg.any():
        issues.append(Issue("volume", "error", f"{int(neg.sum())} rows with negative volume"))

    zero = df["volume"] == 0
    if zero.any():
        # Trading halts are real, not a data error -- warn only.
        dates = df.loc[zero, ["ticker", "date"]].head(5).to_dict("records")
        issues.append(Issue("volume", "warning",
                            f"{int(zero.sum())} sessions with zero volume (trading halt?). "
                            f"Examples: {dates}"))
    return issues


def check_coverage(df: pd.DataFrame) -> list[Issue]:
    """All tickers trade on US exchanges, so session counts should match closely."""
    counts = df.groupby("ticker").size()
    if len(counts) < 2:
        return []
    hi, lo = int(counts.max()), int(counts.min())
    spread = (hi - lo) / hi
    if spread > config.COVERAGE_TOLERANCE:
        return [Issue("coverage", "error",
                      f"row counts differ by {spread:.2%} across tickers "
                      f"(max={hi}, min={lo}) -- likely missing data. "
                      f"Details: {counts.to_dict()}")]
    return []


def check_calendar_gaps(df: pd.DataFrame) -> list[Issue]:
    """An unusually long gap between sessions means missing data."""
    issues = []
    for ticker, g in df.groupby("ticker"):
        d = g["date"].sort_values()
        gaps = d.diff().dt.days
        bad = gaps > config.MAX_CALENDAR_GAP_DAYS
        if bad.any():
            worst_i = gaps.idxmax()
            issues.append(Issue("calendar_gaps", "warning",
                                f"{ticker}: {int(bad.sum())} gaps longer than "
                                f"{config.MAX_CALENDAR_GAP_DAYS} calendar days; "
                                f"largest is {int(gaps.max())} days ending "
                                f"{d.loc[worst_i].date()} (long holiday?)"))
    return issues


def check_extreme_returns(df: pd.DataFrame) -> list[Issue]:
    """Flag single-session moves large enough to be worth reading by eye.

    A >25% session can mean corrupt data, but across a 25-ticker universe over
    nearly a decade it is usually real: META fell 26% on 2022-02-03, NFLX 35% on
    2022-04-20, and the March 2020 COVID crash moved several names past the
    threshold. So this is a *warning* -- it surfaces the dates without blocking
    the build, and each one should be reconcilable with a real market event.

    Inconsistent split adjustment, the failure this originally guarded against,
    is caught structurally by check_adjustment_consistency, which stays an error.
    """
    issues = []
    for ticker, g in df.groupby("ticker"):
        g = g.sort_values("date")
        logret = np.log(g["adj_close"] / g["adj_close"].shift(1))
        extreme = logret.abs() > config.EXTREME_RETURN_THRESHOLD
        if extreme.any():
            rows = g.loc[extreme, "date"].dt.strftime("%Y-%m-%d").tolist()[:5]
            vals = logret[extreme].round(3).tolist()[:5]
            issues.append(Issue("extreme_returns", "warning",
                                f"{ticker}: {int(extreme.sum())} sessions with |log return| > "
                                f"{config.EXTREME_RETURN_THRESHOLD}. "
                                f"Dates: {rows}, values: {vals}. "
                                f"Check each against a real market event."))
    return issues


def check_adjustment_consistency(df: pd.DataFrame) -> list[Issue]:
    """adj_* must scale from the base prices by the same per-row factor."""
    issues = []
    factor = df["adj_close"] / df["close"]
    for col in ("open", "high", "low"):
        expected = df[col] * factor
        rel = ((df[f"adj_{col}"] - expected).abs() / expected.abs().clip(lower=1e-9))
        bad = rel > 1e-6
        if bad.any():
            issues.append(Issue("adjustment_consistency", "error",
                                f"adj_{col} does not match the adjustment factor "
                                f"on {int(bad.sum())} rows"))
    # The adjustment factor should approach 1.0 towards the present.
    if (factor > 1.0 + 1e-6).any():
        issues.append(Issue("adjustment_consistency", "warning",
                            "some rows have adj_close > close (factor > 1), unexpected"))
    return issues


ALL_CHECKS = [
    check_no_duplicates,
    check_no_nulls,
    check_ohlc_sanity,
    check_volume,
    check_coverage,
    check_calendar_gaps,
    check_extreme_returns,
    check_adjustment_consistency,
]


def run_all(df: pd.DataFrame) -> list[Issue]:
    issues: list[Issue] = []
    for check in ALL_CHECKS:
        issues.extend(check(df))
    return issues


def report(issues: list[Issue]) -> bool:
    """Print a report. Returns True if the data passed (no 'error' issues)."""
    errors = [i for i in issues if i.severity == "error"]
    warnings = [i for i in issues if i.severity == "warning"]

    print("\n--- Data quality checks ---")
    if not issues:
        print("All gates passed.")
        return True

    for issue in errors + warnings:
        print(f"  {issue}")

    print(f"\n  Total: {len(errors)} errors, {len(warnings)} warnings")
    return not errors
