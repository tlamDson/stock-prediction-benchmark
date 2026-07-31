"""The shared task definition that every contributed model is scored against.

DO NOT CHANGE THE CONSTANTS IN THIS FILE.

Why this file exists: if everyone defines their own target and their own
train/test split, results are not comparable across models, and some people will
leak data without noticing and report impressive-looking numbers. This file locks
down the rules of the game; features and algorithms are yours.

The task
--------
For each (ticker, date), predict the log return of adj_close HORIZON sessions ahead:

    target = log( adj_close[t + HORIZON] / adj_close[t] )

Note this is a RETURN, not a PRICE. With an absolute price target a model can
score R^2 ~ 0.99 simply by repeating today's price -- an impressive number that
means nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

# --- Frozen constants ---
HORIZON = 14  # sessions ahead to predict
GAP = HORIZON  # sessions left empty between splits

# The split boundaries are HARD-CODED rather than derived from a 70/15/15 ratio.
# Reason: the dataset grows with every scrape. With percentage-based boundaries
# the train/test frontier drifts, and results produced today would not be
# comparable with results produced next month. Hard-coding keeps the training
# split byte-for-byte identical over time.
TRAIN_END = pd.Timestamp("2024-08-07")
VAL_END = pd.Timestamp("2025-08-05")

TARGET_COL = "target"
PRICE_COL = "adj_close"  # ALWAYS the adjusted price, never 'close'


def load_dataset() -> pd.DataFrame:
    """Load the cleaned dataset from parquet."""
    if not config.PARQUET_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {config.PARQUET_PATH}.\n"
            f"If you have just cloned the repo this file should already be there. "
            f"Otherwise run: python run_scrape.py"
        )
    df = pd.read_parquet(config.PARQUET_PATH)
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


def make_target(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Add the target column: log return over the next HORIZON sessions.

    The groupby('ticker') is essential. Without it, one ticker's prices bleed
    into the next at the boundaries, producing garbage targets at those points.
    """
    out = df.sort_values(["ticker", "date"]).copy()
    future = out.groupby("ticker")[PRICE_COL].shift(-horizon)
    out[TARGET_COL] = np.log(future / out[PRICE_COL])
    return out


def split(df: pd.DataFrame | None = None, *, horizon: int = HORIZON
          ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically into train/val/test, leaving a gap between them.

    The gap is required: the target for the last day of training looks HORIZON
    sessions ahead, which reaches into the validation period. Without a gap the
    scores come out inflated.

    Returns three frames with NaN-target rows already dropped.
    """
    if df is None:
        df = load_dataset()
    if TARGET_COL not in df.columns:
        df = make_target(df, horizon)

    df = df[df[TARGET_COL].notna()].copy()

    sessions = np.sort(df["date"].unique())

    def _shift_forward(boundary: pd.Timestamp, n: int) -> pd.Timestamp:
        """Move forward n trading sessions from a boundary date."""
        after = sessions[sessions > np.datetime64(boundary)]
        if len(after) <= n:
            raise ValueError(
                f"Not enough sessions after {boundary.date()} to leave a {n}-session "
                f"gap. The dataset may be too short."
            )
        return pd.Timestamp(after[n - 1])

    val_start = _shift_forward(TRAIN_END, GAP)
    test_start = _shift_forward(VAL_END, GAP)

    train = df[df["date"] <= TRAIN_END]
    val = df[(df["date"] > val_start) & (df["date"] <= VAL_END)]
    test = df[df["date"] > test_start]

    return (train.reset_index(drop=True),
            val.reset_index(drop=True),
            test.reset_index(drop=True))


def describe_split(train: pd.DataFrame, val: pd.DataFrame,
                   test: pd.DataFrame) -> str:
    """A summary table so you can see exactly what you are training on."""
    lines = [
        f"Task: predict the {HORIZON}-session log return of {PRICE_COL}",
        f"Gap between splits: {GAP} sessions",
        "",
        f"{'Split':<8}{'From':<14}{'To':<14}{'Rows':>8}{'Tickers':>9}",
        "-" * 53,
    ]
    for name, part in (("train", train), ("val", val), ("test", test)):
        lines.append(
            f"{name:<8}{str(part['date'].min().date()):<14}"
            f"{str(part['date'].max().date()):<14}"
            f"{len(part):>8,}{part['ticker'].nunique():>9}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    tr, va, te = split()
    print(describe_split(tr, va, te))
    print(f"\nTarget distribution on train: mean={tr[TARGET_COL].mean():+.4f}  "
          f"std={tr[TARGET_COL].std():.4f}")
