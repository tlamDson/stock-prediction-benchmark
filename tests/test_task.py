"""Tests for the shared task definition -- mostly guarding against data leakage.

If any test in this file fails, every model result in the repository becomes
suspect.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
import task  # noqa: E402
from evaluate import evaluate_model, load_model, metrics  # noqa: E402
from models.baseline_mean import MeanBaseline  # noqa: E402
from models.baseline_zero import ZeroBaseline  # noqa: E402


@pytest.fixture(scope="module")
def splits():
    return task.split()


# --- Leakage guards ---

def test_gap_between_train_and_val(splits):
    """The last training target looks HORIZON sessions ahead, so a gap is required."""
    train, val, _ = splits
    sessions = np.sort(task.load_dataset()["date"].unique())

    i_train_end = int(np.searchsorted(sessions, train["date"].max().to_datetime64()))
    i_val_start = int(np.searchsorted(sessions, val["date"].min().to_datetime64()))

    assert i_val_start - i_train_end >= task.GAP, (
        f"Only {i_val_start - i_train_end} sessions apart, need >= {task.GAP}"
    )


def test_gap_between_val_and_test(splits):
    _, val, test = splits
    sessions = np.sort(task.load_dataset()["date"].unique())

    i_val_end = int(np.searchsorted(sessions, val["date"].max().to_datetime64()))
    i_test_start = int(np.searchsorted(sessions, test["date"].min().to_datetime64()))

    assert i_test_start - i_val_end >= task.GAP


def test_splits_are_disjoint(splits):
    train, val, test = splits
    keys = [set(map(tuple, p[["ticker", "date"]].values)) for p in (train, val, test)]
    assert not keys[0] & keys[1]
    assert not keys[1] & keys[2]
    assert not keys[0] & keys[2]


def test_splits_are_chronological(splits):
    train, val, test = splits
    assert train["date"].max() < val["date"].min()
    assert val["date"].max() < test["date"].min()


def test_no_nan_target_in_splits(splits):
    for part in splits:
        assert part[task.TARGET_COL].notna().all()


def test_split_is_deterministic():
    a = task.split()
    b = task.split()
    for x, y in zip(a, b):
        pd.testing.assert_frame_equal(x, y)


# --- Target construction ---

def test_make_target_matches_formula():
    n = 60
    df = pd.DataFrame({
        "date": pd.bdate_range("2024-01-01", periods=n),
        "ticker": "AAA",
        "adj_close": np.linspace(100, 160, n),
    })
    out = task.make_target(df, horizon=5)

    expected = np.log(out["adj_close"].iloc[5] / out["adj_close"].iloc[0])
    assert out["target"].iloc[0] == pytest.approx(expected)
    assert out["target"].iloc[-5:].isna().all(), "the last 5 rows must have no target"


def test_make_target_does_not_bleed_across_tickers():
    """Without groupby('ticker'), one ticker's prices bleed into the next."""
    n = 20
    dates = pd.bdate_range("2024-01-01", periods=n)
    df = pd.concat([
        pd.DataFrame({"date": dates, "ticker": "AAA", "adj_close": 100.0}),
        pd.DataFrame({"date": dates, "ticker": "BBB", "adj_close": 5000.0}),
    ], ignore_index=True)

    out = task.make_target(df, horizon=3)

    # AAA comes first; its last 3 rows must be NaN, not BBB's prices.
    aaa = out[out["ticker"] == "AAA"].sort_values("date")
    assert aaa["target"].iloc[-3:].isna().all(), "target bled across tickers"
    # Price is constant, so the target must be 0, not log(5000/100).
    assert aaa["target"].iloc[:-3].abs().max() == pytest.approx(0.0)


def test_frozen_constants_unchanged():
    """Changing these makes every previous result incomparable."""
    assert task.HORIZON == 14
    assert task.GAP == 14
    assert task.TRAIN_END == pd.Timestamp("2024-08-07")
    assert task.VAL_END == pd.Timestamp("2025-08-05")
    assert task.PRICE_COL == "adj_close"


# --- Scoring harness ---

def test_metrics_perfect_prediction():
    y = np.array([0.1, -0.2, 0.3, -0.4])
    m = metrics(y, y.copy())
    assert m["rmse"] == pytest.approx(0.0)
    assert m["mae"] == pytest.approx(0.0)
    assert m["dir_acc"] == pytest.approx(1.0)


def test_metrics_directional_accuracy():
    y = np.array([1.0, 1.0, -1.0, -1.0])
    p = np.array([1.0, -1.0, -1.0, 1.0])  # 2 of 4 correct
    assert metrics(y, p)["dir_acc"] == pytest.approx(0.5)


def test_baselines_run_end_to_end(splits):
    train, val, _ = splits
    for model in (ZeroBaseline(), MeanBaseline()):
        overall, per_ticker = evaluate_model(model, train, val)
        assert np.isfinite(overall["rmse"])
        assert len(per_ticker) == val["ticker"].nunique()


def test_zero_baseline_predicts_zeros(splits):
    train, val, _ = splits
    m = ZeroBaseline()
    m.fit(train)
    assert (m.predict(val) == 0).all()


def test_mean_baseline_uses_train_only(splits):
    """The mean baseline must fit on train, never on val."""
    train, val, _ = splits
    m = MeanBaseline()
    m.fit(train)
    assert m.mu_ == pytest.approx(train[task.TARGET_COL].mean())
    assert m.mu_ != pytest.approx(val[task.TARGET_COL].mean())


def test_load_model_from_path():
    m = load_model(Path(__file__).resolve().parent.parent / "models" / "baseline_zero.py")
    assert isinstance(m, ZeroBaseline)
    assert m.name == "baseline-zero"


# --- Integrity of the committed dataset ---

def test_committed_parquet_is_readable_and_valid():
    """Read the parquet in the repo and re-run every quality gate against it.

    This is the safety net for git corrupting a binary file (e.g. core.autocrlf
    rewriting 0x0A -> 0x0D0A on Windows). If the file is damaged, this test fails
    here rather than silently reaching users.
    """
    import validate

    df = task.load_dataset()
    assert len(df) > 0

    errors = [i for i in validate.run_all(df) if i.severity == "error"]
    assert errors == [], f"committed dataset failed validation: {[str(e) for e in errors]}"


def test_committed_csv_matches_parquet():
    """The CSV export must match the parquet bit-exactly when read correctly."""
    csv_path = config.PROCESSED_DIR / "prices.csv"
    if not csv_path.exists():
        pytest.skip("prices.csv not generated -- run: python export_datacard.py")

    pq = pd.read_parquet(config.PARQUET_PATH)
    csv = pd.read_csv(csv_path, parse_dates=["date"], float_precision="round_trip")
    pd.testing.assert_frame_equal(pq, csv, check_dtype=False, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
