"""Scoring harness. Everyone runs this same file, so results are comparable.

    python evaluate.py models/baseline_zero.py
    python evaluate.py models/my_model.py
    python evaluate.py models/my_model.py --split test    # only once you are done

Scores against the VALIDATION split by default. Reaching the test split requires
an explicit --split test. That is deliberate: the test split should be used
EXACTLY ONCE, after the model is finalised. If you tune against the test score,
the final number stops meaning anything.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import task
from models.base import BaseModel
from models.baseline_zero import ZeroBaseline

MODELS_DIR = Path(__file__).resolve().parent / "models"


def load_model(path: str | Path) -> BaseModel:
    """Load a model class from a .py file path."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find {path}")

    resolved = path.resolve()
    if resolved.parent == MODELS_DIR and resolved.suffix == ".py":
        # The file lives inside the models/ package, so import it as part of the
        # package. Using spec_from_file_location here would create a second,
        # separate module object, yielding two same-named but distinct classes.
        module = importlib.import_module(f"models.{resolved.stem}")
    else:
        # Model kept outside the package (e.g. a scratch file) -- load by path.
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)

    candidates = [
        obj for _, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, BaseModel)
        and obj is not BaseModel
        and not inspect.isabstract(obj)
        and obj.__module__ == module.__name__
    ]
    if not candidates:
        raise ValueError(
            f"{path} defines no class inheriting from BaseModel.\n"
            f"See models/baseline_zero.py for a template."
        )
    if len(candidates) > 1:
        names = [c.__name__ for c in candidates]
        raise ValueError(f"{path} defines more than one model: {names}. One model per file.")

    return candidates[0]()


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))

    # Directional accuracy is computed only on non-zero predictions: a model that
    # always predicts zero has no defined "direction".
    nz = y_pred != 0
    if nz.any():
        da = float(np.mean(np.sign(y_pred[nz]) == np.sign(y_true[nz])))
    else:
        da = float("nan")

    # Spearman is undefined when either side is constant (e.g. the zero baseline).
    if np.ptp(y_pred) == 0 or np.ptp(y_true) == 0:
        ic = float("nan")
    else:
        ic = float(pd.Series(y_pred).corr(pd.Series(y_true), method="spearman"))
    return {"rmse": rmse, "mae": mae, "dir_acc": da, "ic": ic}


def evaluate_model(model: BaseModel, train: pd.DataFrame,
                   eval_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    model.fit(train)
    pred = np.asarray(model.predict(eval_df), dtype=float).ravel()

    if len(pred) != len(eval_df):
        raise ValueError(
            f"{model.name}: predict() returned {len(pred)} values "
            f"but eval_df has {len(eval_df)} rows."
        )
    if not np.isfinite(pred).all():
        n = int((~np.isfinite(pred)).sum())
        raise ValueError(f"{model.name}: predict() returned {n} NaN/inf values.")

    y = eval_df[task.TARGET_COL].to_numpy(dtype=float)
    overall = metrics(y, pred)

    per_ticker = (
        pd.DataFrame({"ticker": eval_df["ticker"].values, "y": y, "p": pred})
        .groupby("ticker")
        .apply(lambda g: pd.Series(metrics(g["y"].to_numpy(), g["p"].to_numpy())),
               include_groups=False)
    )
    return overall, per_ticker


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="Path to the model file, e.g. models/my_model.py")
    p.add_argument("--split", choices=["val", "test"], default="val",
                   help="Split to score against (default: val)")
    args = p.parse_args(argv)

    train, val, test = task.split()
    eval_df = val if args.split == "val" else test

    print(task.describe_split(train, val, test))
    print(f"\nScoring against: {args.split.upper()}")
    if args.split == "test":
        print("  ! Reminder: use the test split ONCE, after the model is finalised.")

    model = load_model(args.model)
    overall, per_ticker = evaluate_model(model, train, eval_df)

    base = ZeroBaseline()
    base_overall, _ = evaluate_model(base, train, eval_df)

    print(f"\n{'Model':<20}{'RMSE':>10}{'MAE':>10}{'DirAcc':>10}{'IC':>10}")
    print("-" * 60)
    for label, m in ((base.name, base_overall), (model.name, overall)):
        da = "n/a" if np.isnan(m["dir_acc"]) else f"{m['dir_acc']:.3f}"
        ic = "n/a" if np.isnan(m["ic"]) else f"{m['ic']:+.3f}"
        print(f"{label:<20}{m['rmse']:>10.5f}{m['mae']:>10.5f}{da:>10}{ic:>10}")

    delta = (base_overall["rmse"] - overall["rmse"]) / base_overall["rmse"]
    print("-" * 60)
    if delta > 0:
        print(f"  {model.name} beats the baseline by {delta:+.2%} RMSE")
    else:
        print(f"  {model.name} LOSES to the baseline by {-delta:.2%} RMSE")
    print("  (at this horizon, losing to the baseline is a very common outcome)")

    print(f"\nPer-ticker breakdown ({model.name}):")
    print(per_ticker.round(5).to_string())

    n_indep = eval_df["date"].nunique() // task.HORIZON
    print(f"\nNote: the {args.split} split has {len(eval_df):,} rows but only about "
          f"{n_indep} non-overlapping windows per ticker.")
    print("A few percent between two models is quite possibly just noise.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
