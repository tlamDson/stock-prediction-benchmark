"""Baseline: predict the mean target of the training split.

Captures the market's long-run upward drift. Beats ZeroBaseline on RMSE while
the market rises, but has no ability to tell one ticker apart from another --
its directional accuracy equals the fraction of positive moves in the
evaluation split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.base import BaseModel


class MeanBaseline(BaseModel):
    name = "baseline-mean"

    def fit(self, train: pd.DataFrame) -> None:
        self.mu_ = float(train["target"].mean())

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.full(len(df), self.mu_)
