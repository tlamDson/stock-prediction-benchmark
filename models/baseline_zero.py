"""Baseline: always predict zero.

Equivalent to the random-walk hypothesis -- "knowing nothing about the future,
predict no change". This is the benchmark that actually matters: a model is only
worth anything if it beats this.

Over a 7-14 day horizon on highly liquid stocks, losing to this baseline is a
very common outcome. If your model beats it by a wide margin, suspect data
leakage before you conclude you have found alpha.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from models.base import BaseModel


class ZeroBaseline(BaseModel):
    name = "baseline-zero"

    def fit(self, train: pd.DataFrame) -> None:
        pass

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(df))
