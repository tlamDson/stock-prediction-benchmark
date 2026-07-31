"""The interface every model in this repository must implement.

Why fit() takes a raw DataFrame instead of a pre-split (X, y): feature
engineering is the interesting part of this problem, so the repo deliberately
leaves it open. The trade-off is that you are responsible for not leaking data
yourself -- see the checklist in CONTRIBUTING.md.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Subclass this to create your own model.

    Minimal example:

        class MyModel(BaseModel):
            name = "my-model"

            def fit(self, train):
                self.mu = train["target"].mean()

            def predict(self, df):
                return np.full(len(df), self.mu)
    """

    #: Display name in the results table. Keep it short, kebab-case.
    name: str = "unnamed"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> None:
        """Train on the training split.

        `train` contains every dataset column plus a 'target' column.

        LEAKAGE WARNING: use only data from `train`. In particular, scalers and
        imputers must be fitted here, never re-fitted inside predict().
        """

    @abstractmethod
    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict the target for each row of `df`.

        Must return a 1-D array of exactly len(df) values, in the same row order
        as `df`. A 'target' column may be present in `df` -- you must NOT use it.
        """
