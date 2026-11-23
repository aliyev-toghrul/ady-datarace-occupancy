"""H14: fixed-weight B3 + residual-GBM blend with a train-age gate (pre-registered in reports/phase3_h14.md).

    p = B3                          if train_age < MIN_AGE   (cold start: 27/28 in test, CSR, CS-*)
    p = B3 + ALPHA * (G - B3)       otherwise                (G = Phase-2 `G_resid` = B3 + residual GBM)
    p = max(p, 0)                   general nonnegativity rule, no upper cap

ALPHA and MIN_AGE are fixed before any H14 score; nothing here is fitted. train_age is the number of
days from the train's first trip in the history to the cutoff (0 for a train unseen in the history), so
it depends only on the row's own train_n and pre-cutoff history (D2 row-local).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.baselines import b3_level_profile
from ady.gbm import StackedGBM

ALPHA = 0.5
MIN_AGE = 182  # days (~6 months)
H = {"half_life": 56}


def train_age(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> np.ndarray:
    first = hist.groupby("train_n").trip_date.min()
    age = (pd.Timestamp(cutoff) - rows.train_n.map(first)).dt.days
    return age.fillna(0).to_numpy(dtype=float)


def blend(b3: np.ndarray, g: np.ndarray, age: np.ndarray, alpha: float = ALPHA, min_age: float = MIN_AGE) -> np.ndarray:
    b3, g, age = (np.asarray(a, dtype=float) for a in (b3, g, age))
    p = np.where(age >= min_age, b3 + alpha * (g - b3), b3)
    return np.clip(p, 0, None)


class H14Blend:
    """Fit the Phase-2 default residual GBM (`G_resid`) at a cutoff; predict the gated blend."""

    def __init__(self, alpha: float = ALPHA, min_age: float | None = MIN_AGE, cache: dict | None = None):
        self.alpha, self.min_age = alpha, min_age
        self.gbm = StackedGBM({}, target="resid_b3")
        if cache is not None:
            self.gbm._cache = cache

    def fit(self, df_before_cutoff: pd.DataFrame, cutoff: str, key: str = "full"):
        self.gbm.fit(df_before_cutoff, cutoff, key=key)
        return self

    def components(self, hist, rows, cutoff):
        b3 = np.asarray(b3_level_profile(hist, rows, cutoff, H), dtype=float)
        g = np.asarray(self.gbm.predict(hist, rows, cutoff), dtype=float)
        return b3, g, train_age(hist, rows, cutoff)

    def predict(self, hist, rows, cutoff):
        b3, g, age = self.components(hist, rows, cutoff)
        return blend(b3, g, age, self.alpha, -np.inf if self.min_age is None else self.min_age)
