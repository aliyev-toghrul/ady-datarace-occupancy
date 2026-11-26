"""H17 gate: young daily-service trains (reports/phase3_h17.md §1).

young_daily(train) = train in daily_trains(t) (DAILY_BALANCE 0.5)
                     and (cutoff - first trip_date of that train in hist).days <= days.
History only (D2): the gate never looks at the rows being predicted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.dow_pool import daily_trains

YOUNG_DAYS = 120


def young_daily(t: pd.DataFrame, hist: pd.DataFrame, cutoff: str, days: int = YOUNG_DAYS) -> pd.Index:
    """t = B3 trip table of hist. Returns the gated train numbers."""
    age = (pd.Timestamp(cutoff) - hist.groupby("train_n").trip_date.min()).dt.days
    d = daily_trains(t)
    return d[d.isin(age.index[age <= days])]


HUBER_K = 1.345


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    """Lower weighted median: the smallest value whose cumulative weight reaches half the total."""
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def weighted_huber(x: np.ndarray, w: np.ndarray) -> float:
    """Huber location by IRLS from the weighted median; threshold 1.345 x weighted MAD (unscaled)."""
    mu = weighted_median(x, w)
    c = HUBER_K * weighted_median(np.abs(x - mu), w)
    if c <= 0:
        return mu
    for _ in range(50):
        u = w * np.minimum(1.0, c / np.maximum(np.abs(x - mu), 1e-300))
        new = float(np.sum(u * x) / np.sum(u))
        done, mu = abs(new - mu) < 1e-10, new
        if done:
            break
    return mu


ROBUST = {"wmedian": weighted_median, "huber": weighted_huber}
