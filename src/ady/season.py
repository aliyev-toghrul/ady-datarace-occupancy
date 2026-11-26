"""TASK-009 C2 (reports/v5_t009.md §1): month-of-year season factor of the Bakı-Qəbələ route.

Hist only (strictly before the cutoff), the organizer's reduced-trainset months excluded from the index.
Row-local: a row's factor depends on its own train and date and on hist tables (D2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.baselines import REDUCED_709, _decay, _trip_table

ROUTE_TRAINS = (709, 710)
GQ_TRAINS = (27, 28)
PSEUDO = 10
MIN_MONTHS = 12


def route_season(hist: pd.DataFrame, cutoff: str) -> pd.Series:
    """S(month of year), shrunk toward 1; all ones with fewer than 12 distinct months of route history."""
    flat = pd.Series(1.0, index=range(1, 13))
    h = hist[hist.train_n.isin(ROUTE_TRAINS) & (hist.trip_date < cutoff)]
    if h.trip_date.dt.to_period("M").nunique() < MIN_MONTHS:
        return flat
    t = _trip_table(h[~h.trip_date.between(*REDUCED_709)])
    rel = t.tmean / t.groupby(t.trip_date.dt.year).tmean.transform("mean")
    g = rel.groupby(t.trip_date.dt.month).agg(["sum", "count"])
    return ((g["sum"] + PSEUDO) / (g["count"] + PSEUDO)).reindex(range(1, 13), fill_value=1.0)


def season_factor(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str, trains: tuple, half_life) -> np.ndarray:
    """S(row month) / S_ref(train), where S_ref is the decay-weighted season already inside the train's level."""
    S = route_season(hist, cutoff)
    t = _trip_table(hist[hist.train_n.isin(trains) & (hist.trip_date < cutoff)])
    out = np.ones(len(rows))
    if not len(t):
        return out
    w = _decay(t.trip_date, cutoff, half_life)
    s = S.reindex(t.trip_date.dt.month).to_numpy()
    g = pd.DataFrame({"train_n": t.train_n.to_numpy(), "w": w, "ws": w * s}).groupby("train_n").sum()
    ref = rows.train_n.map(g.ws / g.w).to_numpy(dtype=float)
    on = np.isfinite(ref)
    out[on] = S.reindex(rows.trip_date.dt.month).to_numpy()[on] / ref[on]
    return out
