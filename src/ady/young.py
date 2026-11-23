"""H17 gate: young daily-service trains (reports/phase3_h17.md §1).

young_daily(train) = train in daily_trains(t) (DAILY_BALANCE 0.5)
                     and (cutoff - first trip_date of that train in hist).days <= days.
History only (D2): the gate never looks at the rows being predicted.
"""

from __future__ import annotations

import pandas as pd

from ady.dow_pool import daily_trains

YOUNG_DAYS = 120


def young_daily(t: pd.DataFrame, hist: pd.DataFrame, cutoff: str, days: int = YOUNG_DAYS) -> pd.Index:
    """t = B3 trip table of hist. Returns the gated train numbers."""
    age = (pd.Timestamp(cutoff) - hist.groupby("train_n").trip_date.min()).dt.days
    d = daily_trains(t)
    return d[d.isin(age.index[age <= days])]
