"""Phase 3, experiment 2: route-pooled day-of-week factor (H12).

B3's day-of-week factor for train i and weekday d is a ratio r = trip mean / train-month mean,
averaged and shrunk toward 1 with mf pseudo-trips:   f_id = (sum r + mf * 1) / (n_id + mf).
A young train has ~6 trips per weekday, so a 4-5x weekend/weekday contrast is flattened.

H12 replaces the "1" by a route factor pooled over the route's daily-service trains:

    f_route,d = (sum_{daily trains on route} r + mf) / (n_route,d + mf)     (still shrunk toward 1)
    f_id      = (sum r + mf * f_route,d) / (n_id + mf)                       for daily-service trains

"Daily-service" is a schedule rule fixed before any H12 run: in pre-cutoff history the train's
least frequent weekday has at least DAILY_BALANCE x the trips of its most frequent one. Weekend
or irregular trains (709/710, 71-74, 735/736) are neither pooled nor changed: they keep B3's
factor exactly, because their monthly-mean ratio r means something different (no weekday trips).
No new tuned parameter: mf is B3's. Everything comes from history (D2).
"""

from __future__ import annotations

import pandas as pd

DAILY_BALANCE = 0.5


def daily_trains(t: pd.DataFrame) -> pd.Index:
    cnt = t.groupby(["train_n", "dow"]).size().unstack(fill_value=0).reindex(columns=range(7), fill_value=0)
    return cnt.index[(cnt.min(axis=1) > 0) & (cnt.min(axis=1) >= DAILY_BALANCE * cnt.max(axis=1))]


def pooled_dow_factor(t: pd.DataFrame, route_of: pd.Series, mf: float) -> pd.DataFrame:
    """Table (train_n, dow, f) over every history train x 7 weekdays."""
    tt = t.assign(route=t.train_n.map(route_of))
    daily = daily_trains(t)
    pool = tt[tt.train_n.isin(daily)].groupby(["route", "dow"]).r.agg(["sum", "count"])
    f_route = (pool["sum"] + mf) / (pool["count"] + mf)
    trains = pd.Index(sorted(tt.train_n.unique()), name="train_n")
    grid = pd.MultiIndex.from_product([trains, range(7)], names=["train_n", "dow"]).to_frame(index=False)
    g = tt.groupby(["train_n", "dow"]).r.agg(["sum", "count"]).reset_index()
    grid = grid.merge(g, on=["train_n", "dow"], how="left").fillna({"sum": 0.0, "count": 0})
    grid["route"] = grid.train_n.map(route_of)
    fr = grid[["route", "dow"]].merge(f_route.rename("fr").reset_index(), on=["route", "dow"], how="left")["fr"]
    prior = fr.where(grid.train_n.isin(daily).to_numpy(), 1.0).fillna(1.0).to_numpy()
    grid["f"] = (grid["sum"] + mf * prior) / (grid["count"] + mf)
    seen = grid["count"] > 0
    # non-pooled trains: exactly B3's table (only weekdays they ran; lookup falls back to 1.0)
    keep = seen | grid.train_n.isin(daily)
    return grid.loc[keep, ["train_n", "dow", "f"]].reset_index(drop=True)
