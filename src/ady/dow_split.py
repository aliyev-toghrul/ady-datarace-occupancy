"""Phase 3, H13: direction-preserving weekday/weekend pooling of the day-of-week factor.

f13(i, d) = C(i, k(d)) * S(i, d), k = weekday (Mon-Fri) | weekend (Sat-Sun)

  C(route, k) = (sum_{daily trains on route, class k} r + mf) / (n_route,k + mf)       pooled contrast
  C(i, k)     = (sum_{i, class k} r + mf * C(route, k)) / (n_ik + mf)
  S(i, d)     = (sum_{i, day d} r / rbar(i, k) + mf) / (n_id + mf)                       own split, toward 1

r = trip mean / train-month mean (B3). Only the class-level contrast is shared across the route's
daily-service trains (dow_pool.daily_trains); how a train splits its class across days (e.g. 27 peaks
Saturday, 28 peaks Sunday) stays train-specific. Non-daily trains keep B3's factor exactly.
mf is B3's (5); no new tuned parameter. Inputs are history-only trip tables (D2).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.dow_pool import daily_trains

WEEKEND = (5, 6)


def _klass(dow) -> np.ndarray:
    return np.where(np.isin(np.asarray(dow), WEEKEND), "weekend", "weekday")


def split_dow_table(t: pd.DataFrame, route_of: pd.Series, mf: float) -> pd.DataFrame:
    """Full diagnostic table for every (train, dow): counts, C, S, shrink weights and f."""
    tt = t.assign(route=t.train_n.map(route_of), k=_klass(t.dow))
    daily = daily_trains(t)
    pool = tt[tt.train_n.isin(daily)].groupby(["route", "k"]).r.agg(["sum", "count"])
    c_route = ((pool["sum"] + mf) / (pool["count"] + mf)).rename("C_route").reset_index()

    ik = tt.groupby(["train_n", "k"]).r.agg(["sum", "count", "mean"]).rename(
        columns={"sum": "s_ik", "count": "n_ik", "mean": "rbar"}).reset_index()
    tt = tt.merge(ik[["train_n", "k", "rbar"]], on=["train_n", "k"], how="left")
    tt["q"] = tt.r / tt.rbar
    idd = tt.groupby(["train_n", "dow"]).agg(s_id=("r", "sum"), q_id=("q", "sum"), n_id=("r", "size")).reset_index()

    trains = pd.Index(sorted(tt.train_n.unique()), name="train_n")
    g = pd.MultiIndex.from_product([trains, range(7)], names=["train_n", "dow"]).to_frame(index=False)
    g["k"] = _klass(g.dow)
    g["route"] = g.train_n.map(route_of)
    g["daily"] = g.train_n.isin(daily)
    g = g.merge(idd, on=["train_n", "dow"], how="left").merge(ik, on=["train_n", "k"], how="left")
    g = g.merge(c_route, on=["route", "k"], how="left")
    g = g.fillna({"s_id": 0.0, "q_id": 0.0, "n_id": 0, "s_ik": 0.0, "n_ik": 0})
    g["C_route"] = g.C_route.fillna(1.0)
    g["C"] = (g.s_ik + mf * g.C_route) / (g.n_ik + mf)
    g["S"] = (g.q_id + mf) / (g.n_id + mf)
    g["w_C_prior"] = mf / (g.n_ik + mf)   # weight on the route contrast
    g["w_S_prior"] = mf / (g.n_id + mf)   # weight on an even split
    g["f_b3"] = (g.s_id + mf) / (g.n_id + mf)
    g["f"] = np.where(g.daily, g.C * g.S, g.f_b3)
    return g


def split_dow_factor(t: pd.DataFrame, route_of: pd.Series, mf: float) -> pd.DataFrame:
    """(train_n, dow, f) in the same shape as B3's table: non-daily trains only on weekdays they ran."""
    g = split_dow_table(t, route_of, mf)
    keep = g.daily | (g.n_id > 0)
    return g.loc[keep, ["train_n", "dow", "f"]].reset_index(drop=True)
