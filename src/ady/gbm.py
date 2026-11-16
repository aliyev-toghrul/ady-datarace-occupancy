"""Stacked-cutoff LightGBM (Phase 2, experiment 2).

Training set: for monthly cutoffs c < C, rows with trip_date in [c, min(c + 122d, C)), each with
features computed from history strictly before c (so every example looks like a real forecast
made at c with horizon h). Features per row: its own columns, history tables, official calendar.
Nothing is aggregated over the rows being predicted (D2). Weights = 1/n_segments (official metric).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ady.baselines import _CAL, _trip_table, b2_recency_dow, b3_level_profile, b4_coldstart
from ady.validation import TEST_TRAINS

HORIZON = 122
FIRST_CUTOFF = "2024-07-01"
DIRECTIONS = ["Bakı-Qazax", "Qazax-Bakı", "Bakı-Qəbələ", "Qəbələ-Bakı", "Gəncə-Qəbələ", "Qəbələ-Gəncə"]
DAYTYPES = ["normal", "pre_long", "long_first", "long_mid", "long_last", "post_long"]
# Recurring school breaks from edu.gov.az (v3 §4). Summer end-of-school from Jun 15; Sep 15 restart is INFERRED.
SCHOOL_BREAKS = [("11-16", "11-20"), ("01-27", "01-31"), ("05-01", "05-05")]
CAL_FEATURES = ["holiday", "nonwork", "block_len", "block_pos", "days_to_long", "days_from_long",
                "daytype", "school_break", "school_summer"]


def _school(dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    md = dates.dt.strftime("%m-%d")
    brk = np.zeros(len(dates), bool)
    for a, b in SCHOOL_BREAKS:
        brk |= ((md >= a) & (md <= b)).to_numpy()
    summer = ((md >= "06-15") & (md < "09-15")).to_numpy()
    return brk, summer


def build_features(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    c = pd.Timestamp(cutoff)
    X = pd.DataFrame(index=rows.index)
    X["direction"] = pd.Categorical(rows.direction, categories=DIRECTIONS)
    X["n_segments"] = rows.n_segments
    X["seg_frac"] = (rows.segment_order - 1) / rows.n_segments  # strictly row-local position
    X["seg_order"] = rows.segment_order
    X["capacity"] = rows.capacity
    X["dep_hour"] = rows.departure_time.str.slice(0, 2).astype(float)
    X["horizon"] = (rows.trip_date - c).dt.days
    X["dow"] = rows.trip_date.dt.day_of_week
    X["month"] = rows.trip_date.dt.month
    cal = _CAL.reindex(rows.trip_date)
    for k in ["holiday", "nonwork", "block_len", "block_pos"]:
        X[k] = cal[k].to_numpy().astype(float)
    X["days_to_long"] = np.minimum(cal.days_to_long.to_numpy(), 30)
    X["days_from_long"] = np.minimum(cal.days_from_long.to_numpy(), 30)
    X["daytype"] = pd.Categorical(cal.daytype.to_numpy(), categories=DAYTYPES)
    X["school_break"], X["school_summer"] = (a.astype(float) for a in _school(rows.trip_date))

    # history-derived (as of cutoff)
    X["b2"] = b2_recency_dow(hist, rows, cutoff, {"half_life": 56})
    X["b3"] = b3_level_profile(hist, rows, cutoff, {"half_life": 56})
    X["b4"] = b4_coldstart(hist, rows, cutoff, {})
    t = _trip_table(hist)
    t["age"] = (c - t.trip_date).dt.days
    g = t.groupby("train_n")
    ts = pd.DataFrame({
        "train_age": (c - g.trip_date.min()).dt.days,
        "train_trips": g.size(),
        "lvl_14": t[t.age <= 14].groupby("train_n").tmean.mean(),
        "lvl_28": t[t.age <= 28].groupby("train_n").tmean.mean(),
        "lvl_91": t[t.age <= 91].groupby("train_n").tmean.mean(),
        "lvl_all": g.tmean.mean(),
    }).reset_index()
    ly = t.assign(ym=t.trip_date.dt.to_period("M")).groupby(["train_n", "ym"]).tmean.mean().rename("ly_month").reset_index()
    r = rows[["train_n"]].assign(ym=(rows.trip_date - pd.DateOffset(years=1)).dt.to_period("M"))
    j = r.merge(ts, on="train_n", how="left").merge(ly, on=["train_n", "ym"], how="left")
    for k in ["train_age", "train_trips", "lvl_14", "lvl_28", "lvl_91", "lvl_all", "ly_month"]:
        X[k] = j[k].to_numpy()
    X["train_age"] = X.train_age.fillna(0)
    X["train_trips"] = X.train_trips.fillna(0)
    return X


class StackedGBM:
    def __init__(self, params: dict, target: str = "resid_b3", drop: tuple = (), rounds: int = 3000):
        self.params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15,
                       "min_data_in_leaf": 100, "feature_fraction": 0.8, "lambda_l2": 1.0,
                       "num_threads": 2, "seed": 0, "deterministic": True, "force_row_wise": True,
                       "verbose": -1} | params
        self.target, self.drop, self.rounds = target, set(drop), rounds
        self._cache: dict = {}

    def _window(self, df, c, key):
        ck = (key, c)
        if ck not in self._cache:
            hist = df[df.trip_date < c]
            rows = df[(df.trip_date >= c) & (df.trip_date < pd.Timestamp(c) + pd.Timedelta(days=HORIZON))
                      & df.train_n.isin(TEST_TRAINS)]
            self._cache[ck] = (build_features(hist, rows, c), rows[["occupancy", "n_segments", "trip_date"]])
        return self._cache[ck]

    def _y(self, X, y):
        return y - X.b3 if self.target == "resid_b3" else y

    def fit(self, df: pd.DataFrame, cutoff: str, key: str = "full"):
        cuts = pd.date_range(FIRST_CUTOFF, pd.Timestamp(cutoff) - pd.Timedelta(days=1), freq="MS")
        parts = [self._window(df, c.strftime("%Y-%m-%d"), key) for c in cuts]
        X = pd.concat([p[0] for p in parts]); meta = pd.concat([p[1] for p in parts])
        keep = (meta.trip_date < cutoff).to_numpy()
        X, meta = X[keep], meta[keep]
        self.cols = [k for k in X.columns if k not in self.drop]
        y, w = self._y(X, meta.occupancy).to_numpy(), (1 / meta.n_segments).to_numpy()
        inner = (meta.trip_date >= pd.Timestamp(cutoff) - pd.Timedelta(days=61)).to_numpy()
        self.best_iter = 200
        if inner.any() and (~inner).sum() > 1000:
            dtr = lgb.Dataset(X[self.cols][~inner], y[~inner], weight=w[~inner])
            dva = lgb.Dataset(X[self.cols][inner], y[inner], weight=w[inner], reference=dtr)
            m = lgb.train(self.params, dtr, self.rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            self.best_iter = max(m.best_iteration, 20)
        self.model = lgb.train(self.params, lgb.Dataset(X[self.cols], y, weight=w), self.best_iter)
        self.n_train = len(X)
        return self

    def predict(self, hist, rows, cutoff):
        X = build_features(hist, rows, cutoff)
        p = self.model.predict(X[self.cols], num_threads=2)
        return p + X.b3.to_numpy() if self.target == "resid_b3" else p
