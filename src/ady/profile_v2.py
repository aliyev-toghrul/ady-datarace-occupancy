"""TASK-005 profile-only model (reports/v4_t005.md §1): trip level is B3+H17b, only segment shares are learned.

D2: features come from the row's own columns, `hist` (< cutoff) and calendar v2. Training targets use trip
means of training-window trips (all strictly before the cutoff). No aggregate over predicted rows.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from ady.baselines import _CAL, _trip_table, b3_level_profile
from ady.features_v2 import H17B, STATION_CATS, _segment_features
from ady.gbm import DAYTYPES, DIRECTIONS, FIRST_CUTOFF, HORIZON, _school
from ady.validation import CORE_TRAINS, TEST_TRAINS

GATE_DAYS = 120
INNER_DAYS = 61
KINDS = ("lgb", "ridge")  # P5a, P5b
HIST_STATS = ["seg_prof", "seg_prof_sd", "seg_prof_wd", "seg_prof_we"]
ONEHOT = ["train_n", "direction", "from_station_id", "to_station_id", "dow", "daytype"]
LGB_PARAMS = {"objective": "regression", "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.8,
              "lambda_l2": 5.0, "learning_rate": 0.03, "num_threads": 2, "seed": 0, "deterministic": True,
              "force_row_wise": True, "verbose": -1}


def gate(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> np.ndarray:
    """Row mask: core train (731-734) whose history spans >= GATE_DAYS at the cutoff (CHALLENGE-005, option A)."""
    age = (pd.Timestamp(cutoff) - hist.groupby("train_n").trip_date.min()).dt.days
    old = rows.train_n.isin(age.index[age >= GATE_DAYS])
    return (old & rows.train_n.isin(CORE_TRAINS)).to_numpy()


def build_profile_features(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str):
    """Returns (features, level, b3 profile); level * profile == B3+H17b."""
    lvl, prof = b3_level_profile(hist, rows, cutoff, H17B | {"return_parts": True})
    X = pd.DataFrame(index=rows.index)
    X["train_n"] = pd.Categorical(rows.train_n, categories=list(TEST_TRAINS))
    X["direction"] = pd.Categorical(rows.direction, categories=DIRECTIONS)
    X["from_station_id"] = pd.Categorical(rows.from_station_id, categories=STATION_CATS)
    X["to_station_id"] = pd.Categorical(rows.to_station_id, categories=STATION_CATS)
    X["segment_order"] = rows.segment_order
    X["n_segments"] = rows.n_segments
    X["seg_frac"] = (rows.segment_order - 1) / rows.n_segments
    X["is_first_seg"] = (rows.segment_order == 1).astype(float)
    X["is_last_seg"] = (rows.segment_order == rows.n_segments).astype(float)
    X["dep_hour"] = rows.departure_time.str.slice(0, 2).astype(float)
    cal = _CAL.reindex(rows.trip_date)
    X["dow"] = pd.Categorical(rows.trip_date.dt.day_of_week, categories=range(7))
    X["nonwork"] = cal.nonwork.to_numpy().astype(float)
    X["daytype"] = pd.Categorical(cal.daytype.to_numpy(), categories=DAYTYPES)
    pos, ln = cal.block_pos.to_numpy().astype(float), cal.block_len.to_numpy().astype(float)
    on = pos >= 0
    X["block_len"], X["block_pos"] = ln, pos
    X["block_frac"] = np.where(on, pos / np.maximum(ln - 1, 1), -1.0)
    X["is_exodus"] = (cal.days_to_long.isin([1, 2]).to_numpy() | (pos == 0)).astype(float)
    X["is_return"] = ((on & (pos == ln - 1)) | (cal.days_from_long == 1).to_numpy()).astype(float)
    X["school_break"], X["school_summer"] = (a.astype(float) for a in _school(rows.trip_date))
    tmp = pd.DataFrame(index=rows.index)
    _segment_features(tmp, hist, rows, _trip_table(hist), cutoff)
    for k in HIST_STATS:
        X[k] = tmp[k]
    X["b3_prof"] = prof
    return X, lvl, prof


class ProfileModel:
    def __init__(self, kind: str, cache: dict | None = None, rounds: int = 3000):
        assert kind in KINDS
        self.kind, self.rounds = kind, rounds
        self._cache = {} if cache is None else cache

    def _window(self, df, c, cutoff):
        end = min(pd.Timestamp(c) + pd.Timedelta(days=HORIZON), pd.Timestamp(cutoff))
        if (c, end) not in self._cache:
            hist = df[df.trip_date < c]
            rows = df[(df.trip_date >= c) & (df.trip_date < end) & df.train_n.isin(TEST_TRAINS)]
            rows = rows[gate(hist, rows, c)]  # same gate as prediction, at this window's cutoff
            if len(rows):
                tmean = rows.groupby("trip_id").occupancy.transform("mean")
                rows, tmean = rows[tmean > 0], tmean[tmean > 0]
            if len(rows):
                X, _, prof = build_profile_features(hist, rows, c)
                meta = pd.DataFrame({"q": (rows.occupancy / tmean).to_numpy(), "prof": prof,
                                     "w": (tmean ** 2 / rows.n_segments).to_numpy(),
                                     "trip_date": rows.trip_date.to_numpy()})
                self._cache[(c, end)] = (X, meta)
            else:
                self._cache[(c, end)] = None
        return self._cache[(c, end)]

    def fit(self, df: pd.DataFrame, cutoff: str):
        df = df[df.trip_date < cutoff]
        cuts = pd.date_range(FIRST_CUTOFF, pd.Timestamp(cutoff) - pd.Timedelta(days=1), freq="MS")
        parts = [p for c in cuts if (p := self._window(df, c.strftime("%Y-%m-%d"), cutoff)) is not None]
        X = pd.concat([p[0] for p in parts], ignore_index=True)
        meta = pd.concat([p[1] for p in parts], ignore_index=True)
        y, w = (meta.q - meta["prof"]).to_numpy(), meta.w.to_numpy()
        self.n_train = len(X)
        if self.kind == "lgb":
            inner = (meta.trip_date >= pd.Timestamp(cutoff) - pd.Timedelta(days=INNER_DAYS)).to_numpy()
            assert inner.any() and (~inner).sum() > 1000, "inner split too small"
            dtr = lgb.Dataset(X[~inner], y[~inner], weight=w[~inner])
            dva = lgb.Dataset(X[inner], y[inner], weight=w[inner], reference=dtr)
            m = lgb.train(LGB_PARAMS, dtr, self.rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            self.best_iter = max(m.best_iteration, 1)
            self.model = lgb.train(LGB_PARAMS, lgb.Dataset(X, y, weight=w), self.best_iter)
        else:
            self.num = [c for c in X.columns if c not in ONEHOT]
            self.mu = X[self.num].mean()
            self.sd = X[self.num].std(ddof=0).replace(0, 1.0)
            self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(self._cats(X))
            self.model = Ridge(alpha=10.0, solver="cholesky").fit(self._design(X), y, sample_weight=w)
            self.n_coef = len(self.model.coef_)
        return self

    @staticmethod
    def _cats(X):
        C = X[ONEHOT].astype(str)
        base = X.segment_order.astype(str) + "|" + C.direction + "|"
        C["order_dir_nonwork"] = base + X.nonwork.astype(int).astype(str)
        C["order_dir_weekend"] = base + (X.dow.astype(int) >= 5).astype(int).astype(str)
        return C

    def _design(self, X):
        num = ((X[self.num] - self.mu) / self.sd).fillna(0.0).to_numpy(float)
        return np.ascontiguousarray(np.hstack([self.enc.transform(self._cats(X)), num]))

    def _resid(self, X):
        if self.kind == "lgb":
            return self.model.predict(X, num_threads=2)
        # per-row sum instead of a BLAS matrix product, so the result cannot depend on the batch size
        return (self._design(X) * self.model.coef_).sum(axis=1) + self.model.intercept_

    def predict(self, hist, rows, cutoff):
        X, lvl, prof = build_profile_features(hist, rows, cutoff)
        out = lvl * prof
        g = gate(hist, rows, cutoff)
        if g.any():
            out[g] = lvl[g] * (prof[g] + self._resid(X[g]))
        return out
