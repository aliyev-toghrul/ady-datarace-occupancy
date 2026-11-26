"""TASK-015: joint log-space ridge GLM (P1) and Poisson LightGBM (P2), blends P3a/P3b (reports/v6_t015.md §1).

Leakage contract as baselines: a row's prediction depends only on its own columns, hist (< cutoff) and calendar v2.
Encoders, category lists, route lists and gates are fitted/derived on hist only, so batch == single == subset.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from ady.baselines import _CAL, REDUCED_709, _decay, _trip_table
from ady.direct_horizon import m3a
from ady.gbm import DAYTYPES, DIRECTIONS

DAILY_ERA = pd.Timestamp("2024-06-14")
EPS = 0.02
P1_HL, P1_ALPHA = 84, 15.0
SEASON_AGE = 300  # days of train history at the cutoff before route season terms switch on
P2_HL = 112
INNER_DAYS = 56
SEEDS = (0, 1, 2)
ALL_TRAINS = (27, 28, 71, 72, 73, 74, 709, 710, 731, 732, 733, 734, 735, 736)
STATION_CATS = range(1000)
P2_PARAMS = {"objective": "poisson", "num_leaves": 31, "min_data_in_leaf": 40, "learning_rate": 0.03,
             "feature_fraction": 0.8, "lambda_l2": 5.0, "num_threads": 2, "deterministic": True,
             "force_col_wise": True, "verbose": -1}
P2_FEATURES = ["train_n", "direction", "from_station_id", "to_station_id", "segment_order", "n_segments", "seg_frac",
               "dow", "is_weekend", "daytype", "block_len", "block_pos", "days_to_long", "days_from_long",
               "is_reduced_709", "train_level", "seg_level"]
CONFIGS = ("P1_joint_log_ridge", "P2_poisson_lgbm")
BLENDS = {"P3a_blend_glm": {"P1_joint_log_ridge": 0.5, "M3a": 0.5},
          "P3b_blend_all": {"M3a": 0.4, "P1_joint_log_ridge": 0.3, "P2_poisson_lgbm": 0.3}}


def training_rows(hist: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Daily era for every train; 709/710 keep their full history (the regime is an indicator, not a drop)."""
    h = hist[hist.trip_date < pd.Timestamp(cutoff)]
    return h[(h.trip_date >= DAILY_ERA) | h.train_n.isin((709, 710))]


def is_reduced(rows: pd.DataFrame, test_time: bool) -> np.ndarray:
    if test_time:
        return np.zeros(len(rows))
    return (rows.train_n.isin((709, 710)) & rows.trip_date.between(*REDUCED_709)).to_numpy(float)


def _cal(rows: pd.DataFrame) -> pd.DataFrame:
    cal = _CAL.reindex(rows.trip_date)
    dow = rows.trip_date.dt.day_of_week.to_numpy()
    return pd.DataFrame({"dow": dow, "is_weekend": (dow >= 5).astype(int), "daytype": cal.daytype.to_numpy(),
                         "block_len": cal.block_len.to_numpy(float), "block_pos": cal.block_pos.to_numpy(float),
                         "days_to_long": cal.days_to_long.to_numpy(float),
                         "days_from_long": cal.days_from_long.to_numpy(float)}, index=rows.index)


# ---------------------------------------------------------------- P1 joint log-space ridge

class JointLogRidge:
    CATS = ["train", "train_dow", "dir_daytype", "daytype", "seg_fine", "seg_coarse", "seg_coarse_we"]

    def _cats(self, rows: pd.DataFrame) -> pd.DataFrame:
        c = _cal(rows)
        tr, dr = rows.train_n.astype(str), rows.direction.astype(str)
        fr, to = rows.from_station_id.astype(str), rows.to_station_id.astype(str)
        coarse = dr + "|" + fr + "|" + to
        return pd.DataFrame({"train": tr, "train_dow": tr + "|" + c.dow.astype(str),
                             "dir_daytype": dr + "|" + c.daytype, "daytype": c.daytype,
                             "seg_fine": tr + "|" + fr + "|" + to, "seg_coarse": coarse,
                             "seg_coarse_we": coarse + "|" + c.is_weekend.astype(str)}, index=rows.index)

    def _dense(self, rows: pd.DataFrame, test_time: bool) -> np.ndarray:
        ang = 2 * np.pi * rows.trip_date.dt.day_of_year.to_numpy() / 365.25
        on = rows.train_n.isin(self.seasoned).to_numpy()
        cols = []
        for r in self.routes:
            m = (rows.route.to_numpy() == r) & on
            cols += [np.where(m, np.sin(ang), 0.0), np.where(m, np.cos(ang), 0.0)]
        cols.append(is_reduced(rows, test_time))
        return np.column_stack(cols)

    def _X(self, rows, test_time):
        return sp.hstack([self.enc.transform(self._cats(rows)), sp.csr_matrix(self._dense(rows, test_time))]).tocsr()

    def fit(self, hist: pd.DataFrame, cutoff: str):
        C = pd.Timestamp(cutoff)
        h = training_rows(hist, cutoff)
        first = hist[hist.trip_date < C].groupby("train_n").trip_date.min()
        self.seasoned = sorted(first[(C - first).dt.days >= SEASON_AGE].index)
        self.routes = sorted(h.route.unique())
        self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=float).fit(self._cats(h))
        X = self._X(h, test_time=False)
        y = h.occupancy.to_numpy()
        z = np.log(y + EPS)
        w = _decay(h.trip_date, cutoff, P1_HL) / h.n_segments.to_numpy()
        self.model = Ridge(alpha=P1_ALPHA, solver="lsqr", tol=1e-10, max_iter=20000).fit(X, z, sample_weight=w)
        self.smear = float(np.sum(w * (y + EPS)) / np.sum(w * np.exp(self.model.predict(X))))
        return self

    def predict(self, hist, rows, cutoff):
        z = self.model.predict(self._X(rows, test_time=True))
        return np.maximum(np.exp(z) * self.smear - EPS, 0.0)


# ---------------------------------------------------------------- P2 Poisson LightGBM

def _levels(hist: pd.DataFrame, cutoff: str):
    """Per-train and per-segment levels at the cutoff: constant within a fold (no per-row label leakage)."""
    t = _trip_table(hist[hist.trip_date < pd.Timestamp(cutoff)])
    w = _decay(t.trip_date, cutoff, 56)
    lvl = (t.assign(w=w, wy=w * t.tmean).groupby("train_n")[["w", "wy"]].sum()).eval("wy / w")
    h = hist.merge(t[["trip_id", "tmean"]], on="trip_id")
    hw = _decay(h.trip_date, cutoff, 56)
    s = h.assign(w=hw, wy=hw * h.occupancy / h.tmean).groupby(["train_n", "from_station_id", "to_station_id"])
    seg = s[["w", "wy"]].sum().eval("wy / w").rename("seg_level").reset_index()
    return lvl, seg


class PoissonLGBM:
    def _features(self, rows, test_time):
        c = _cal(rows)
        X = pd.DataFrame({
            "train_n": pd.Categorical(rows.train_n, categories=ALL_TRAINS),
            "direction": pd.Categorical(rows.direction, categories=DIRECTIONS),
            "from_station_id": pd.Categorical(rows.from_station_id, categories=STATION_CATS),
            "to_station_id": pd.Categorical(rows.to_station_id, categories=STATION_CATS),
            "segment_order": rows.segment_order.to_numpy(float), "n_segments": rows.n_segments.to_numpy(float),
            "seg_frac": (rows.segment_order / rows.n_segments).to_numpy(float),
            "dow": c.dow.to_numpy(float), "is_weekend": c.is_weekend.to_numpy(float),
            "daytype": pd.Categorical(c.daytype, categories=DAYTYPES),
            "block_len": c.block_len, "block_pos": c.block_pos, "days_to_long": c.days_to_long,
            "days_from_long": c.days_from_long, "is_reduced_709": is_reduced(rows, test_time),
            "train_level": rows.train_n.map(self.lvl).to_numpy(float)}, index=rows.index)
        keys = ["train_n", "from_station_id", "to_station_id"]
        X["seg_level"] = rows[keys].merge(self.seg, on=keys, how="left")["seg_level"].to_numpy()
        return X[P2_FEATURES]

    def fit(self, hist, cutoff):
        C = pd.Timestamp(cutoff)
        self.lvl, self.seg = _levels(hist, cutoff)
        h = training_rows(hist, cutoff)
        X, y = self._features(h, test_time=False), h.occupancy.to_numpy()
        w = _decay(h.trip_date, cutoff, P2_HL) / h.n_segments.to_numpy()
        inner = (h.trip_date >= C - pd.Timedelta(days=INNER_DAYS)).to_numpy()
        small = inner.sum() < 100 or (~inner).sum() < 500
        self.models, self.best_iter = [], []
        for seed in SEEDS:
            p = P2_PARAMS | {"seed": seed}
            n = 300
            if not small:
                dtr = lgb.Dataset(X[~inner], y[~inner], weight=w[~inner])
                dva = lgb.Dataset(X[inner], y[inner], weight=w[inner], reference=dtr)
                m = lgb.train(p, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
                n = max(m.best_iteration, 1)
            self.models.append(lgb.train(p, lgb.Dataset(X, y, weight=w), n))
            self.best_iter.append(n)
        return self

    def predict(self, hist, rows, cutoff):
        X = self._features(rows, test_time=True)
        return np.clip(np.mean([m.predict(X, num_threads=2) for m in self.models], axis=0), 0, None)


def fit(name: str, hist, cutoff):
    return {"P1_joint_log_ridge": JointLogRidge, "P2_poisson_lgbm": PoissonLGBM}[name]().fit(hist, cutoff)


def blend(name: str, parts: dict) -> np.ndarray:
    return sum(wt * parts[k] for k, wt in BLENDS[name].items())


def m3a_pred(hist, rows, cutoff):
    return m3a(hist, rows, cutoff)
