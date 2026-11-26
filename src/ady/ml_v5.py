"""TASK-007 (reports/v5_t007.md §1): recency-weighted multi-family residual models over B3+H17b.

Leakage: every training row's features are computed from history strictly before its monthly window cutoff
c, and windows end at or before the model cutoff C. D2: rows are only merged against hist tables, category
lists are fixed, and encoders / scalers are fitted on training rows only.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from ady.features_v2 import build_features_v2
from ady.gbm import FIRST_CUTOFF, HORIZON
from ady.validation import TEST_TRAINS

GATE_DAYS = 120
HALF_LIFE = 90
INNER_DAYS = 56
SEEDS = (0, 1, 2)
CONFIGS = ("A1", "A2", "A3", "A4", "A5")
BLEND = ("A1", "A2", "A3")
FEATURES = [
    "base", "b3_h56", "train_n", "direction", "from_station_id", "to_station_id", "segment_order", "n_segments",
    "seg_frac", "is_first_seg", "is_last_seg", "dep_hour", "dow", "nonwork", "holiday", "daytype", "block_len",
    "block_pos", "block_frac", "days_to_long", "days_from_long", "is_exodus", "is_return", "school_break",
    "school_summer", "doy_sin", "doy_cos", "seg_prof", "seg_prof_wd", "seg_prof_we", "seg_prof_sd",
    "own_dow_ratio", "dir_daytype_ratio", "lvl14_over_56", "lvl28_over_112",
]
ONEHOT = ["train_n", "direction", "from_station_id", "to_station_id", "dow", "daytype"]
LGB_PARAMS = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 100,
              "feature_fraction": 0.8, "lambda_l2": 1.0, "num_threads": 2, "deterministic": True,
              "force_row_wise": True, "verbose": -1}
XGB_PARAMS = {"objective": "reg:squarederror", "tree_method": "hist", "max_depth": 4, "eta": 0.03,
              "subsample": 0.8, "colsample_bytree": 0.7, "lambda": 5.0, "min_child_weight": 20, "nthread": 2,
              "verbosity": 0}


def features(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Whitelisted feature frame and the age gate (train history spans >= GATE_DAYS at the cutoff)."""
    X = build_features_v2(hist, rows, cutoff)
    X["segment_order"] = rows.segment_order.to_numpy()
    return X[FEATURES], (X.train_age >= GATE_DAYS).to_numpy()


def old_enough(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> np.ndarray:
    age = (pd.Timestamp(cutoff) - hist.groupby("train_n").trip_date.min()).dt.days
    return rows.train_n.isin(age.index[age >= GATE_DAYS]).to_numpy()


def training_set(df: pd.DataFrame, cutoff: str, cache: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stacked monthly as-of windows, mature-train rows only, recency weights relative to `cutoff`."""
    C = pd.Timestamp(cutoff)
    df = df[df.trip_date < C]  # nothing at or after the cutoff can reach training
    parts = []
    for t in pd.date_range(FIRST_CUTOFF, C - pd.Timedelta(days=1), freq="MS"):
        c = t.strftime("%Y-%m-%d")
        end = min(t + pd.Timedelta(days=HORIZON), C)
        if (c, end) not in cache:
            hist = df[df.trip_date < t]
            rows = df[(df.trip_date >= t) & (df.trip_date < end) & df.train_n.isin(TEST_TRAINS)]
            rows = rows[old_enough(hist, rows, c)]
            if len(rows):
                X, gate = features(hist, rows, c)
                assert gate.all()
                meta = rows[["occupancy", "n_segments", "trip_date", "train_n"]].assign(window=t, window_end=end)
                cache[(c, end)] = (X, meta)
            else:
                cache[(c, end)] = None
        if cache[(c, end)] is not None:
            parts.append(cache[(c, end)])
    X = pd.concat([p[0] for p in parts], ignore_index=True)
    meta = pd.concat([p[1] for p in parts], ignore_index=True)
    meta["w"] = 0.5 ** ((C - meta.trip_date).dt.days / HALF_LIFE) / meta.n_segments
    return X, meta


def _split(meta: pd.DataFrame, cutoff: str) -> np.ndarray:
    inner = (meta.trip_date >= pd.Timestamp(cutoff) - pd.Timedelta(days=INNER_DAYS)).to_numpy()
    assert inner.sum() > 100 and (~inner).sum() > 1000, "inner split too small"
    return inner


class LGBM:
    def __init__(self, direct: bool = False, rounds: int = 3000):
        self.direct, self.rounds = direct, rounds

    def fit(self, X, meta, cutoff):
        y = meta.occupancy.to_numpy() - (0 if self.direct else X.base.to_numpy())
        w, inner = meta.w.to_numpy(), _split(meta, cutoff)
        self.models, self.best_iter = [], []
        for seed in SEEDS:
            p = LGB_PARAMS | {"seed": seed}
            dtr = lgb.Dataset(X[~inner], y[~inner], weight=w[~inner])
            dva = lgb.Dataset(X[inner], y[inner], weight=w[inner], reference=dtr)
            m = lgb.train(p, dtr, self.rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
            n = max(m.best_iteration, 1)
            self.best_iter.append(n)
            self.models.append(lgb.train(p, lgb.Dataset(X, y, weight=w), n))
        return self

    def raw(self, X):
        return np.mean([m.predict(X, num_threads=2) for m in self.models], axis=0)

    def feature_names(self):
        return self.models[0].feature_name()


class XGB:
    def __init__(self, rounds: int = 3000):
        self.rounds = rounds

    def fit(self, X, meta, cutoff):
        y = meta.occupancy.to_numpy() - X.base.to_numpy()
        w, inner = meta.w.to_numpy(), _split(meta, cutoff)
        d = lambda m: xgb.DMatrix(X[m], y[m], weight=w[m], enable_categorical=True, nthread=2)
        dtr, dva, dall = d(~inner), d(inner), d(np.ones(len(y), bool))
        self.models, self.best_iter = [], []
        for seed in SEEDS:
            p = XGB_PARAMS | {"seed": seed}
            m = xgb.train(p, dtr, self.rounds, evals=[(dva, "inner")], early_stopping_rounds=100, verbose_eval=False)
            n = max(m.best_iteration + 1, 1)  # best_iteration is 0-based
            self.best_iter.append(n)
            self.models.append(xgb.train(p, dall, n))
        return self

    def raw(self, X):
        d = xgb.DMatrix(X, enable_categorical=True, nthread=2)
        return np.mean([m.predict(d).astype(float) for m in self.models], axis=0)

    def feature_names(self):
        return self.models[0].feature_names


class RidgeModel:
    def fit(self, X, meta, cutoff):
        self.num = [c for c in FEATURES if c not in ONEHOT]
        self.mu = X[self.num].astype(float).mean()
        self.sd = X[self.num].astype(float).std(ddof=0).replace(0, 1.0)
        self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(self._cats(X))
        y = meta.occupancy.to_numpy() - X.base.to_numpy()
        self.model = Ridge(alpha=10.0, solver="cholesky").fit(self._design(X), y, sample_weight=meta.w.to_numpy())
        self.n_coef, self.best_iter = len(self.model.coef_), []
        return self

    @staticmethod
    def _cats(X):
        C = X[ONEHOT].astype(str)
        C["train_dow"] = C.train_n + "|" + C.dow
        C["dir_daytype"] = C.direction + "|" + C.daytype
        C["train_pair"] = C.train_n + "|" + C.from_station_id + "|" + C.to_station_id
        return C

    def _design(self, X):
        num = ((X[self.num].astype(float) - self.mu) / self.sd).fillna(0.0).to_numpy(float)
        return np.ascontiguousarray(np.hstack([self.enc.transform(self._cats(X)), num]))

    def raw(self, X):
        # per-row sum instead of a BLAS matrix product, so the result cannot depend on the batch size
        return (self._design(X) * self.model.coef_).sum(axis=1) + self.model.intercept_

    def feature_names(self):
        return list(ONEHOT) + self.num


def fit_all(df: pd.DataFrame, cutoff: str, cache: dict, rounds: int = 3000, only: tuple = CONFIGS) -> dict:
    X, meta = training_set(df, cutoff, cache)
    make = {"A1": lambda: LGBM(rounds=rounds), "A2": lambda: XGB(rounds=rounds), "A3": RidgeModel,
            "A5": lambda: LGBM(direct=True, rounds=rounds)}
    need = set(only) | (set(BLEND) if "A4" in only else set())
    out = {}
    for k in make:
        if k in need:
            out[k] = make[k]().fit(X, meta, cutoff)
    out["info"] = {"rows": len(X), "weight_sum": float(meta.w.sum()),
                   "inner_rows": int(_split(meta, cutoff).sum())}
    return out


def predict(models: dict, name: str, hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str, built=None) -> np.ndarray:
    """Non-gated rows are B3+H17b exactly; gated rows get the family's correction (A5: direct occupancy)."""
    X, gate = features(hist, rows, cutoff) if built is None else built
    out = X.base.to_numpy().copy()
    if not gate.any():
        return out
    Xg = X[gate]
    if name == "A5":
        out[gate] = models[name].raw(Xg)
    elif name == "A4":
        out[gate] = out[gate] + np.mean([models[k].raw(Xg) for k in BLEND], axis=0)
    else:
        out[gate] = out[gate] + models[name].raw(Xg)
    return out
