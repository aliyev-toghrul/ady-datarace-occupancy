"""TASK-016: count-rate tree ensemble on the mature daily trains, M3a everywhere else (reports/v6_t016.md §1).

Leakage contract as joint_glm: the gate, levels and models come from hist (< cutoff) only; a row's prediction
depends on its own columns, hist and the calendar (D2). No b3/d1/M3a value is a model feature.
"""

from __future__ import annotations

import gc

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from ady import joint_glm as J
from ady.baselines import _decay, _trip_table
from ady.direct_horizon import m3a
from ady.dow_pool import daily_trains

MATURE_DAYS = 120
ROUNDS = 3000
FAMILIES = ("LGBM_poisson", "LGBM_tweedie", "XGB_poisson")
LGB_FAMILY = {"LGBM_poisson": J.P2_PARAMS,
              "LGBM_tweedie": J.P2_PARAMS | {"objective": "tweedie", "tweedie_variance_power": 1.3}}
XGB_PARAMS = {"objective": "count:poisson", "tree_method": "hist", "max_depth": 5, "min_child_weight": 40,
              "learning_rate": 0.03, "colsample_bytree": 0.8, "reg_lambda": 5.0, "nthread": 2, "verbosity": 0}
# weight of each family, and of M3a, on the gated rows
CONFIGS = {"Q1_poisson_gated": {"LGBM_poisson": 1.0},
           "Q2_count_ens": {"LGBM_poisson": 0.4, "LGBM_tweedie": 0.3, "XGB_poisson": 0.3},
           "Q3_count_ens_blend25": {"LGBM_poisson": 0.3, "LGBM_tweedie": 0.225, "XGB_poisson": 0.225, "M3a": 0.25},
           "Q4_xgb_poisson_gated": {"XGB_poisson": 1.0}}


def mature_daily(hist: pd.DataFrame, cutoff: str) -> set[int]:
    """Daily-service trains (dow_pool rule) whose history before the cutoff spans at least MATURE_DAYS."""
    C = pd.Timestamp(cutoff)
    h = hist[hist.trip_date < C]
    age = (C - h.groupby("train_n").trip_date.min()).dt.days
    return {int(t) for t in daily_trains(_trip_table(h)) if age[t] >= MATURE_DAYS}


def codes(X: pd.DataFrame) -> pd.DataFrame:
    """Categoricals -> integer codes of their fixed category lists (unknown -> NaN)."""
    out = {}
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            k = X[c].cat.codes.to_numpy(float)
            out[c] = np.where(k < 0, np.nan, k)
        else:
            out[c] = X[c].to_numpy(float)
    return pd.DataFrame(out, index=X.index)


def _lgb_seed(params, X, y, w, inner, seed, rounds):
    p = params | {"seed": seed}
    n = min(300, rounds)
    if inner is not None:
        dtr = lgb.Dataset(X[~inner], y[~inner], weight=w[~inner])
        dva = lgb.Dataset(X[inner], y[inner], weight=w[inner], reference=dtr)
        m = lgb.train(p, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        n = max(m.best_iteration, 1)
    return lgb.train(p, lgb.Dataset(X, y, weight=w), n), n


def _xgb_seed(X, y, w, inner, seed, rounds):
    p = XGB_PARAMS | {"seed": seed}
    n = min(300, rounds)
    if inner is not None:
        dtr = xgb.DMatrix(X[~inner], y[~inner], weight=w[~inner])
        dva = xgb.DMatrix(X[inner], y[inner], weight=w[inner])
        m = xgb.train(p, dtr, rounds, evals=[(dva, "inner")], early_stopping_rounds=100, verbose_eval=False)
        n = m.best_iteration + 1
    return xgb.train(p, xgb.DMatrix(X, y, weight=w), n), n


class CountEnsemble:
    """The families fitted once on hist. gate empty: nothing is fitted and every config equals M3a."""

    def fit(self, hist: pd.DataFrame, cutoff: str, families=FAMILIES, rounds: int = ROUNDS):
        C = pd.Timestamp(cutoff)
        self.gate = mature_daily(hist, cutoff)
        self.models, self.best_iter = {}, {}
        if not self.gate:
            return self
        self.base = J.PoissonLGBM()  # reused for its feature matrix only
        self.base.lvl, self.base.seg = J._levels(hist, cutoff)
        h = J.training_rows(hist, cutoff)
        X, y = self.base._features(h, test_time=False), h.occupancy.to_numpy()
        w = _decay(h.trip_date, cutoff, J.P2_HL) / h.n_segments.to_numpy()
        inner = (h.trip_date >= C - pd.Timedelta(days=J.INNER_DAYS)).to_numpy()
        if inner.sum() < 100 or (~inner).sum() < 500:
            inner = None
        for f in families:
            if f in LGB_FAMILY:
                fitted = [_lgb_seed(LGB_FAMILY[f], X, y, w, inner, s, rounds) for s in J.SEEDS]
            else:  # min_child_weight and lambda act on weighted hessians: weights rescaled to mean 1
                Xc, wx = codes(X), w / w.mean()
                fitted = [_xgb_seed(Xc, y, wx, inner, s, rounds) for s in J.SEEDS]
            self.models[f] = [m for m, _ in fitted]
            self.best_iter[f] = [n for _, n in fitted]
            gc.collect()
        return self

    def family_pred(self, family: str, rows: pd.DataFrame) -> np.ndarray:
        X = self.base._features(rows, test_time=True)
        if family in LGB_FAMILY:
            p = [m.predict(X, num_threads=2) for m in self.models[family]]
        else:
            d = xgb.DMatrix(codes(X))
            p = [m.predict(d) for m in self.models[family]]
        return np.clip(np.mean(np.asarray(p, dtype=np.float64), axis=0), 0, None)  # xgboost returns float32

    def predict(self, hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str, names=tuple(CONFIGS)) -> dict:
        """{config: prediction}. Rows outside the gate are exactly M3a."""
        anchor = m3a(hist, rows, cutoff)
        out = {n: anchor.copy() for n in names}
        on = rows.train_n.isin(self.gate).to_numpy()
        if not on.any():
            return out
        sel = rows[on]
        used = {f for n in names for f in CONFIGS[n] if f != "M3a"}
        parts = {f: self.family_pred(f, sel) for f in FAMILIES if f in used} | {"M3a": anchor[on]}
        for n in names:
            out[n][on] = sum(wt * parts[f] for f, wt in CONFIGS[n].items())
        return out
