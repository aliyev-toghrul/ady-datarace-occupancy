"""TASK-019: loss diversity (Poisson vs L2) and native-categorical XGBoost on P2's exact features (reports/v6_t019.md §1).

Leakage contract as count_ens: gate, levels and models from hist (< cutoff) only; a row's prediction depends on its
own columns, hist and the calendar (D2). Rows outside the mature-daily gate are exactly M3a.
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd
import xgboost as xgb

from ady import joint_glm as J
from ady.baselines import _decay
from ady.count_ens import _lgb_seed, mature_daily
from ady.direct_horizon import m3a

ROUNDS = 3000
FAMILIES = ("Q1", "L1_lgbm_l2", "L2_xgb_cat_pois", "L3_xgb_cat_l2")
LGB = {"Q1": J.P2_PARAMS, "L1_lgbm_l2": J.P2_PARAMS | {"objective": "regression"}}
XGB_BASE = {"tree_method": "hist", "max_cat_to_onehot": 4, "max_depth": 5, "min_child_weight": 40,
            "learning_rate": 0.03, "colsample_bytree": 0.8, "reg_lambda": 5.0, "nthread": 2, "verbosity": 0}
XGB = {"L2_xgb_cat_pois": XGB_BASE | {"objective": "count:poisson"},
       "L3_xgb_cat_l2": XGB_BASE | {"objective": "reg:squarederror"}}
CONFIGS = {"L1_lgbm_l2": {"L1_lgbm_l2": 1.0}, "L2_xgb_cat_pois": {"L2_xgb_cat_pois": 1.0},
           "L3_xgb_cat_l2": {"L3_xgb_cat_l2": 1.0},
           "L4_ens_4way": {"Q1": 0.25, "L1_lgbm_l2": 0.25, "L2_xgb_cat_pois": 0.25, "L3_xgb_cat_l2": 0.25},
           "L5_lgbm_pois_l2": {"Q1": 0.5, "L1_lgbm_l2": 0.5}}


def _xgb_seed(params, X, y, w, inner, seed, rounds):
    p = params | {"seed": seed}
    n = min(300, rounds)
    if inner is not None:
        dtr = xgb.DMatrix(X[~inner], y[~inner], weight=w[~inner], enable_categorical=True)
        dva = xgb.DMatrix(X[inner], y[inner], weight=w[inner], enable_categorical=True)
        m = xgb.train(p, dtr, rounds, evals=[(dva, "inner")], early_stopping_rounds=100, verbose_eval=False)
        n = m.best_iteration + 1
    return xgb.train(p, xgb.DMatrix(X, y, weight=w, enable_categorical=True), n), n


class LossDiv:
    """All four families fitted once on hist with P2's features, weights and inner holdout."""

    def fit(self, hist: pd.DataFrame, cutoff: str, families=FAMILIES, rounds: int = ROUNDS):
        C = pd.Timestamp(cutoff)
        self.gate = mature_daily(hist, cutoff)
        self.models, self.best_iter = {}, {}
        if not self.gate:
            return self
        self.base = J.PoissonLGBM()  # feature builder only
        self.base.lvl, self.base.seg = J._levels(hist, cutoff)
        h = J.training_rows(hist, cutoff)
        X, y = self.base._features(h, test_time=False), h.occupancy.to_numpy()
        w = _decay(h.trip_date, cutoff, J.P2_HL) / h.n_segments.to_numpy()
        inner = (h.trip_date >= C - pd.Timedelta(days=J.INNER_DAYS)).to_numpy()
        if inner.sum() < 100 or (~inner).sum() < 500:
            inner = None
        for f in families:
            if f in LGB:
                fitted = [_lgb_seed(LGB[f], X, y, w, inner, s, rounds) for s in J.SEEDS]
            else:  # hessian-based min_child_weight: weights rescaled to mean 1 (as T016)
                fitted = [_xgb_seed(XGB[f], X, y, w / w.mean(), inner, s, rounds) for s in J.SEEDS]
            self.models[f] = [m for m, _ in fitted]
            self.best_iter[f] = [n for _, n in fitted]
            gc.collect()
        return self

    def family_pred(self, family: str, rows: pd.DataFrame) -> np.ndarray:
        X = self.base._features(rows, test_time=True)
        if family in LGB:
            p = [m.predict(X, num_threads=2) for m in self.models[family]]
        else:
            d = xgb.DMatrix(X, enable_categorical=True)
            p = [m.predict(d) for m in self.models[family]]
        return np.clip(np.mean(np.asarray(p, dtype=np.float64), axis=0), 0, None)

    def predict(self, hist, rows, cutoff, names=("Q1", *CONFIGS)) -> dict:
        anchor = m3a(hist, rows, cutoff)
        out = {n: anchor.copy() for n in names}
        on = rows.train_n.isin(self.gate).to_numpy()
        if not on.any():
            return out
        sel = rows[on]
        parts = {f: self.family_pred(f, sel) for f in self.models}
        for n in names:
            wts = {"Q1": 1.0} if n == "Q1" else CONFIGS[n]
            out[n][on] = sum(wt * parts[f] for f, wt in wts.items())
        return out


def fit(hist, cutoff, rounds: int = ROUNDS) -> LossDiv:
    return LossDiv().fit(hist, cutoff, rounds=rounds)
