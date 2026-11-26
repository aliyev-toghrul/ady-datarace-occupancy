"""TASK-018: refinements of Q1 (gated Poisson) on P2's feature set (reports/v6_t018.md §1).

Leakage contract as count_ens: gates, levels and models come from hist (< cutoff) only; a row's prediction depends
on its own columns, hist and the calendar (D2). No b3/d1/M3a value is a model feature; no new target encoding.
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ady import count_ens as E
from ady import joint_glm as J
from ady.baselines import _decay, _trip_table
from ady.direct_horizon import m3a
from ady.dow_pool import daily_trains
from ady.gbm import _school

HALF_LIVES = (56, 112, 224)
BASE_HL = J.P2_HL  # 112: the Q1 model
CAL_FEATURES = ["block_frac", "school_break", "school_summer"]
HGB_PARAMS = {"loss": "poisson", "max_leaf_nodes": 31, "min_samples_leaf": 40, "learning_rate": 0.03,
              "l2_regularization": 5.0, "max_iter": 500, "early_stopping": False}
HGB_CATEGORICAL = ("train_n", "direction", "daytype")  # station ids exceed sklearn's 255 categories: ordinal
CONFIGS = ("T1_daily_only_pois", "T2a_hgb_only", "T2b_q1_hgb_50_50", "T3_q1_plus_709_hybrid", "T4_multi_hl_pois")
REF = "Q1_poisson_gated"


class DailyPoisson(J.PoissonLGBM):
    """P2 plus three calendar columns."""

    def _features(self, rows, test_time):
        X = super()._features(rows, test_time)
        pos, ln = X.block_pos.to_numpy(), X.block_len.to_numpy()
        X["block_frac"] = np.where(pos >= 0, pos / np.maximum(ln - 1, 1), 0.0)
        sb, ss = _school(rows.trip_date)
        X["school_break"], X["school_summer"] = sb.astype(float), ss.astype(float)
        return X[[*J.P2_FEATURES, *CAL_FEATURES]]


def daily_rows(hist: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Daily era, daily-service trains only (the dow_pool rule on hist)."""
    h = hist[hist.trip_date < pd.Timestamp(cutoff)]
    keep = daily_trains(_trip_table(h))
    return h[(h.trip_date >= J.DAILY_ERA) & h.train_n.isin(keep)]


def q709_gate(hist: pd.DataFrame, cutoff: str) -> set[int]:
    age = (pd.Timestamp(cutoff) - hist[hist.trip_date < pd.Timestamp(cutoff)].groupby("train_n").trip_date.min()).dt.days
    return {t for t in (709, 710) if t in age.index and age[t] >= E.MATURE_DAYS}


def _lgb_bag(model: J.PoissonLGBM, h: pd.DataFrame, cutoff: str, half_life: int, rounds: int):
    """3-seed Poisson bag, exactly count_ens' LGBM_poisson loop, on rows h with the given half-life."""
    X, y = model._features(h, test_time=False), h.occupancy.to_numpy()
    w = _decay(h.trip_date, cutoff, half_life) / h.n_segments.to_numpy()
    inner = (h.trip_date >= pd.Timestamp(cutoff) - pd.Timedelta(days=J.INNER_DAYS)).to_numpy()
    if inner.sum() < 100 or (~inner).sum() < 500:
        inner = None
    fitted = [E._lgb_seed(J.P2_PARAMS, X, y, w, inner, s, rounds) for s in J.SEEDS]
    return [m for m, _ in fitted], [n for _, n in fitted]


def fit_hgb(X: pd.DataFrame, y, w, seed: int = 0, rounds: int = HGB_PARAMS["max_iter"]):
    mask = [c in HGB_CATEGORICAL for c in X.columns]
    p = HGB_PARAMS | {"max_iter": rounds}
    with threadpool_limits(limits=2, user_api="openmp"):
        return HistGradientBoostingRegressor(categorical_features=mask, random_state=seed, **p).fit(
            E.codes(X), y, sample_weight=w)


class Refine:
    """All models of one scenario. Nothing is fitted when no train passes a gate."""

    def fit(self, hist: pd.DataFrame, cutoff: str, rounds: int = 3000, hgb_rounds: int = HGB_PARAMS["max_iter"]):
        self.gate, self.q709 = E.mature_daily(hist, cutoff), q709_gate(hist, cutoff)
        self.lgb, self.best_iter = {}, {}
        if not (self.gate or self.q709):
            return self
        lvl, seg = J._levels(hist, cutoff)
        self.base = J.PoissonLGBM()
        self.base.lvl, self.base.seg = lvl, seg
        h = J.training_rows(hist, cutoff)
        for hl in HALF_LIVES if self.gate else (BASE_HL,):
            self.lgb[hl], self.best_iter[f"hl{hl}"] = _lgb_bag(self.base, h, cutoff, hl, rounds)
            gc.collect()
        if self.gate:
            self.daily = DailyPoisson()
            self.daily.lvl, self.daily.seg = lvl, seg
            self.t1, self.best_iter["T1"] = _lgb_bag(self.daily, daily_rows(hist, cutoff), cutoff, BASE_HL, rounds)
            # sklearn's fit has no randomness here (no early stopping, no feature sampling, < 200k rows), so the
            # specified seeds 0..2 give identical models: one is fitted.
            w = _decay(h.trip_date, cutoff, BASE_HL) / h.n_segments.to_numpy()
            self.hgb = fit_hgb(self.base._features(h, test_time=False), h.occupancy.to_numpy(), w, rounds=hgb_rounds)
        return self

    def raw(self, key, rows: pd.DataFrame) -> np.ndarray:
        """Clipped prediction of one component: 'T1', 'HGB' or a half-life."""
        if key == "HGB":
            with threadpool_limits(limits=2, user_api="openmp"):
                p = self.hgb.predict(E.codes(self.base._features(rows, test_time=True)))
        else:
            model, boosters = (self.daily, self.t1) if key == "T1" else (self.base, self.lgb[key])
            X = model._features(rows, test_time=True)
            p = np.mean([m.predict(X, num_threads=2) for m in boosters], axis=0)
        return np.clip(np.asarray(p, dtype=np.float64), 0, None)

    def predict(self, hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> dict[str, np.ndarray]:
        """{config or Q1: prediction}; every row outside a config's gates is exactly M3a."""
        anchor = m3a(hist, rows, cutoff)
        out = {n: anchor.copy() for n in (REF, *CONFIGS)}
        core = rows.train_n.isin(self.gate).to_numpy()
        if core.any():
            r = rows[core]
            q1 = self.raw(BASE_HL, r)
            hgb = self.raw("HGB", r)
            out[REF][core] = out["T3_q1_plus_709_hybrid"][core] = q1
            out["T1_daily_only_pois"][core] = self.raw("T1", r)
            out["T2a_hgb_only"][core] = hgb
            out["T2b_q1_hgb_50_50"][core] = 0.5 * q1 + 0.5 * hgb
            out["T4_multi_hl_pois"][core] = np.mean([self.raw(hl, r) if hl != BASE_HL else q1
                                                     for hl in HALF_LIVES], axis=0)
        q = rows.train_n.isin(self.q709).to_numpy()
        if q.any():
            out["T3_q1_plus_709_hybrid"][q] = 0.5 * self.raw(BASE_HL, rows[q]) + 0.5 * anchor[q]
        return out
