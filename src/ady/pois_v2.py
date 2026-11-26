"""TASK-017: enriched Poisson LightGBM (Q5) and its gated compositions Q5_pull / Q6 / Q7 (reports/v6_t017.md §1).

Leakage contract as joint_glm / count_ens: features, levels, encodings and gates come from hist (< cutoff) only;
a row's prediction depends on its own columns, hist and the calendar (D2). No b3/d1/M3a value is a model feature.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ady import joint_glm as J
from ady.baselines import _decay, _trip_table
from ady.count_ens import mature_daily
from ady.direct_horizon import ar_pull, m3a
from ady.dow_pool import daily_trains
from ady.gbm import _school

HL = 90
ENC_HL, ENC_M = 84, 3.0
SEEDS = (0, 1, 2, 3, 4)
ROUNDS = 3000
YOUNG_MIN = 21
PARAMS = {"objective": "poisson", "num_leaves": 31, "min_data_in_leaf": 30, "learning_rate": 0.03,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
          "num_threads": 2, "deterministic": True, "force_col_wise": True, "verbose": -1}
NEW_FEATURES = ["train_dow_mean", "seg_dow_mean", "sin_doy1", "cos_doy1", "sin_doy2", "cos_doy2", "block_frac",
                "school_break", "school_summer"]
FEATURES = [*J.P2_FEATURES, *NEW_FEATURES]
CONFIGS = ("Q5_pois_v2_core", "Q5_pull", "Q6_709_hybrid", "Q7_27_28_blend")
SEG = ["train_n", "from_station_id", "to_station_id"]


def _ages(hist: pd.DataFrame, cutoff: str) -> pd.Series:
    C = pd.Timestamp(cutoff)
    return (C - hist[hist.trip_date < C].groupby("train_n").trip_date.min()).dt.days


def gates(hist: pd.DataFrame, cutoff: str) -> dict[str, set[int]]:
    """core = mature daily (count_ens rule); q709 = 709/710 with >= 120 d; young = daily, 21 <= age < 120 d."""
    C = pd.Timestamp(cutoff)
    h = hist[hist.trip_date < C]
    age = _ages(hist, cutoff)
    core = mature_daily(hist, cutoff)
    daily = {int(t) for t in daily_trains(_trip_table(h))} if len(h) else set()
    q709 = {t for t in (709, 710) if t in age.index and age[t] >= 120}
    young = {t for t in daily if YOUNG_MIN <= age[t] < 120}
    return {"core": core, "q709": q709, "young": young}


class PoissonV2(J.PoissonLGBM):
    def _encodings(self, hist, cutoff):
        t = _trip_table(hist[hist.trip_date < pd.Timestamp(cutoff)])
        w = _decay(t.trip_date, cutoff, ENC_HL)
        g = t.assign(w=w, wy=w * t.tmean).groupby(["train_n", "dow"])[["w", "wy"]].sum().reset_index()
        prior = g.train_n.map(self.lvl).to_numpy(float)
        g["train_dow_mean"] = (g.wy + ENC_M * prior) / (g.w + ENC_M)
        self.tdm = g[["train_n", "dow", "train_dow_mean"]]
        h = hist[hist.trip_date < pd.Timestamp(cutoff)]
        hw = _decay(h.trip_date, cutoff, ENC_HL)
        s = h.assign(dow=h.trip_date.dt.day_of_week, w=hw, wy=hw * h.occupancy.to_numpy()) \
            .groupby([*SEG, "dow"])[["w", "wy"]].sum().reset_index()
        sp = s[SEG].merge(self.seg, on=SEG, how="left")["seg_level"].to_numpy() * s.train_n.map(self.lvl).to_numpy(float)
        s["seg_dow_mean"] = (s.wy + ENC_M * sp) / (s.w + ENC_M)
        self.sdm = s[[*SEG, "dow", "seg_dow_mean"]]

    def _features(self, rows, test_time):
        X = super()._features(rows, test_time)
        r = rows[SEG].assign(dow=rows.trip_date.dt.day_of_week.to_numpy())
        X["train_dow_mean"] = r.merge(self.tdm, on=["train_n", "dow"], how="left")["train_dow_mean"].to_numpy()
        X["seg_dow_mean"] = r.merge(self.sdm, on=[*SEG, "dow"], how="left")["seg_dow_mean"].to_numpy()
        ang = 2 * np.pi * rows.trip_date.dt.day_of_year.to_numpy() / 365.25
        X["sin_doy1"], X["cos_doy1"], X["sin_doy2"], X["cos_doy2"] = (np.sin(ang), np.cos(ang),
                                                                      np.sin(2 * ang), np.cos(2 * ang))
        pos, ln = X.block_pos.to_numpy(), X.block_len.to_numpy()
        X["block_frac"] = np.where(pos >= 0, pos / np.maximum(ln - 1, 1), 0.0)
        sb, ss = _school(rows.trip_date)
        X["school_break"], X["school_summer"] = sb.astype(float), ss.astype(float)
        return X[FEATURES]

    def fit(self, hist, cutoff, rounds: int = ROUNDS):
        C = pd.Timestamp(cutoff)
        self.gate = gates(hist, cutoff)
        self.models, self.best_iter = [], []
        if not (self.gate["core"] or self.gate["q709"] or self.gate["young"]):
            return self
        self.lvl, self.seg = J._levels(hist, cutoff)
        self._encodings(hist, cutoff)
        h = J.training_rows(hist, cutoff)
        X, y = self._features(h, test_time=False), h.occupancy.to_numpy()
        w = _decay(h.trip_date, cutoff, HL) / h.n_segments.to_numpy()
        inner = (h.trip_date >= C - pd.Timedelta(days=J.INNER_DAYS)).to_numpy()
        small = inner.sum() < 100 or (~inner).sum() < 500
        for seed in SEEDS:
            p = PARAMS | {"seed": seed}
            n = min(300, rounds)
            if not small:
                dtr = lgb.Dataset(X[~inner], y[~inner], weight=w[~inner])
                dva = lgb.Dataset(X[inner], y[inner], weight=w[inner], reference=dtr)
                m = lgb.train(p, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
                n = max(m.best_iteration, 1)
            self.models.append(lgb.train(p, lgb.Dataset(X, y, weight=w), n))
            self.best_iter.append(n)
        return self

    def raw(self, rows) -> np.ndarray:
        X = self._features(rows, test_time=True)
        return np.clip(np.mean([m.predict(X, num_threads=2) for m in self.models], axis=0), 0, None)


def compose(model: PoissonV2, hist, rows, cutoff) -> dict[str, np.ndarray]:
    """{config: prediction}; every row outside a config's gates is exactly M3a."""
    anchor = m3a(hist, rows, cutoff)
    out = {n: anchor.copy() for n in CONFIGS}
    g = model.gate
    core = rows.train_n.isin(g["core"]).to_numpy()
    q709 = rows.train_n.isin(g["q709"]).to_numpy()
    young = rows.train_n.isin(g["young"]).to_numpy()
    any_on = core | q709 | young
    if not model.models or not any_on.any():
        return out
    pois = np.zeros(len(rows))
    pois[any_on] = model.raw(rows[any_on])
    pulled = np.clip(ar_pull(hist, rows, cutoff, pois), 0, None)
    for n in CONFIGS:
        out[n][core] = (pulled if n == "Q5_pull" else pois)[core]
    out["Q6_709_hybrid"][q709] = 0.5 * pois[q709] + 0.5 * anchor[q709]
    out["Q7_27_28_blend"][young] = 0.5 * pois[young] + 0.5 * anchor[young]
    return out


def fit(hist, cutoff, rounds: int = ROUNDS) -> PoissonV2:
    return PoissonV2().fit(hist, cutoff, rounds)
