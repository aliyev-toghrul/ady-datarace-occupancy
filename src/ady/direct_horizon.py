"""TASK-014: direct horizon residual models and statistical short memory on top of D1 (reports/v6_t014.md §1).

Legality: every lag and every table comes from hist (< cutoff). Nothing is rolled forward, no prediction is
ever used as a feature other than d1_pred (itself a hist-only function of the row), and no value depends on
which other rows are being predicted (D2).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ady.baselines import _CAL, _decay, b3_level_profile
from ady.combine_v5 import C2A, d1
from ady.gbm import DAYTYPES
from ady.validation import TEST_TRAINS

FIRST_CUTOFF = "2024-07-01"
HALF_LIFE = 120
INNER_DAYS = 42
SEEDS = (0, 1, 2)
ROUNDS = 3000
MIN_ROWS = 500  # fewer training rows: no model, the prediction stays D1
MIN_INNER, MIN_OUTER, FALLBACK_ROUNDS = 100, 500, 300
PARAMS = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 50,
          "lambda_l2": 5.0, "feature_fraction": 0.8, "num_threads": 2, "deterministic": True,
          "force_col_wise": True, "verbose": -1}
SEG_KEY = ["train_n", "from_station_id", "to_station_id"]
# horizon buckets [lo, hi] in days from the cutoff
W1 = ((0, 6),)
MULTI = ((0, 6), (7, 13), (14, 27))
F_M1 = ["d1_pred", "seg_lag_7d", "seg_lag_14d", "seg_mean_2_same_dow", "seg_mean_4_same_dow", "trip_lag_7d",
        "trip_mean_2_same_dow", "lag_minus_d1", "horizon", "train_n", "dow", "daytype", "seg_frac"]
F_M2 = [*(f"seg_mean_{n}_same_dow" for n in (1, 2, 4)), *(f"trip_mean_{n}_same_dow" for n in (1, 2, 4)),
        "seg_lag_364d", "d1_pred", "horizon", "dow", "daytype", "train_n", "seg_frac"]
SPECS = {"M1_w1_direct_lgbm": (W1, F_M1), "M2_multi_horizon_lgbm": (MULTI, F_M2)}
# M3 fixed hyperparameters (pre-registered)
ALPHA0, TAU, PULL_DAYS, PULL_WINDOW, PULL_HL, PULL_M = 0.45, 7.0, 28, 28, 14, 1.5
FD_HL = 112
CONFIGS = ("M1_w1_direct_lgbm", "M2_multi_horizon_lgbm", "M3a_ar_pull", "M3b_decayed_dow")


def horizon(rows: pd.DataFrame, cutoff: str) -> np.ndarray:
    return (rows.trip_date - pd.Timestamp(cutoff)).dt.days.to_numpy()


# ---------------------------------------------------------------- features

def _join(rows: pd.DataFrame, tab: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return rows[keys].merge(tab, on=keys, how="left")


def _same_dow(h: pd.DataFrame, rows: pd.DataFrame, keys: list[str], value: str, prefix: str) -> dict:
    """Mean of the last 1 / 2 / 4 same-weekday observations of `keys` in h."""
    h = h.sort_values("trip_date", kind="stable")
    out = {}
    for n in (1, 2, 4):
        last = h.groupby([*keys, "dow"]).tail(n)
        tab = last.groupby([*keys, "dow"])[value].mean().rename("v").reset_index()
        out[f"{prefix}_mean_{n}_same_dow"] = _join(rows, tab, [*keys, "dow"]).v.to_numpy(float)
    return out


def features(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """All M1 and M2 columns for `rows` as of `cutoff`."""
    hist = hist[hist.trip_date < cutoff]
    h = hist[hist.train_n.isin(TEST_TRAINS)]
    h = h.assign(dow=h.trip_date.dt.day_of_week)
    trips = h.groupby(["train_n", "trip_date"], as_index=False).occupancy.mean()
    trips["dow"] = trips.trip_date.dt.day_of_week
    seg = h.groupby([*SEG_KEY, "trip_date", "dow"], as_index=False).occupancy.mean()
    r = rows.assign(dow=rows.trip_date.dt.day_of_week)
    out = {}
    for k in (7, 14, 364):  # exact calendar lag; NaN when date - k is not before the cutoff
        j = r.assign(trip_date=r.trip_date - pd.Timedelta(days=k))
        out[f"seg_lag_{k}d"] = _join(j, seg[[*SEG_KEY, "trip_date", "occupancy"]],
                                     [*SEG_KEY, "trip_date"]).occupancy.to_numpy(float)
        if k == 7:
            out["trip_lag_7d"] = _join(j, trips[["train_n", "trip_date", "occupancy"]],
                                       ["train_n", "trip_date"]).occupancy.to_numpy(float)
    out |= _same_dow(seg, r, SEG_KEY, "occupancy", "seg")
    out |= _same_dow(trips, r, ["train_n"], "occupancy", "trip")
    p = d1(hist, rows, cutoff)
    out |= {"d1_pred": p, "lag_minus_d1": out["seg_lag_7d"] - p, "horizon": horizon(rows, cutoff).astype(float),
            "train_n": pd.Categorical(rows.train_n, categories=list(TEST_TRAINS)),
            "dow": pd.Categorical(r.dow, categories=range(7)),
            "daytype": pd.Categorical(_CAL.daytype.reindex(rows.trip_date).to_numpy(), categories=list(DAYTYPES)),
            "seg_frac": (rows.segment_order / rows.n_segments).to_numpy(float)}
    return pd.DataFrame(out, index=rows.index)


# ---------------------------------------------------------------- training

def training_set(hist: pd.DataFrame, cutoff: str, days: int, cache: dict, ckey) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stacked weekly as-of windows: rows in [c, min(c + days, cutoff)), features from hist < c."""
    C = pd.Timestamp(cutoff)
    hist = hist[hist.trip_date < C]
    Xs, ms = [], []
    for c in pd.date_range(FIRST_CUTOFF, C - pd.Timedelta(days=7), freq="7D"):
        end = min(c + pd.Timedelta(days=days), C)
        k = (ckey, c, end)
        if k not in cache:
            h = hist[hist.trip_date < c]
            rows = hist[(hist.trip_date >= c) & (hist.trip_date < end) & hist.train_n.isin(TEST_TRAINS)]
            cache[k] = None
            if len(rows) and len(h):
                cache[k] = (features(h, rows, c.strftime("%Y-%m-%d")).reset_index(drop=True),
                            rows[["occupancy", "n_segments", "trip_date"]].reset_index(drop=True))
        if cache[k] is not None:
            Xs.append(cache[k][0])
            ms.append(cache[k][1])
    if not Xs:
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(Xs, ignore_index=True), pd.concat(ms, ignore_index=True)


def _fit_bag(X: pd.DataFrame, meta: pd.DataFrame, cutoff: str, rounds: int):
    """3 seeds; early stopping on the last INNER_DAYS days, then a refit on all rows at best_iter."""
    C = pd.Timestamp(cutoff)
    y = meta.occupancy.to_numpy() - X.d1_pred.to_numpy()
    w = 0.5 ** ((C - meta.trip_date).dt.days.to_numpy() / HALF_LIFE) / meta.n_segments.to_numpy()
    inner = (meta.trip_date >= C - pd.Timedelta(days=INNER_DAYS)).to_numpy()
    early = inner.sum() >= MIN_INNER and (~inner).sum() >= MIN_OUTER
    models, iters = [], []
    for seed in SEEDS:
        p = PARAMS | {"seed": seed}
        n = min(FALLBACK_ROUNDS, rounds)
        if early:
            dtr = lgb.Dataset(X[~inner], y[~inner], weight=w[~inner])
            dva = lgb.Dataset(X[inner], y[inner], weight=w[inner], reference=dtr)
            m = lgb.train(p, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
            n = max(m.best_iteration, 1)
        models.append(lgb.train(p, lgb.Dataset(X, y, weight=w), n))
        iters.append(n)
    return models, iters


def fit(name: str, hist: pd.DataFrame, cutoff: str, cache: dict, ckey="full", rounds: int = ROUNDS) -> list:
    """One entry per horizon bucket: (lo, hi, features, models or None, best_iters)."""
    buckets, cols = SPECS[name]
    X, meta = training_set(hist, cutoff, max(hi for _, hi in buckets) + 1, cache, ckey)
    out = []
    for lo, hi in buckets:
        m = X.horizon.between(lo, hi).to_numpy() if len(X) else np.zeros(0, bool)
        models, iters = None, []
        if m.sum() >= MIN_ROWS:
            models, iters = _fit_bag(X.loc[m, cols], meta[m], cutoff, rounds)
        out.append((lo, hi, cols, models, iters))
    return out


def predict(fitted: list, hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> np.ndarray:
    """D1, plus the bucket's residual model on rows whose horizon falls inside a fitted bucket."""
    out = np.clip(d1(hist, rows, cutoff), 0, None)
    h = horizon(rows, cutoff)
    X = None
    for lo, hi, cols, models, _ in fitted:
        m = (h >= lo) & (h <= hi)
        if models is None or not m.any():
            continue
        if X is None:
            X = features(hist, rows, cutoff)
        Xm = X.loc[m, cols]
        out[m] = np.clip(Xm.d1_pred.to_numpy() + np.mean([b.predict(Xm) for b in models], axis=0), 0, None)
    return out


# ---------------------------------------------------------------- M3: statistical short memory

def ar_pull(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str, base: np.ndarray) -> np.ndarray:
    """(1 - a(h)) * base + a(h) * recent same-dow segment mean (last 28 d, decayed, shrunk toward base)."""
    C = pd.Timestamp(cutoff)
    h = hist[(hist.trip_date >= C - pd.Timedelta(days=PULL_WINDOW)) & (hist.trip_date < C)]
    w = _decay(h.trip_date, cutoff, PULL_HL)
    keys = [*SEG_KEY, "dow"]
    g = h.assign(dow=h.trip_date.dt.day_of_week, _w=w, _wy=w * h.occupancy.to_numpy())
    tab = g.groupby(keys)[["_wy", "_w"]].sum().reset_index()
    j = _join(rows.assign(dow=rows.trip_date.dt.day_of_week), tab, keys)
    S, W = j._wy.fillna(0).to_numpy(), j._w.fillna(0).to_numpy()
    recent = (S + PULL_M * base) / (W + PULL_M)
    hz = horizon(rows, cutoff)
    a = np.where(hz < PULL_DAYS, ALPHA0 * np.exp(-hz / TAU), 0.0)
    return np.where(W > 0, (1 - a) * base + a * recent, base)


def m3a(hist, rows, cutoff):
    return np.clip(ar_pull(hist, rows, cutoff, d1(hist, rows, cutoff)), 0, None)


def m3b(hist, rows, cutoff):
    base = np.clip(b3_level_profile(hist, rows, cutoff, C2A | {"fd_half_life": FD_HL}), 0, None)
    return np.clip(ar_pull(hist, rows, cutoff, base), 0, None)
