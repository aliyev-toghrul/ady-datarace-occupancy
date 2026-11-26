"""TASK-008 (reports/v5_t008.md §1): recency-weighted segment-profile model, normalised to B3's mean profile.

The trip level stays B3+H17b. Learners predict the segment shape; at predict time the learned profile is
rescaled so that its mean over the train's reference segment set equals B3's. D2: the reference set comes from
the train's most recent trip in `hist`, and synthetic rows take date and departure time from the row itself.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

from ady.gbm import FIRST_CUTOFF, HORIZON
from ady.profile_v2 import ONEHOT, ProfileModel, build_profile_features, gate
from ady.validation import TEST_TRAINS

HALF_LIFE = 90
INNER_DAYS = 56
SEEDS = (0, 1, 2)
CONFIGS = ("B1", "B2", "B3")  # LightGBM, Ridge, equal mean of their normalised profiles
FAMILIES = ("B1", "B2")
SEG = ["train_n", "from_station_id", "to_station_id"]
KEY = ["train_n", "trip_date", "departure_time"]
LGB_PARAMS = {"objective": "regression", "num_leaves": 15, "min_data_in_leaf": 200, "feature_fraction": 0.8,
              "lambda_l2": 5.0, "learning_rate": 0.03, "num_threads": 2, "deterministic": True,
              "force_row_wise": True, "verbose": -1}


def training_set(df: pd.DataFrame, cutoff: str, cache: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gated (mature core) rows of monthly as-of windows; target q - b3_prof, recency x tmean^2 weights."""
    C = pd.Timestamp(cutoff)
    df = df[df.trip_date < C]
    parts = []
    for t in pd.date_range(FIRST_CUTOFF, C - pd.Timedelta(days=1), freq="MS"):
        c = t.strftime("%Y-%m-%d")
        end = min(t + pd.Timedelta(days=HORIZON), C)
        if (c, end) not in cache:
            hist = df[df.trip_date < t]
            rows = df[(df.trip_date >= t) & (df.trip_date < end) & df.train_n.isin(TEST_TRAINS)]
            rows = rows[gate(hist, rows, c)]
            if len(rows):
                tmean = rows.groupby("trip_id").occupancy.transform("mean")
                rows, tmean = rows[tmean > 0], tmean[tmean > 0]
            if len(rows):
                X, _, prof = build_profile_features(hist, rows, c)
                meta = pd.DataFrame({"y": (rows.occupancy / tmean).to_numpy() - prof,
                                     "tmean2": (tmean ** 2).to_numpy(), "n_segments": rows.n_segments.to_numpy(),
                                     "trip_date": rows.trip_date.to_numpy(), "train_n": rows.train_n.to_numpy(),
                                     "window": t, "window_end": end})
                cache[(c, end)] = (X, meta)
            else:
                cache[(c, end)] = None
        if cache[(c, end)] is not None:
            parts.append(cache[(c, end)])
    X = pd.concat([p[0] for p in parts], ignore_index=True)
    meta = pd.concat([p[1] for p in parts], ignore_index=True)
    meta["w"] = 0.5 ** ((C - meta.trip_date).dt.days / HALF_LIFE) / meta.n_segments * meta.tmean2
    return X, meta


class LGBM:
    def __init__(self, rounds: int = 3000):
        self.rounds = rounds

    def fit(self, X, meta, cutoff):
        y, w = meta.y.to_numpy(), meta.w.to_numpy()
        inner = (meta.trip_date >= pd.Timestamp(cutoff) - pd.Timedelta(days=INNER_DAYS)).to_numpy()
        assert inner.sum() > 100 and (~inner).sum() > 1000, "inner split too small"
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

    def resid(self, X):
        return np.mean([m.predict(X, num_threads=2) for m in self.models], axis=0)


class RidgeModel:
    """TASK-005's P5b design (one-hots, order x direction x day-class crosses), alpha 10, recency weights."""

    _cats = staticmethod(ProfileModel._cats)
    _design = ProfileModel._design

    def fit(self, X, meta, cutoff):
        self.num = [c for c in X.columns if c not in ONEHOT]
        self.mu = X[self.num].mean()
        self.sd = X[self.num].std(ddof=0).replace(0, 1.0)
        self.enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(self._cats(X))
        self.model = Ridge(alpha=10.0, solver="cholesky").fit(self._design(X), meta.y.to_numpy(),
                                                              sample_weight=meta.w.to_numpy())
        self.best_iter = []
        return self

    def resid(self, X):
        # per-row sum instead of a BLAS matrix product, so the result cannot depend on the batch size
        return (self._design(X) * self.model.coef_).sum(axis=1) + self.model.intercept_


def fit_family(df, name: str, cutoff: str, cache: dict, rounds: int = 3000):
    X, meta = training_set(df, cutoff, cache)
    m = (LGBM(rounds) if name == "B1" else RidgeModel()).fit(X, meta, cutoff)
    m.n_train, m.weight_sum = len(X), float(meta.w.sum())
    return m


def reference_segments(hist: pd.DataFrame, trains) -> pd.DataFrame:
    """Each train's segment rows of its most recent trip in hist (labels removed)."""
    h = hist[hist.train_n.isin(trains)]
    last = h.sort_values(["trip_date", "trip_id"]).groupby("train_n").trip_id.last()
    s = h[h.trip_id.isin(set(last))].sort_values(["train_n", "segment_order"])
    return s.assign(occupancy=np.nan)


def parts(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> dict:
    """Everything predict needs that does not depend on a fitted model."""
    X, lvl, prof = build_profile_features(hist, rows, cutoff)
    g = gate(hist, rows, cutoff)
    out = {"lvl": lvl, "prof": prof, "gate": g, "use": np.zeros(len(rows), bool)}
    if not g.any():
        return out
    sub = rows[g]
    S = reference_segments(hist, sub.train_n.unique())
    known = set(map(tuple, S[SEG].to_numpy()))
    out["use"][g] = [k in known for k in map(tuple, sub[SEG].to_numpy())]  # else: fall back to B3's profile
    use = out["use"]
    if not use.any():
        return out
    keys = rows.loc[use, KEY].drop_duplicates()
    synth = keys.merge(S.drop(columns=["trip_date", "departure_time"]), on="train_n", how="left")
    synth["trip_date"] = synth.trip_date.astype(rows.trip_date.dtype)
    Xs, _, ps = build_profile_features(hist, synth, cutoff)
    out |= {"X": X[use], "Xs": Xs, "ps": ps, "synth_key": pd.MultiIndex.from_frame(synth[KEY]),
            "row_key": pd.MultiIndex.from_frame(rows.loc[use, KEY])}
    return out


def profile(model, pt: dict) -> np.ndarray:
    """Normalised profile for every row; B3's profile where the row is not gated or not in the reference set."""
    out = pt["prof"].copy()
    use = pt["use"]
    if use.any():
        hat = pt["prof"][use] + model.resid(pt["X"])
        s = pd.DataFrame({"hat": pt["ps"] + model.resid(pt["Xs"]), "b3": pt["ps"]}, index=pt["synth_key"])
        s = s.groupby(level=list(range(len(KEY)))).mean()
        assert (s.hat > 0).all(), "non-positive mean profile"
        ratio = (s.b3 / s.hat).reindex(pt["row_key"]).to_numpy()
        assert np.isfinite(ratio).all()
        out[use] = hat * ratio
    return out


def predict(models: dict, name: str, pt: dict) -> np.ndarray:
    p = (profile(models["B1"], pt) + profile(models["B2"], pt)) / 2 if name == "B3" else profile(models[name], pt)
    return pt["lvl"] * p
