"""TASK-004 GBDT v2: stacked-cutoff LightGBM correction over B3+H17b, gated by train age."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from ady.features_v2 import build_features_v2
from ady.gbm import FIRST_CUTOFF, HORIZON, StackedGBM
from ady.validation import TEST_TRAINS

GATE_DAYS = 120
INNER_DAYS = 61
FLOOR = 20
KINDS = ("resid", "xent")  # V2a, V2b


def logit_base(base: np.ndarray) -> np.ndarray:
    p = np.clip(base, 0.01, 0.99)
    return np.log(p / (1 - p))


class StackedGBMv2(StackedGBM):
    def __init__(self, kind: str, cache: dict | None = None, rounds: int = 3000):
        assert kind in KINDS
        super().__init__({} if kind == "resid" else {"objective": "cross_entropy"}, rounds=rounds)
        self.kind = kind
        self._cache = {} if cache is None else cache

    def _window(self, df, c, key, cutoff):
        end = min(pd.Timestamp(c) + pd.Timedelta(days=HORIZON), pd.Timestamp(cutoff))
        ck = (key, c, end)  # the end date is part of the key: windows truncated by a cutoff differ
        if ck not in self._cache:
            hist = df[df.trip_date < c]
            rows = df[(df.trip_date >= c) & (df.trip_date < end) & df.train_n.isin(TEST_TRAINS)]
            self._cache[ck] = (build_features_v2(hist, rows, c), rows[["occupancy", "n_segments", "trip_date"]])
        return self._cache[ck]

    def _dataset(self, X, y, w, mask, **kw):
        X, y, w = X[mask], y[mask], w[mask]
        if self.kind == "resid":
            return lgb.Dataset(X[self.cols], y - X.base.to_numpy(), weight=w, **kw)
        return lgb.Dataset(X[self.cols], np.clip(y, 0, 1), weight=w, init_score=logit_base(X.base.to_numpy()), **kw)

    def fit(self, df: pd.DataFrame, cutoff: str, key: str = "full"):
        df = df[df.trip_date < cutoff]  # nothing at or after the cutoff can reach training
        cuts = pd.date_range(FIRST_CUTOFF, pd.Timestamp(cutoff) - pd.Timedelta(days=1), freq="MS")
        parts = [self._window(df, c.strftime("%Y-%m-%d"), key, cutoff) for c in cuts]
        X = pd.concat([p[0] for p in parts], ignore_index=True)
        meta = pd.concat([p[1] for p in parts], ignore_index=True)
        self.cols = list(X.columns)
        y, w = meta.occupancy.to_numpy(), (1 / meta.n_segments).to_numpy()
        inner = (meta.trip_date >= pd.Timestamp(cutoff) - pd.Timedelta(days=INNER_DAYS)).to_numpy()
        self.best_iter = 200
        if inner.any() and (~inner).sum() > 1000:
            dtr = self._dataset(X, y, w, ~inner)
            dva = self._dataset(X, y, w, inner, reference=dtr)
            m = lgb.train(self.params, dtr, self.rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            self.raw_best_iter = m.best_iteration
            self.best_iter = max(m.best_iteration, FLOOR)
        self.model = lgb.train(self.params, self._dataset(X, y, w, np.ones(len(y), bool)), self.best_iter)
        self.n_train, self.n_label_gt1 = len(X), int((y > 1).sum())
        return self

    def predict(self, hist, rows, cutoff):
        X = build_features_v2(hist, rows, cutoff)
        base = X.base.to_numpy()
        gate = (X.train_age >= GATE_DAYS).to_numpy()
        out = base.copy()
        if gate.any():
            Xg = X.loc[gate, self.cols]
            if self.kind == "resid":
                out[gate] = base[gate] + self.model.predict(Xg, num_threads=2)
            else:
                z = logit_base(base[gate]) + self.model.predict(Xg, raw_score=True, num_threads=2)
                out[gate] = 1 / (1 + np.exp(-z))
        return out


def gated_trains(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> list[int]:
    """Scored trains whose history at the cutoff spans at least GATE_DAYS."""
    age = (pd.Timestamp(cutoff) - hist.groupby("train_n").trip_date.min()).dt.days
    return sorted(int(t) for t in set(rows.train_n) & set(age.index[age >= GATE_DAYS]))
