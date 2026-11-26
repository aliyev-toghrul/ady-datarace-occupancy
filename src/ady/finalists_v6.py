"""TASK-021: final clean combinations F1_ens_core, F2_ens_ram27, F3_q1_shallow_bag (reports/v6_t021.md §1).

Components are re-fitted exactly as their source modules do (Q1 = count_ens LGBM_poisson, T4 = pois_refine's
half-life bag, L1 = loss_div's L2 LightGBM, RM2's 27/28 = ramadan.adjusted); the runner asserts each against the
saved predictions of T016/T018/T019/T020. Leakage contract as count_ens (hist only, D2 row-local).
"""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from ady import joint_glm as J
from ady import ramadan as R
from ady.baselines import _decay
from ady.count_ens import _lgb_seed, mature_daily
from ady.direct_horizon import m3a

ROUNDS = 3000
HALF_LIVES = (56, 112, 224)
SHALLOW = J.P2_PARAMS | {"num_leaves": 15, "min_data_in_leaf": 25}
BAGS = {"hl56": (J.P2_PARAMS, 56), "hl112": (J.P2_PARAMS, 112), "hl224": (J.P2_PARAMS, 224),
        "L1": (J.P2_PARAMS | {"objective": "regression"}, 112), "shallow": (SHALLOW, 112)}
CONFIGS = ("F1_ens_core", "F2_ens_ram27", "F3_q1_shallow_bag")
COMPONENTS = ("Q1", "T4", "L1", "shallow")


class Finalists:
    def fit(self, hist: pd.DataFrame, cutoff: str, rounds: int = ROUNDS):
        C = pd.Timestamp(cutoff)
        self.gate = mature_daily(hist, cutoff)
        self.factors = R.estimate_ramadan_factors(hist, cutoff)
        self.models, self.best_iter = {}, {}
        if not self.gate:
            return self
        self.base = J.PoissonLGBM()
        self.base.lvl, self.base.seg = J._levels(hist, cutoff)
        h = J.training_rows(hist, cutoff)
        X, y = self.base._features(h, test_time=False), h.occupancy.to_numpy()
        inner = (h.trip_date >= C - pd.Timedelta(days=J.INNER_DAYS)).to_numpy()
        if inner.sum() < 100 or (~inner).sum() < 500:
            inner = None
        for key, (params, hl) in BAGS.items():
            w = _decay(h.trip_date, cutoff, hl) / h.n_segments.to_numpy()
            got = [_lgb_seed(params, X, y, w, inner, s, rounds) for s in J.SEEDS]
            self.models[key] = [m for m, _ in got]
            self.best_iter[key] = [n for _, n in got]
            gc.collect()
        return self

    def _bag(self, key, X):
        return np.clip(np.mean(np.asarray([m.predict(X, num_threads=2) for m in self.models[key]], dtype=np.float64),
                               axis=0), 0, None)

    def components(self, rows: pd.DataFrame) -> dict[str, np.ndarray]:
        X = self.base._features(rows, test_time=True)
        b = {k: self._bag(k, X) for k in self.models}
        return {"Q1": b["hl112"], "T4": np.mean([b["hl56"], b["hl112"], b["hl224"]], axis=0), "L1": b["L1"],
                "shallow": b["shallow"]}

    def predict(self, hist, rows, cutoff) -> dict[str, np.ndarray]:
        """{config and component: prediction}. Outside the core gate: M3a, except F2 on 27/28 (RM2)."""
        anchor = m3a(hist, rows, cutoff)
        out = {n: anchor.copy() for n in (*CONFIGS, *COMPONENTS)}
        g27 = rows.train_n.isin(R.GROUPS["27/28"]).to_numpy()
        if g27.any():
            out["F2_ens_ram27"][g27] = R.adjusted(hist, rows[g27], cutoff, self.factors)
        core = rows.train_n.isin(self.gate).to_numpy()
        if core.any() and self.models:
            c = self.components(rows[core])
            for k in COMPONENTS:
                out[k][core] = c[k]
            ens = 0.4 * c["Q1"] + 0.3 * c["T4"] + 0.3 * c["L1"]
            out["F1_ens_core"][core] = ens
            out["F2_ens_ram27"][core] = ens
            out["F3_q1_shallow_bag"][core] = 0.5 * c["Q1"] + 0.5 * c["shallow"]
        return out


def fit(hist, cutoff, rounds: int = ROUNDS) -> Finalists:
    return Finalists().fit(hist, cutoff, rounds)
