"""TASK-010 candidates (reports/v5_t010.md §1). The parts act on disjoint rows; nothing is fitted here.

D1 = H17b + C2a (route season on 709/710). D2 = D1 with the mature core rows taken from TASK-008's B1
(normalised LightGBM profile on the H17b level).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.baselines import b3_level_profile
from ady.features_v2 import H17B
from ady.profile_v2 import gate
from ady.profile_v5 import fit_family, parts, predict

C2A = H17B | {"season709": "route"}
CANDIDATES = ("D1", "D2")


def d1(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> np.ndarray:
    return np.clip(b3_level_profile(hist, rows, cutoff, C2A), 0, None)


def fit_core(df: pd.DataFrame, hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str, cache: dict, rounds: int = 3000):
    """The B1 model for this scenario, or None when no row passes the core gate (then D2 == D1)."""
    return {"B1": fit_family(df, "B1", cutoff, cache, rounds)} if gate(hist, rows, cutoff).any() else None


def d2(models, hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> np.ndarray:
    out = d1(hist, rows, cutoff)
    g = gate(hist, rows, cutoff)
    if g.any():
        out[g] = np.clip(predict(models, "B1", parts(hist, rows, cutoff)), 0, None)[g]
    return out
