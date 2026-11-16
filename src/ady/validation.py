"""Temporal folds and official-metric scoring (specs/validation_protocol.md v2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ady.metric import weighted_rmse

# Train numbers present in test.csv (read from test's own train_n column at design time).
# Validation scores only these trains; train-only extras (71-74, 735/736) stay usable as history.
TEST_TRAINS = (27, 28, 709, 710, 731, 732, 733, 734)
EARLY_DAYS = 46  # Mar 1 - Apr 15 public window length


@dataclass(frozen=True)
class Fold:
    name: str
    cutoff: str
    end: str  # inclusive
    score_trains: tuple = TEST_TRAINS
    truncate_route: str | None = None  # simulate a new route: keep only its last `keep_days` before cutoff
    keep_days: int = 49

    def data(self, df: pd.DataFrame) -> pd.DataFrame:
        """The dataset as seen in this scenario (applied identically to every model)."""
        if self.truncate_route is None:
            return df
        start = pd.Timestamp(self.cutoff) - pd.Timedelta(days=self.keep_days)
        drop = (df.route == self.truncate_route) & (df.trip_date < start)
        return df[~drop]


FOLDS = (
    Fold("F1", "2025-03-01", "2025-06-30"),
    Fold("F3", "2025-07-01", "2025-10-31"),
    Fold("F2", "2025-11-01", "2026-02-28"),
    Fold("F4", "2026-02-01", "2026-02-28"),  # diagnostic: Gəncə–Qəbələ with ~3 weeks of history
)
CORE_TRAINS = (731, 732, 733, 734)
QZ, QB = "Bakı-Qazax-Bakı", "Bakı-Qəbələ-Bakı"
# Cold-start scenarios (protocol v3). CSR = real launch of 731-734 on 2024-06-14 (~7 weeks history at cutoff).
# CS-* = simulated new route: the whole route keeps only its last 49 days (as 27/28 have ~7 weeks in test).
CS_FOLDS = (
    Fold("CSR", "2024-08-01", "2024-11-30", CORE_TRAINS),
    *(Fold(f"CS-QZ-{c[2:7]}", c, e, CORE_TRAINS, QZ) for c, e in
      [("2025-03-01", "2025-06-30"), ("2025-07-01", "2025-10-31"), ("2025-11-01", "2026-02-28")]),
    *(Fold(f"CS-QB-{c[2:7]}", c, e, (709, 710), QB) for c, e in
      [("2025-03-01", "2025-06-30"), ("2025-07-01", "2025-10-31"), ("2025-11-01", "2026-02-28")]),
)


def split(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = fold.data(df)
    hist = df[df.trip_date < fold.cutoff]
    val = df[(df.trip_date >= fold.cutoff) & (df.trip_date <= fold.end) & df.train_n.isin(fold.score_trains)]
    assert hist.trip_date.max() < val.trip_date.min()
    return hist, val


def _wr(y, p, n, mask) -> float:
    return weighted_rmse(y[mask], p[mask], n[mask]) if mask.any() else float("nan")


def score(val: pd.DataFrame, pred: np.ndarray, cutoff: str, hist_trains=()) -> dict[str, float]:
    y, n = val.occupancy.to_numpy(), val.n_segments.to_numpy()
    h = (val.trip_date - pd.Timestamp(cutoff)).dt.days.to_numpy()
    early = h < EARLY_DAYS
    warm = val.train_n.isin(hist_trains).to_numpy()  # trains with history before cutoff
    core = val.train_n.isin(CORE_TRAINS).to_numpy()
    out = {"all": weighted_rmse(y, pred, n), "early": _wr(y, pred, n, early), "late": _wr(y, pred, n, ~early),
           "warm": _wr(y, pred, n, warm), "core": _wr(y, pred, n, core)}
    return out


def breakdown(val: pd.DataFrame, pred: np.ndarray, by: str | list[str]) -> pd.DataFrame:
    v = val.assign(pred=pred)
    rows = {}
    for k, g in v.groupby(by):
        rows[k] = {"trips": g.trip_id.nunique(),
                   "wrmse": weighted_rmse(g.occupancy, g.pred, g.n_segments),
                   "bias": float(np.average(g.pred - g.occupancy, weights=1 / g.n_segments))}
    return pd.DataFrame(rows).T


def trip_bootstrap_diff(val: pd.DataFrame, pa: np.ndarray, pb: np.ndarray, n_boot=1000, seed=0):
    """95% CI of WRMSE(a) - WRMSE(b), resampling whole trips."""
    w = 1 / val.n_segments.to_numpy()
    y = val.occupancy.to_numpy()
    ea = w * (y - np.clip(pa, 0, None)) ** 2
    eb = w * (y - np.clip(pb, 0, None)) ** 2
    t = pd.DataFrame({"t": val.trip_id.to_numpy(), "ea": ea, "eb": eb, "w": w}).groupby("t").sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(t), size=(n_boot, len(t)))
    A, B, W = (t[c].to_numpy()[idx].sum(1) for c in ("ea", "eb", "w"))
    d = np.sqrt(A / W) - np.sqrt(B / W)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
