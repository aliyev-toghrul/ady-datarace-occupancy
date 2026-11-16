"""Phase 3, H11: 709/710 reduced-trainset regime (organizer note: Apr-Nov 2025, fewer domestic cars).

Occupancy is measured against a fixed capacity, so in the regime months the same demand shows up
as lower occupancy. H11 treats the regime as a multiplicative level factor rho:

  rho = exp( wavg_{regime months} log(L709/L_ctrl) - wavg_{normal months} log(L709/L_ctrl) )

L709 = mean trip occupancy of 709/710 in a calendar month, L_ctrl = same for the control trains
731-734 (same network, daily service; absorbs season and trend). Weights = 709/710 trips in the month.
Months used: from DAILY_START, strictly before the cutoff (the history passed in), with >= 3
regime-train trips and >= 10 control trips. rho is defined only if >= 2 regime months and >= 2
normal months qualify; otherwise rho = 1 (no adjustment), e.g. before April 2025 or when a
cold-start scenario has truncated the 709/710 history.

Use: history trip levels of 709/710 inside the window are divided by rho (put on the normal-regime
scale); a predicted row of 709/710 whose own date is inside the window is multiplied by rho (its
own columns + the published window). Test rows (Mar-Jun 2026) are never inside the window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.baselines import DAILY_START, REDUCED_709

REGIME_TRAINS = (709, 710)
CONTROL_TRAINS = (731, 732, 733, 734)
MIN_REGIME_TRIPS, MIN_CONTROL_TRIPS, MIN_MONTHS = 3, 10, 2


def in_regime(train_n: pd.Series, dates: pd.Series) -> np.ndarray:
    return (train_n.isin(REGIME_TRAINS) & dates.between(*REDUCED_709)).to_numpy()


def regime_months(hist: pd.DataFrame) -> pd.DataFrame:
    """Monthly 709/710 vs control trip-mean levels from history (the diagnostic table behind rho)."""
    t = hist[hist.trip_date >= DAILY_START].groupby("trip_id").agg(
        train_n=("train_n", "first"), trip_date=("trip_date", "first"), tmean=("occupancy", "mean"))
    t["grp"] = np.where(t.train_n.isin(REGIME_TRAINS), "reg", np.where(t.train_n.isin(CONTROL_TRAINS), "ctrl", ""))
    t = t[t.grp != ""]
    m = t.groupby([t.trip_date.dt.to_period("M"), "grp"]).tmean.agg(["mean", "size"]).unstack("grp")
    if m.empty or ("mean", "reg") not in m.columns or ("mean", "ctrl") not in m.columns:
        return pd.DataFrame(columns=["L_reg", "L_ctrl", "n_reg", "n_ctrl", "log_ratio", "regime", "used"])
    out = pd.DataFrame({"L_reg": m[("mean", "reg")], "L_ctrl": m[("mean", "ctrl")],
                        "n_reg": m[("size", "reg")].fillna(0), "n_ctrl": m[("size", "ctrl")].fillna(0)})
    out["log_ratio"] = np.log(out.L_reg / out.L_ctrl)
    lo, hi = (pd.Period(x, "M") for x in REDUCED_709)
    out["regime"] = (out.index >= lo) & (out.index <= hi)
    out["used"] = (out.n_reg >= MIN_REGIME_TRIPS) & (out.n_ctrl >= MIN_CONTROL_TRIPS) & np.isfinite(out.log_ratio)
    return out


def regime_ratio(hist: pd.DataFrame) -> float:
    m = regime_months(hist)
    m = m[m.used] if len(m) else m
    reg, nor = m[m.regime], m[~m.regime] if len(m) else m
    if len(reg) < MIN_MONTHS or len(nor) < MIN_MONTHS:
        return 1.0
    return float(np.exp(np.average(reg.log_ratio, weights=reg.n_reg) - np.average(nor.log_ratio, weights=nor.n_reg)))
