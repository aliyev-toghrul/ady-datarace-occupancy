"""D-1 (TASK-002b): is B3_h56 biased on core 731-734 at private-like horizons (>= 46 d)? Read-only diagnostic.

Usage: uv run python scripts/diag_core_horizon.py   (prints markdown tables; writes nothing)
Bias = trip-weighted (1/n_segments) mean(pred - actual). Rule (TASK-002, fixed before any number):
opens a TASK-003 hypothesis only if core late-normal bias has the same sign on F1, F3, F2 and |bias| >= 0.015 on each.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.baselines import _CAL, b3_level_profile
from ady.calendar import CALENDAR_VERSION
from ady.data import load
from ady.metric import weighted_rmse
from ady.validation import CORE_TRAINS, EARLY_DAYS, FOLDS, split

assert CALENDAR_VERSION == "v2"
H = {"half_life": 56}


def stats(v: pd.DataFrame) -> dict:
    if not len(v):
        return {"rows": 0, "trips": 0, "bias": np.nan, "wrmse": np.nan}
    w = 1 / v.n_segments
    return {"rows": len(v), "trips": v.trip_id.nunique(), "bias": float(np.average(v.p - v.occupancy, weights=w)),
            "wrmse": weighted_rmse(v.occupancy, v.p, v.n_segments)}


def main() -> None:
    df = load("train")
    rows, months, dirs, q = [], [], [], []
    for f in FOLDS[:3]:
        hist, val = split(df, f)
        v = val.assign(p=np.clip(b3_level_profile(hist, val, f.cutoff, H), 0, None))
        v["h"] = (v.trip_date - pd.Timestamp(f.cutoff)).dt.days
        v["seg"] = np.where(v.h < EARLY_DAYS, "early", "late")
        v["day"] = np.where(_CAL.daytype.reindex(v.trip_date).to_numpy() == "normal", "normal", "holiday")
        c = v[v.train_n.isin(CORE_TRAINS)]
        for name, s in [("early", c[c.seg == "early"]), ("late", c[c.seg == "late"]),
                        ("late_normal", c[(c.seg == "late") & (c.day == "normal")]),
                        ("late_holiday", c[(c.seg == "late") & (c.day == "holiday")])]:
            rows.append({"fold": f.name, "subset": name} | stats(s))
        for m, s in c.groupby(c.trip_date.dt.to_period("M")):
            months.append({"fold": f.name, "month": str(m)} | stats(s))
        for d, s in c[c.seg == "late"].groupby("direction"):
            dirs.append({"fold": f.name, "direction": d} | stats(s))
        z = v[v.train_n.isin((709, 710))]
        for name in ("early", "late"):
            q.append({"fold": f.name, "subset": name} | stats(z[z.seg == name]))
    R = pd.DataFrame(rows)
    ln = R[R.subset == "late_normal"].set_index("fold").bias
    same = bool((np.sign(ln) == np.sign(ln.iloc[0])).all())
    big = bool((ln.abs() >= 0.015).all())
    print("### Core 731-734: early / late / late by daytype (B3_h56, calendar v2)\n")
    print(R.round(4).to_markdown(index=False))
    print("\n### Core per calendar month\n")
    print(pd.DataFrame(months).round(4).to_markdown(index=False))
    print("\n### Core late bias by direction\n")
    print(pd.DataFrame(dirs).round(4).to_markdown(index=False))
    print("\n### 709/710 early / late (descriptive)\n")
    print(pd.DataFrame(q).round(4).to_markdown(index=False))
    print(f"\n**Rule:** late_normal bias F1/F3/F2 = {ln.round(4).to_dict()}; same sign: {same}; all |bias| >= 0.015: {big} "
          f"-> {'OPENS TASK-003' if same and big else 'CLOSED (core long-horizon level drift)'}")


if __name__ == "__main__":
    main()
