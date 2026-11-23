"""Read-only diagnostics for the autonomous March-gap plan (no model change, no ledger rows).

Usage: uv run python scripts/diag_march_gap.py
Prints: (1) B3_h56 error by daytype x direction on F1/F2; (2) error by block position inside long blocks;
(3) the test-period calendar (daytype per date, Mar-Apr 2026) and test trip weight by daytype (row columns only);
(4) extra-train (71-74, 735/736) dates and the regular trains' dow-adjusted ratio on those dates.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_phase3_exp1 as e1  # noqa: E402

from ady.baselines import _CAL, _trip_table, _factor  # noqa: E402
from ady.data import load  # noqa: E402
from ady.metric import weighted_rmse  # noqa: E402
from ady.validation import FOLDS, split  # noqa: E402

pd.set_option("display.width", 200)


def err_table(val, p, keys):
    v = val.assign(p=p, w=1 / val.n_segments, e=lambda d: d.w * (d.occupancy - d.p) ** 2, b=lambda d: d.w * (d.p - d.occupancy))
    g = v.groupby(keys).agg(trips=("trip_id", "nunique"), W=("w", "sum"), E=("e", "sum"), B=("b", "sum"))
    g["wrmse"] = np.sqrt(g.E / g.W)
    g["bias"] = g.B / g.W
    g["sse_share"] = g.E / g.E.sum()
    return g[["trips", "wrmse", "bias", "sse_share"]].round(4)


def main():
    df = load("train")
    P = e1.predict_all(df, None)
    cal = _CAL
    for f in FOLDS[:3]:
        _, val = split(df, f)
        val = val.assign(daytype=cal.daytype.reindex(val.trip_date).to_numpy(),
                         block_len=cal.block_len.reindex(val.trip_date).to_numpy(),
                         block_pos=cal.block_pos.reindex(val.trip_date).to_numpy(),
                         early=(val.trip_date - pd.Timestamp(f.cutoff)).dt.days < 46)
        print(f"\n=== {f.name} B3_h56 by daytype x direction (all rows)")
        print(err_table(val, P[f.name], ["daytype", "direction"]))
        print(f"--- {f.name} early window only, by daytype")
        print(err_table(val[val.early], P[f.name][val.early.to_numpy()], ["daytype"]))
        lb = val.block_len >= 3
        if lb.any():
            print(f"--- {f.name} long-block days: date, block_len, block_pos, direction")
            print(err_table(val[lb], P[f.name][lb.to_numpy()], ["trip_date", "block_len", "block_pos", "direction"]).to_string())

    print("\n=== Calendar Mar-Apr 2026 (non-normal days) and long blocks in history")
    c = cal.loc["2026-03-01":"2026-04-15"]
    print(c[c.daytype != "normal"][["nonwork", "block_len", "block_pos", "daytype"]].to_string())
    hist_blocks = cal[(cal.block_len >= 3) & (cal.block_pos == 0)].loc["2024-01-01":"2026-02-28"]
    print(hist_blocks[["block_len"]].to_string())
    test = load("test")
    tt = test.assign(w=1 / test.n_segments, daytype=cal.daytype.reindex(test.trip_date).to_numpy(),
                     pub=test.trip_date < "2026-04-16")
    print("\n=== test trip weight share by daytype (public window / private window)")
    print(tt.groupby(["pub", "daytype"]).w.sum().groupby(level=0).transform(lambda s: s / s.sum()).round(3).unstack(0))

    print("\n=== Extra trains (71-74, 735/736)")
    ex = df[df.train_n.isin([71, 72, 73, 74, 735, 736])]
    d = ex.groupby("trip_date").train_n.apply(lambda s: sorted(set(s))).rename("extras")
    print(f"{len(d)} dates; daytypes:", cal.daytype.reindex(d.index).value_counts().to_dict())
    print(d.to_frame().assign(daytype=cal.daytype.reindex(d.index).to_numpy()).to_string())
    t = _trip_table(df)
    fd = _factor(t, ["train_n", "dow"], "r", 5)
    t = t.merge(fd, on=["train_n", "dow"])
    t["r2"] = t.r / t.f
    t["extra_day"] = t.trip_date.isin(d.index)
    reg = t[t.train_n.isin([709, 710, 731, 732, 733, 734])]
    print("\n--- regular trains: dow-adjusted ratio r2 by (extra_day, daytype==normal)")
    print(reg.assign(normal=reg.daytype == "normal").groupby(["train_n", "normal", "extra_day"]).r2.agg(["count", "mean"]).round(3).unstack("extra_day").to_string())


if __name__ == "__main__":
    main()
