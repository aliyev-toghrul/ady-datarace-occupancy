"""TASK-004 feature engine v2 (reports/v4_t004.md §1).

Same leakage contract as baselines: a row's features come from its own columns, `hist`
(strictly before cutoff) and calendar v2. Rows are only merged against hist tables (D2).
Categoricals use fixed category lists so codes never depend on which rows are present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.baselines import _CAL, _decay, _factor, _hier, _lookup, _row_cal, _trip_table, b3_level_profile
from ady.gbm import DAYTYPES, DIRECTIONS, build_features
from ady.validation import TEST_TRAINS
from ady.young import young_daily

H17B = {"half_life": 56, "young_ml": 0, "young_mf": 1}
STATION_CATS = range(1000)
N_ORDER = 32  # upper bound on segment_order for the order x direction cross
SEG_FINE = ["train_n", "from_station_id", "to_station_id"]
SEG_COARSE = ["direction", "from_station_id", "to_station_id"]
PEAK = 0.85


def _cat(codes: np.ndarray, n: int) -> pd.Categorical:
    return pd.Categorical(codes, categories=range(n))


def _segment_features(X, hist, rows, t, cutoff):
    h = hist.merge(t[["trip_id", "tmean"]], on="trip_id")
    prof = (h.occupancy / h.tmean).to_numpy()
    h = h.assign(prof=prof, prof2=prof ** 2, nonwork=_CAL.nonwork.reindex(h.trip_date).to_numpy().astype(bool))
    levels = [SEG_COARSE, SEG_FINE]

    def est(d, value):
        w = _decay(d.trip_date, cutoff, 56)
        prior = np.average(d[value], weights=w / d.n_segments)
        return _hier(d, rows, value, w, levels, 10, prior)

    X["seg_occ"] = est(h, "occupancy")
    m1 = est(h, "prof")
    X["seg_prof"] = m1
    X["seg_prof_sd"] = np.sqrt(np.clip(est(h, "prof2") - m1 ** 2, 0, None))
    X["seg_prof_wd"] = est(h[~h.nonwork], "prof")
    X["seg_prof_we"] = est(h[h.nonwork], "prof")
    n = h.groupby(SEG_FINE).size().rename("n").reset_index()
    X["seg_n_obs"] = rows[SEG_FINE].merge(n, on=SEG_FINE, how="left")["n"].fillna(0).to_numpy().astype(float)


def build_features_v2(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    c = pd.Timestamp(cutoff)
    X = build_features(hist, rows, cutoff).rename(columns={"b3": "b3_h56"}).drop(columns="month")
    X["base"] = b3_level_profile(hist, rows, cutoff, H17B)

    # 1. identity
    X["train_n"] = pd.Categorical(rows.train_n, categories=list(TEST_TRAINS))
    X["from_station_id"] = pd.Categorical(rows.from_station_id, categories=STATION_CATS)
    X["to_station_id"] = pd.Categorical(rows.to_station_id, categories=STATION_CATS)
    X["dep_min"] = rows.departure_time.str.slice(3, 5).astype(float)  # dep_hour comes from v1

    # 2. segment-pair history
    t = _trip_table(hist)
    _segment_features(X, hist, rows, t, cutoff)
    X["is_first_seg"] = (rows.segment_order == 1).astype(float)
    X["is_last_seg"] = (rows.segment_order == rows.n_segments).astype(float)

    # 3. train x calendar history and crosses
    r = _row_cal(rows)
    X["own_dow_ratio"] = _lookup(r, _factor(t, ["train_n", "dow"], "r", 5), ["train_n", "dow"])
    X["dir_daytype_ratio"] = _lookup(r, _factor(t, ["direction", "daytype"], "r", 5), ["direction", "daytype"])
    d = X.direction.cat.codes.to_numpy().astype(int)
    assert (d >= 0).all() and rows.segment_order.max() < N_ORDER
    k = len(DIRECTIONS)
    X["dow_x_dir"] = _cat(r.dow.to_numpy().astype(int) * k + d, 7 * k)
    X["order_x_dir"] = _cat(rows.segment_order.to_numpy().astype(int) * k + d, N_ORDER * k)
    X["daytype_x_dir"] = _cat(X.daytype.cat.codes.to_numpy().astype(int) * k + d, len(DAYTYPES) * k)

    # 4. momentum
    age = (c - t.trip_date).dt.days
    for n in (56, 112):
        X[f"lvl_{n}"] = rows.train_n.map(t[age <= n].groupby("train_n").tmean.mean()).to_numpy(dtype=float)
    X["lvl14_over_56"] = X.lvl_14 / X.lvl_56
    X["lvl28_over_112"] = X.lvl_28 / X.lvl_112
    X["is_young_daily"] = rows.train_n.isin(young_daily(t, hist, cutoff)).to_numpy().astype(float)

    # 5. calendar
    pos, ln = X.block_pos.to_numpy(), X.block_len.to_numpy()
    on = pos >= 0
    X["block_frac"] = np.where(on, pos / np.maximum(ln - 1, 1), -1.0)
    cal = _CAL.reindex(rows.trip_date)
    X["is_exodus"] = (cal.days_to_long.isin([1, 2]).to_numpy() | (pos == 0)).astype(float)
    X["is_return"] = ((on & (pos == ln - 1)) | (cal.days_from_long == 1).to_numpy()).astype(float)
    ang = 2 * np.pi * rows.trip_date.dt.day_of_year.to_numpy() / 365.25
    X["doy_sin"], X["doy_cos"] = np.sin(ang), np.cos(ang)

    # 6. peak signal over the last 112 days (all days, and the row's own work / non-work class)
    p = t[age <= 112].assign(peak=lambda a: (a.tmean > PEAK).astype(float))
    p["nonwork"] = _CAL.nonwork.reindex(p.trip_date).to_numpy().astype(bool)
    X["peak_share"] = rows.train_n.map(p.groupby("train_n").peak.mean()).to_numpy(dtype=float)
    tab = p.groupby(["train_n", "nonwork"]).peak.mean().rename("v").reset_index()
    key = rows[["train_n"]].assign(nonwork=cal.nonwork.to_numpy().astype(bool))
    X["peak_share_class"] = key.merge(tab, on=["train_n", "nonwork"], how="left")["v"].to_numpy()
    return X
