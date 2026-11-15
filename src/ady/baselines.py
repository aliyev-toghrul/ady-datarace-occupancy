"""Baselines B0-B3. Every predictor is f(history, rows, cutoff, cfg) -> np.ndarray.

Leakage contract: features for a row come from (a) that row's own columns, (b) `hist`
(strictly before cutoff), (c) the official calendar. No aggregation over `rows` is ever
used to build a feature (organizer clarification D2): `rows` are only merged against
tables computed from `hist`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.calendar import calendar_table

DAILY_START = "2024-06-14"
SEG_KEYS = [["direction"], ["direction", "from_station_id", "to_station_id"],
            ["train_n", "from_station_id", "to_station_id"]]
_CAL = calendar_table()


def _decay(dates: pd.Series, cutoff: str, half_life: float | None) -> np.ndarray:
    if not half_life:
        return np.ones(len(dates))
    age = (pd.Timestamp(cutoff) - dates).dt.days.to_numpy()
    return 0.5 ** (age / half_life)


def _hier(hist: pd.DataFrame, rows: pd.DataFrame, value: str, w: np.ndarray,
          levels: list[list[str]], m: float, prior: float) -> np.ndarray:
    """Coarse-to-fine shrunk weighted means: est = (S + m*parent) / (W + m)."""
    h = hist.assign(_w=w, _wv=w * hist[value].to_numpy())
    pred = np.full(len(rows), prior, dtype=float)
    for keys in levels:
        agg = h.groupby(keys)[["_wv", "_w"]].sum().reset_index()
        j = rows[keys].merge(agg, on=keys, how="left")
        S, W = j["_wv"].fillna(0).to_numpy(), j["_w"].fillna(0).to_numpy()
        pred = (S + m * pred) / (W + m)
    return pred


def b0_global(hist, rows, cutoff, cfg):
    return np.full(len(rows), np.average(hist.occupancy, weights=1 / hist.n_segments))


def b1_hier(hist, rows, cutoff, cfg):
    if cfg.get("daily_only"):
        hist = hist[hist.trip_date >= DAILY_START]
    prior = np.average(hist.occupancy, weights=1 / hist.n_segments)
    return _hier(hist, rows, "occupancy", np.ones(len(hist)), SEG_KEYS, cfg.get("m", 10), prior)


def _trip_table(hist: pd.DataFrame) -> pd.DataFrame:
    t = hist.groupby("trip_id").agg(train_n=("train_n", "first"), direction=("direction", "first"),
                                    trip_date=("trip_date", "first"), tmean=("occupancy", "mean")).reset_index()
    t["dow"] = t.trip_date.dt.day_of_week
    t["month"] = t.trip_date.dt.to_period("M")
    t["daytype"] = _CAL.daytype.reindex(t.trip_date).to_numpy()
    mm = t.groupby(["train_n", "month"]).tmean.transform("mean")
    t["r"] = t.tmean / mm
    return t[t.tmean > 0]


def _factor(t: pd.DataFrame, keys: list[str], col: str, m: float) -> pd.DataFrame:
    g = t.groupby(keys)[col].agg(["sum", "count"]).reset_index()
    g["f"] = (g["sum"] + m) / (g["count"] + m)  # shrink toward 1
    return g[keys + ["f"]]


def _lookup(rows: pd.DataFrame, tab: pd.DataFrame, keys: list[str]) -> np.ndarray:
    return rows[keys].merge(tab, on=keys, how="left")["f"].fillna(1.0).to_numpy()


def _row_cal(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.assign(dow=rows.trip_date.dt.day_of_week,
                       daytype=_CAL.daytype.reindex(rows.trip_date).to_numpy())


def b2_recency_dow(hist, rows, cutoff, cfg):
    """Recency-weighted hierarchical segment means x per-train day-of-week factor."""
    w = _decay(hist.trip_date, cutoff, cfg.get("half_life"))
    prior = np.average(hist.occupancy, weights=w / hist.n_segments)
    base = _hier(hist, rows, "occupancy", w, SEG_KEYS, cfg.get("m", 10), prior)
    if not cfg.get("dow", True):
        return base
    t = _trip_table(hist[hist.trip_date >= DAILY_START])
    fd = _factor(t, ["train_n", "dow"], "r", cfg.get("mf", 5))
    return base * _lookup(_row_cal(rows), fd, ["train_n", "dow"])


REDUCED_709 = ("2025-04-01", "2025-11-30")  # organizer note: smaller domestic trainsets Apr-Nov 2025


def b3_level_profile(hist, rows, cutoff, cfg):
    """Trip level (recency, de-seasonalised) x dow x direction-daytype factor x segment profile."""
    mf, hl = cfg.get("mf", 5), cfg.get("half_life")
    if cfg.get("drop_reduced_709"):  # general regime rule from the organizer note, not a test fix
        bad = hist.train_n.isin([709, 710]) & hist.trip_date.between(*REDUCED_709)
        hist = hist[~bad]
    t = _trip_table(hist)
    fd = _factor(t, ["train_n", "dow"], "r", mf)
    t = t.merge(fd, on=["train_n", "dow"], how="left")
    t["r2"] = t.r / t.f
    if cfg.get("holiday", True):
        fh = _factor(t, ["direction", "daytype"], "r2", mf)
        t = t.drop(columns="f").merge(fh, on=["direction", "daytype"], how="left").assign(f=lambda d: d.f * d.r / d.r2)
    t["level"] = t.tmean / t.f  # tmean / (fd * fh)
    wt = _decay(t.trip_date, cutoff, hl)
    t["_w"], t["_wl"] = wt, wt * t.level
    lv = t.groupby("train_n")[["_wl", "_w"]].sum()
    glob = t._wl.sum() / t._w.sum()
    m, ml = cfg.get("m", 10), cfg.get("m_level", 10)
    lvl = ((lv._wl + ml * glob) / (lv._w + ml)).rename("L").reset_index()

    # segment profile: occupancy / trip mean
    h = hist.merge(t[["trip_id", "tmean"]], on="trip_id")
    h = h.assign(prof=h.occupancy / h.tmean)
    prof = _hier(h, rows, "prof", _decay(h.trip_date, cutoff, hl), SEG_KEYS, m, 1.0)

    r = _row_cal(rows)
    L = r[["train_n"]].merge(lvl, on="train_n", how="left")["L"].fillna(glob).to_numpy()
    f = _lookup(r, fd, ["train_n", "dow"])
    if cfg.get("holiday", True):
        f = f * _lookup(r, fh, ["direction", "daytype"])
    return L * f * prof


MODELS = {"B0": b0_global, "B1": b1_hier, "B2": b2_recency_dow, "B3": b3_level_profile}
