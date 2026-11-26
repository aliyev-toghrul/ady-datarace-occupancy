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
from ady.holiday import daytypes
from ady.young import ROBUST, YOUNG_DAYS, young_daily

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


EXTRA_TRAINS = (71, 72, 73, 74, 735, 736)  # train-only extra services (H5)
REDUCED_709 = ("2025-04-01", "2025-11-30")  # organizer note: smaller domestic trainsets Apr-Nov 2025


def b3_level_profile(hist, rows, cutoff, cfg):
    """Trip level (recency, de-seasonalised) x dow x direction-daytype factor x segment profile."""
    mf, hl = cfg.get("mf", 5), cfg.get("half_life")
    if cfg.get("drop_reduced_709"):  # general regime rule from the organizer note, not a test fix
        bad = hist.train_n.isin([709, 710]) & hist.trip_date.between(*REDUCED_709)
        hist = hist[~bad]
    t = _trip_table(hist)
    scheme, pool = cfg.get("hol_scheme", "base"), cfg.get("hol_pool", False)
    if scheme != "base":  # H15a: finer holiday labels from the calendar only
        t["daytype"] = daytypes(scheme).reindex(t.trip_date).to_numpy()
    if fd_hl := cfg.get("fd_half_life"):  # TASK-014 M3b: recency-decayed train x dow factor
        w = _decay(t.trip_date, cutoff, fd_hl)
        g = t.assign(_w=w, _wr=w * t.r).groupby(["train_n", "dow"])[["_wr", "_w"]].sum().reset_index()
        fd = g.assign(f=(g._wr + mf) / (g._w + mf))[["train_n", "dow", "f"]]
    else:
        fd = _factor(t, ["train_n", "dow"], "r", mf)
    t = t.merge(fd, on=["train_n", "dow"], how="left")
    t["r2"] = t.r / t.f
    if cfg.get("holiday", True):
        if pool:  # H15b: direction factor shrunk toward the pooled daytype factor (not toward 1)
            fp = _factor(t, ["daytype"], "r2", mf).rename(columns={"f": "fp"})
            g = t.groupby(["direction", "daytype"]).r2.agg(["sum", "count"]).reset_index().merge(fp, on="daytype")
            fh = g.assign(f=(g["sum"] + mf * g.fp) / (g["count"] + mf))[["direction", "daytype", "f"]]
        elif cfg.get("hol_daily"):  # H16: holiday factors from the daily-service era only
            fh = _factor(t[t.trip_date >= DAILY_START], ["direction", "daytype"], "r2", mf)
        else:
            fh = _factor(t, ["direction", "daytype"], "r2", mf)
        t = t.drop(columns="f").merge(fh, on=["direction", "daytype"], how="left")
        t = t.assign(f=lambda d: d.f.fillna(1.0) * d.r / d.r2)
    t["level"] = t.tmean / t.f  # tmean / (fd * fh)
    wt = _decay(t.trip_date, cutoff, hl)
    if not cfg.get("extra_level", True):  # H5: drop regular trips on normal days with an extra service
        xd = set(hist.trip_date[hist.train_n.isin(EXTRA_TRAINS)])
        wt = np.where(t.trip_date.isin(xd) & (t.daytype == "normal"), 0.0, wt)
    t["_w"], t["_wl"] = wt, wt * t.level
    lv = t.groupby("train_n")[["_wl", "_w"]].sum()
    glob = t._wl.sum() / t._w.sum()
    m, ml = cfg.get("m", 10), cfg.get("m_level", 10)
    lvl = ((lv._wl + ml * glob) / (lv._w + ml)).rename("L").reset_index()
    fd_row = fd
    yml, ymf = cfg.get("young_ml"), cfg.get("young_mf")
    if yml is not None or ymf is not None:  # H17: own level / own dow factor for young daily trains only
        yg = young_daily(t, hist, cutoff, cfg.get("young_days", YOUNG_DAYS))
        ty = t[t.train_n.isin(yg)]
        lev = ty.level.to_numpy()
        if ymf is not None:  # swap B3's fd for the young fd inside the level; fh and glob stay on B3's fd
            k = ["train_n", "dow"]
            fdy = _factor(ty, k, "r", ymf)
            j = ty[k].merge(fd.rename(columns={"f": "f0"}), on=k, how="left").merge(
                fdy.rename(columns={"f": "f1"}), on=k, how="left")
            lev = lev * j.f0.to_numpy() / j.f1.to_numpy()
            fd_row = pd.concat([fd[~fd.train_n.isin(yg)], fdy], ignore_index=True)
        w = ty._w.to_numpy()
        g = pd.DataFrame({"train_n": ty.train_n.to_numpy(), "_w": w, "_wl": w * lev}).groupby("train_n").sum()
        mly = ml if yml is None else yml
        Ly = (g._wl + mly * glob) / (g._w + mly)
        if loc := cfg.get("young_loc"):  # TASK-009 C1: robust location of the same de-seasonalised trip levels
            assert mly == 0, "young_loc is defined for the unshrunk young level"
            trn = ty.train_n.to_numpy()
            Ly = pd.Series({k: ROBUST[loc](lev[trn == k], w[trn == k]) for k in Ly.index}, dtype=float)
        lvl = lvl.set_index("train_n")
        lvl.loc[Ly.index, "L"] = Ly
        lvl = lvl.reset_index()

    # segment profile: occupancy / trip mean
    h = hist.merge(t[["trip_id", "tmean"]], on="trip_id")
    h = h.assign(prof=h.occupancy / h.tmean)
    prof = _hier(h, rows, "prof", _decay(h.trip_date, cutoff, hl), SEG_KEYS, m, 1.0)

    r = _row_cal(rows)
    if scheme != "base":
        r["daytype"] = daytypes(scheme).reindex(r.trip_date).to_numpy()
    L = r[["train_n"]].merge(lvl, on="train_n", how="left")["L"].fillna(glob).to_numpy()
    f = _lookup(r, fd_row, ["train_n", "dow"])
    if cfg.get("holiday", True):
        if pool:  # unseen (direction, daytype): pooled daytype factor
            j = r[["direction", "daytype"]].merge(fh, on=["direction", "daytype"], how="left")
            jp = r[["daytype"]].merge(fp, on="daytype", how="left")
            f = f * j["f"].fillna(jp["fp"]).fillna(1.0).to_numpy()
        else:
            f = f * _lookup(r, fh, ["direction", "daytype"])
    if season := cfg.get("season709"):  # TASK-009 C2: route month-of-year season on the level
        from ady.season import GQ_TRAINS, ROUTE_TRAINS, season_factor  # season imports this module

        assert season in ("route", "route+gq"), season
        L = L * season_factor(hist, rows, cutoff, ROUTE_TRAINS, hl)
        if season == "route+gq":
            L = L * season_factor(hist, rows, cutoff, GQ_TRAINS, hl)
    if cfg.get("return_parts"):  # row-local trip level and segment profile; level * prof == prediction
        return L * f, prof
    return L * f * prof


MODELS = {"B0": b0_global, "B1": b1_hier, "B2": b2_recency_dow, "B3": b3_level_profile}


def _month_index(t: pd.DataFrame, m: float) -> pd.Series:
    """Calendar-month demand index from daily-era trips, pooled over trains, shrunk toward 1."""
    d = t[t.trip_date >= DAILY_START].copy()
    d["rel"] = d["level"] / d.groupby("train_n")["level"].transform("mean")
    g = d.groupby(d.trip_date.dt.month).rel.agg(["sum", "count"])
    s = (g["sum"] + m) / (g["count"] + m)
    return s.reindex(range(1, 13), fill_value=1.0)


def b4_coldstart(hist, rows, cutoff, cfg):
    """B3 with a horizon-dependent level: L(h) = L_long + exp(-h/tau) * (L_short - L_long).

    Short-window level reacts to recent changes (new routes, regime shifts); the long level is
    what the forecast reverts to as the horizon grows. h = days from cutoff to the row's own date.
    """
    mf, m = cfg.get("mf", 5), cfg.get("m", 10)
    ml, hs, hl, tau = cfg.get("m_level", 2), cfg.get("hl_short", 14), cfg.get("hl_long", 112), cfg.get("tau", 45)
    t = _trip_table(hist)
    fd = _factor(t, ["train_n", "dow"], "r", mf)
    t = t.merge(fd, on=["train_n", "dow"], how="left").rename(columns={"f": "fd"})
    t["r2"] = t.r / t.fd
    use_hol = cfg.get("holiday", True)
    if use_hol:
        fh = _factor(t, ["direction", "daytype"], "r2", mf)
        t = t.merge(fh, on=["direction", "daytype"], how="left").rename(columns={"f": "fh"})
    else:
        t["fh"] = 1.0
    t["level"] = t.tmean / (t.fd * t.fh)
    S = _month_index(t, cfg.get("ms", 20)) if cfg.get("season") else pd.Series(1.0, index=range(1, 13))
    t["level"] = t.level / S.reindex(t.trip_date.dt.month).to_numpy()

    glob = np.average(t.level, weights=_decay(t.trip_date, cutoff, hl))

    def lv(half_life):
        w = _decay(t.trip_date, cutoff, half_life)
        g = t.assign(_w=w, _wl=w * t.level).groupby("train_n")[["_wl", "_w"]].sum()
        return ((g._wl + ml * glob) / (g._w + ml))

    tab = pd.DataFrame({"Ls": lv(hs), "Ll": lv(hl)}).reset_index()
    r = _row_cal(rows)
    j = r[["train_n"]].merge(tab, on="train_n", how="left")
    Ls, Ll = j.Ls.fillna(glob).to_numpy(), j.Ll.fillna(glob).to_numpy()
    h = (r.trip_date - pd.Timestamp(cutoff)).dt.days.to_numpy()
    beta = np.exp(-h / tau) if tau else 0.0
    L = Ll + beta * (Ls - Ll)

    hh = hist.merge(t[["trip_id", "tmean"]], on="trip_id")
    hh = hh.assign(prof=hh.occupancy / hh.tmean)
    prof = _hier(hh, rows, "prof", _decay(hh.trip_date, cutoff, cfg.get("hl_prof", 56)), SEG_KEYS, m, 1.0)
    f = _lookup(r, fd, ["train_n", "dow"])
    if use_hol:
        f = f * _lookup(r, fh, ["direction", "daytype"])
    return L * f * prof * S.reindex(r.trip_date.dt.month).to_numpy()


MODELS["B4"] = b4_coldstart
