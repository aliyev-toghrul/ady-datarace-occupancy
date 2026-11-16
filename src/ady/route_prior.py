"""Phase 3, experiment 1: route-aware level prior (B5, hypothesis H9).

B5 is B3 (level x day-of-week x daytype x segment profile) with one change: how the per-train
level L is estimated. B3 shrinks every train toward the network mean (glob):

    L_train = (sum_w level + m_level * glob) / (W + m_level)         W = sum of recency weights

B5 can instead use a two-level hierarchy, train -> route -> network:

    L_route = shrink(route mean  -> glob,    strength m_route)
    L_train = shrink(train mean  -> L_route, strength m_level)

and the strength can be fixed (same (S + m*P) / (W + m) form as B3) or estimated from history by
empirical Bayes (method of moments), where the shrink factor of a group is

    B = v / (v + tau2),   v = sigma2 / n_eff,   n_eff = (sum w)^2 / sum w^2  (Kish)

sigma2 = within-group variance of de-seasonalised trip levels, tau2 = variance of true group
means around their parent. A group with little or noisy history (large v) is pulled harder.

Leakage contract (D2): every quantity comes from `hist` (rows strictly before cutoff) and the
official calendar. `rows` are only merged on their own train_n / route / date / stations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady.baselines import SEG_KEYS, _decay, _factor, _hier, _lookup, _row_cal, _trip_table

TAU2_FLOOR = 1e-4  # keeps B well-defined when the moment estimate of tau2 is <= 0


def _trip_levels(hist: pd.DataFrame, mf: float, holiday: bool):
    """De-seasonalised trip levels exactly as in B3 (same factors, same order of operations)."""
    t = _trip_table(hist)
    fd = _factor(t, ["train_n", "dow"], "r", mf)
    t = t.merge(fd, on=["train_n", "dow"], how="left")
    t["r2"] = t.r / t.f
    fh = None
    if holiday:
        fh = _factor(t, ["direction", "daytype"], "r2", mf)
        t = t.drop(columns="f").merge(fh, on=["direction", "daytype"], how="left").assign(f=lambda d: d.f * d.r / d.r2)
    t["level"] = t.tmean / t.f
    return t, fd, fh


def _group_stats(t: pd.DataFrame, key: str) -> pd.DataFrame:
    g = t.assign(_wl=t._w * t.level, _w2=t._w ** 2).groupby(key)[["_wl", "_w", "_w2"]].sum()
    g["mean"] = g._wl / g._w
    dev = t.level - t[key].map(g["mean"])
    g["var"] = (t._w * dev ** 2).groupby(t[key]).sum() / g._w
    g["n_eff"] = g._w ** 2 / g._w2
    return g


def _shrink(g: pd.DataFrame, prior: pd.Series | float, m, sigma2_local: bool = False) -> pd.DataFrame:
    """Return g with columns prior, B (weight on the prior) and L (shrunk level)."""
    g = g.copy()
    g["prior"] = prior
    if m == "eb":
        pooled = float((g._w * g["var"]).sum() / g._w.sum())
        # local variance, itself shrunk toward the pooled one (10 pseudo-trips) so 1-2 trip groups stay sane
        s2 = (g.n_eff * g["var"] + 10 * pooled) / (g.n_eff + 10) if sigma2_local else pooled
        v = s2 / g.n_eff
        tau2 = max(float(((g["mean"] - g.prior) ** 2 - v).mean()), TAU2_FLOOR)
        g["B"] = v / (v + tau2)
        g["L"] = (1 - g.B) * g["mean"] + g.B * g.prior
        g.attrs["tau2"] = tau2
    else:
        g["B"] = m / (g._w + m)
        g["L"] = (g._wl + m * g.prior) / (g._w + m)  # identical arithmetic to B3
    return g


def level_table(hist: pd.DataFrame, cutoff: str, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame | None, float]:
    """Per-train level table (W, n_eff, mean, prior, B, L) plus the route table, from history only."""
    t, _, _ = _trip_levels(hist, cfg.get("mf", 5), cfg.get("holiday", True))
    t["_w"] = _decay(t.trip_date, cutoff, cfg.get("half_life", 56))
    glob = (t._w * t.level).sum() / t._w.sum()
    local = cfg.get("sigma2_local", False)
    tr = _group_stats(t, "train_n")
    if cfg.get("prior", "global") == "route":
        t["route"] = t.train_n.map(hist.groupby("train_n").route.first())
        ro = _shrink(_group_stats(t, "route"), glob, cfg.get("m_route", 10), local)
        tr_route = t.groupby("train_n").route.first()
        tr = _shrink(tr, tr_route.map(ro.L), cfg.get("m_level", 10), local)
        tr["route"] = tr_route
        return tr, ro, glob
    return _shrink(tr, glob, cfg.get("m_level", 10), local), None, glob


def b5_route_prior(hist, rows, cutoff, cfg):
    """B3 with a configurable level prior. cfg: prior ('global'|'route'), m_level, m_route (number or 'eb')."""
    mf, hl, m = cfg.get("mf", 5), cfg.get("half_life", 56), cfg.get("m", 10)
    holiday = cfg.get("holiday", True)
    t, fd, fh = _trip_levels(hist, mf, holiday)
    tr, ro, glob = level_table(hist, cutoff, cfg)

    r = _row_cal(rows)
    L = r[["train_n"]].merge(tr.L.rename("L").reset_index(), on="train_n", how="left")["L"]
    if ro is not None:  # unseen train on a known route -> its route level
        L = L.fillna(r[["route"]].merge(ro.L.rename("LR").reset_index(), on="route", how="left")["LR"])
    L = L.fillna(glob).to_numpy()

    h = hist.merge(t[["trip_id", "tmean"]], on="trip_id")
    h = h.assign(prof=h.occupancy / h.tmean)
    prof = _hier(h, rows, "prof", _decay(h.trip_date, cutoff, hl), SEG_KEYS, m, 1.0)
    f = _lookup(r, fd, ["train_n", "dow"])
    if holiday:
        f = f * _lookup(r, fh, ["direction", "daytype"])
    return L * f * prof
