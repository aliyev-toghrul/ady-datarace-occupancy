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
from ady.dow_pool import pooled_dow_factor
from ady.dow_split import split_dow_factor
from ady.regime import in_regime, regime_ratio

TAU2_FLOOR = 1e-4  # keeps B well-defined when the moment estimate of tau2 is <= 0
BT_GRID = (0, 1, 2, 5, 10, 20, 50, 100, 200)


def backtest_m(t: pd.DataFrame, cutoff: str, hl: float, keep: int = 49, horizon: int = 122) -> float:
    """Shrinkage strength calibrated on history only ("predictive" empirical Bayes).

    For monthly inner cutoffs c' with c' + horizon <= cutoff, every train that ran in both windows
    is treated as if it were young: its level is estimated from the trailing `keep` days only,
    shrunk toward the network mean before c' with strength m, and compared with its mean level over
    the next `horizon` days. Returns the m on BT_GRID with the lowest squared error. All rows used are
    strictly before `cutoff`. (Trip levels reuse the as-of-cutoff day-of-week/daytype factors: an
    inner-loop optimism, never a look past the cutoff.)
    """
    C = pd.Timestamp(cutoff)
    cuts = pd.date_range(t.trip_date.min() + pd.Timedelta(days=keep), C - pd.Timedelta(days=horizon), freq="MS")
    cases = []
    for c in cuts:
        before = t[t.trip_date < c]
        w = _decay(before.trip_date, c.strftime("%Y-%m-%d"), hl)
        glob = float((w * before.level).sum() / w.sum())
        win = before[before.trip_date >= c - pd.Timedelta(days=keep)]
        ww = _decay(win.trip_date, c.strftime("%Y-%m-%d"), hl)
        own = win.assign(_w=ww, _wl=ww * win.level).groupby("train_n")[["_wl", "_w"]].sum()
        nwin = win.groupby("train_n").size()
        fut = t[(t.trip_date >= c) & (t.trip_date < c + pd.Timedelta(days=horizon))].groupby("train_n")["level"].agg(["mean", "size"])
        j = own.join(fut, how="inner").join(nwin.rename("n"))
        j = j[(j.n >= 5) & (j["size"] >= 5)]
        cases.append(j.assign(glob=glob))
    if not cases or not len(cases := pd.concat(cases)):
        return 10.0
    err = {m: float((((cases._wl + m * cases.glob) / (cases._w + m) - cases["mean"]) ** 2).sum()) for m in BT_GRID}
    return float(min(err, key=err.get))


def _trip_levels(hist: pd.DataFrame, mf: float, holiday: bool, dow_pool: bool = False, dow_split: bool = False,
                 regime: bool = False):
    """De-seasonalised trip levels exactly as in B3 (same factors, same order of operations).

    dow_pool=True swaps B3's per-train day-of-week factor for the route-pooled one (H12);
    dow_split=True for the direction-preserving weekday/weekend one (H13);
    regime=True puts 709/710 reduced-trainset trips on the normal-regime scale (H11)."""
    t = _trip_table(hist)
    assert not (dow_pool and dow_split), "H12 and H13 are alternatives"
    if dow_split:
        fd = split_dow_factor(t, hist.groupby("train_n").route.first(), mf)
    elif dow_pool:
        fd = pooled_dow_factor(t, hist.groupby("train_n").route.first(), mf)
    else:
        fd = _factor(t, ["train_n", "dow"], "r", mf)
    t = t.merge(fd, on=["train_n", "dow"], how="left")
    t["r2"] = t.r / t.f
    fh = None
    if holiday:
        fh = _factor(t, ["direction", "daytype"], "r2", mf)
        t = t.drop(columns="f").merge(fh, on=["direction", "daytype"], how="left").assign(f=lambda d: d.f * d.r / d.r2)
    t["level"] = t.tmean / t.f
    t["level_raw"] = t.level  # uncorrected scale (H11b keeps the network prior on it)
    if regime:
        rho = regime_ratio(hist)
        t.loc[in_regime(t.train_n, t.trip_date), "level"] /= rho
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
    t, _, _ = _trip_levels(hist, cfg.get("mf", 5), cfg.get("holiday", True), cfg.get("dow_pool", False),
                           cfg.get("dow_split", False), cfg.get("regime", False))
    hl = cfg.get("half_life", 56)
    if "bt" in (cfg.get("m_level"), cfg.get("m_route")):
        mbt = backtest_m(t, cutoff, hl)
        cfg = cfg | {k: mbt for k in ("m_level", "m_route") if cfg.get(k) == "bt"}
    t["_w"] = _decay(t.trip_date, cutoff, hl)
    if cfg.get("regime_glob") == "raw":  # H11b: correct 709/710's own level, not the network prior
        assert cfg.get("regime") and cfg.get("prior", "global") == "global", "H11b is defined for the global prior only"
        glob = (t._w * t.level_raw).sum() / t._w.sum()
    else:
        glob = (t._w * t.level).sum() / t._w.sum()
    local = cfg.get("sigma2_local", False)
    tr = _group_stats(t, "train_n")
    if cfg.get("prior", "global") == "route":
        t["route"] = t.train_n.map(hist.groupby("train_n").route.first())
        ro = _shrink(_group_stats(t, "route"), glob, cfg.get("m_route", 10), local)
        tr_route = t.groupby("train_n").route.first()
        tr = _shrink(tr, tr_route.map(ro.L), cfg.get("m_level", 10), local)
        tr["route"] = tr_route
        tr.attrs["cfg"] = cfg
        return tr, ro, glob
    tr = _shrink(tr, glob, cfg.get("m_level", 10), local)
    tr.attrs["cfg"] = cfg
    return tr, None, glob


def b5_route_prior(hist, rows, cutoff, cfg):
    """B3 with a configurable level prior. cfg: prior ('global'|'route'), m_level, m_route (number or 'eb')."""
    mf, hl, m = cfg.get("mf", 5), cfg.get("half_life", 56), cfg.get("m", 10)
    holiday = cfg.get("holiday", True)
    t, fd, fh = _trip_levels(hist, mf, holiday, cfg.get("dow_pool", False), cfg.get("dow_split", False),
                             cfg.get("regime", False))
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
    if cfg.get("regime", False):  # a predicted 709/710 row dated inside the published window
        f = f * np.where(in_regime(rows.train_n, rows.trip_date), regime_ratio(hist), 1.0)
    return L * f * prof
