"""TASK-020: Ramadan factor on the Qəbələ trains and school-break handling (reports/v6_t020.md §1).

The dates are a fixed calendar. Factors come from hist (< cutoff) only; a row's prediction depends on its own
columns and hist (D2). champion modules are reused, not changed: the history of the Qəbələ trains is divided by
the factor on Ramadan days, the champion is run on it, and Ramadan rows are multiplied back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ady import count_ens as E
from ady import joint_glm as J
from ady.baselines import DAILY_START, REDUCED_709, _decay, _factor, _trip_table, b3_level_profile
from ady.combine_v5 import C2A
from ady.direct_horizon import ar_pull, m3a
from ady.features_v2 import H17B
from ady.young import YOUNG_DAYS, young_daily

# first and last fasting day of each year (TASK-020; each ends the day before calendar.RELIGIOUS' Eid al-Fitr)
RAMADAN = (("2024-03-11", "2024-04-09"), ("2025-03-01", "2025-03-29"), ("2026-02-18", "2026-03-19"))
WINTER_BREAK = ("01-27", "01-31")
BREAK_WEIGHT = 0.25
GROUPS = {"709/710": (709, 710), "27/28": (27, 28)}
M_QEB, M_OWN = 10, 15
CONFIGS = ("RM1_ram_709", "RM2_ram_qebele", "RM3_ram_plus_s709", "RM4_ram_full_q1")
REF = "Q1_poisson_gated"


def is_ramadan(dates) -> np.ndarray:
    d = pd.DatetimeIndex(dates)
    out = np.zeros(len(d), bool)
    for a, b in RAMADAN:
        out |= np.asarray((d >= a) & (d <= b))
    return out


def is_winter_break(dates) -> np.ndarray:
    md = pd.DatetimeIndex(dates).strftime("%m-%d")
    return np.asarray((md >= WINTER_BREAK[0]) & (md <= WINTER_BREAK[1]))


def _ratio(t: pd.DataFrame) -> tuple[float, int, list[int]]:
    """Per year: mean trip occupancy in Ramadan / outside it in January-April; years weighted by Ramadan trips.

    Reduced-trainset months of 709/710 never enter the denominator. Returns (ratio, Ramadan trips used, years)."""
    ram = is_ramadan(t.trip_date)
    reduced = (t.train_n.isin((709, 710)) & t.trip_date.between(*REDUCED_709)).to_numpy()
    base = ~ram & (t.trip_date.dt.month <= 4).to_numpy() & ~reduced
    num, n, years = 0.0, 0, []
    for y in sorted(set(t.trip_date.dt.year[ram])):
        iy = (t.trip_date.dt.year == y).to_numpy()
        a, b = t.tmean.to_numpy()[ram & iy], t.tmean.to_numpy()[base & iy]
        if len(a) and len(b):
            num += len(a) * a.mean() / b.mean()
            n += len(a)
            years.append(int(y))
    return (num / n if n else 1.0), n, years


def estimate_ramadan_factors(hist: pd.DataFrame, cutoff: str) -> dict:
    """{group: factor} plus the counts. 709/710 shrunk toward 1 (m = 10), 27/28 toward 709/710's (m = 15)."""
    h = hist[hist.trip_date < pd.Timestamp(cutoff)]
    info = {}
    r, n, years = _ratio(_trip_table(h[h.train_n.isin(GROUPS["709/710"])]))
    qeb = (n * r + M_QEB) / (n + M_QEB)
    info["709/710"] = {"factor": qeb, "raw": r, "trips": n, "years": years}
    own = h[h.train_n.isin(GROUPS["27/28"])]
    r2, n2, y2 = _ratio(_trip_table(own)) if len(own) else (1.0, 0, [])
    info["27/28"] = {"factor": (n2 * r2 + M_OWN * qeb) / (n2 + M_OWN), "raw": r2, "trips": n2, "years": y2}
    return info


def row_factor(rows: pd.DataFrame, factors: dict) -> np.ndarray:
    out = np.ones(len(rows))
    ram = is_ramadan(rows.trip_date)
    for g, trains in GROUPS.items():
        out[ram & rows.train_n.isin(trains).to_numpy()] = factors[g]["factor"]
    return out


def deramadanize(hist: pd.DataFrame, factors: dict) -> pd.DataFrame:
    return hist.assign(occupancy=hist.occupancy.to_numpy() / row_factor(hist, factors))


def young_levels(hist: pd.DataFrame, cutoff: str, cfg: dict, break_weight: float):
    """H17's own level of young 27/28 (young_ml = 0): recency-weighted mean of tmean / (young dow x holiday factor),
    with break-day trips weighted by break_weight. Returns (Series by train, young dow table, holiday table)."""
    t = _trip_table(hist)
    mf = cfg.get("mf", 5)
    fd = _factor(t, ["train_n", "dow"], "r", mf)
    t = t.merge(fd, on=["train_n", "dow"], how="left")
    t["r2"] = t.r / t.f
    fh = _factor(t, ["direction", "daytype"], "r2", mf).rename(columns={"f": "fh"})
    yg = young_daily(t, hist, cutoff, cfg.get("young_days", YOUNG_DAYS))
    ty = t[t.train_n.isin(yg) & t.train_n.isin(GROUPS["27/28"])]
    if not len(ty):
        return pd.Series(dtype=float), None, fh
    fdy = _factor(ty, ["train_n", "dow"], "r", cfg["young_mf"]).rename(columns={"f": "fdy"})
    ty = ty.merge(fdy, on=["train_n", "dow"], how="left").merge(fh, on=["direction", "daytype"], how="left")
    w = _decay(ty.trip_date, cutoff, cfg["half_life"]) * np.where(is_winter_break(ty.trip_date), break_weight, 1.0)
    g = ty.assign(w=w, wl=w * ty.tmean / (ty.fdy * ty.fh)).groupby("train_n")[["wl", "w"]].sum()
    return g.wl / g.w, fdy, fh


def winter_ratio(hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str, cfg: dict) -> np.ndarray:
    """Row multiplier for young 27/28: the level with break days at BREAK_WEIGHT over the level as is."""
    old = young_levels(hist, cutoff, cfg, 1.0)[0]
    new = young_levels(hist, cutoff, cfg, BREAK_WEIGHT)[0]
    return rows.train_n.map(new / old).fillna(1.0).to_numpy(float)


def adjusted(hist, rows, cutoff, factors, cfg=H17B, pull=True, winter=False) -> np.ndarray:
    """Champion `cfg` on the de-Ramadanized history (pull on that scale), Ramadan rows multiplied back."""
    h2 = deramadanize(hist, factors)
    base = np.clip(b3_level_profile(h2, rows, cutoff, cfg), 0, None)
    if winter:
        base = base * winter_ratio(h2, rows, cutoff, cfg)
    if pull:
        base = np.clip(ar_pull(h2, rows, cutoff, base), 0, None)
    return base * row_factor(rows, factors)


class RamadanPoisson(J.PoissonLGBM):
    """P2 plus the calendar flag."""

    def _features(self, rows, test_time):
        X = super()._features(rows, test_time)
        X["is_ramadan"] = is_ramadan(rows.trip_date).astype(float)
        return X


class Models:
    """The two core models of one scenario; none when the mature-daily gate is empty."""

    def fit(self, hist: pd.DataFrame, cutoff: str, rounds: int = E.ROUNDS):
        C = pd.Timestamp(cutoff)
        self.gate, self.fitted, self.best_iter = E.mature_daily(hist, cutoff), {}, {}
        self.factors = estimate_ramadan_factors(hist, cutoff)
        if not self.gate:
            return self
        lvl, seg = J._levels(hist, cutoff)
        h = J.training_rows(hist, cutoff)
        y = h.occupancy.to_numpy()
        w = _decay(h.trip_date, cutoff, J.P2_HL) / h.n_segments.to_numpy()
        inner = (h.trip_date >= C - pd.Timedelta(days=J.INNER_DAYS)).to_numpy()
        if inner.sum() < 100 or (~inner).sum() < 500:
            inner = None
        for key, cls in (("q1", J.PoissonLGBM), ("ram", RamadanPoisson)):
            base = cls()
            base.lvl, base.seg = lvl, seg
            X = base._features(h, test_time=False)
            got = [E._lgb_seed(J.P2_PARAMS, X, y, w, inner, s, rounds) for s in J.SEEDS]
            self.fitted[key] = (base, [m for m, _ in got])
            self.best_iter[key] = [n for _, n in got]
        return self

    def core(self, key: str, rows: pd.DataFrame) -> np.ndarray:
        base, boosters = self.fitted[key]
        X = base._features(rows, test_time=True)
        return np.clip(np.mean([m.predict(X, num_threads=2) for m in boosters], axis=0), 0, None)

    def predict(self, hist: pd.DataFrame, rows: pd.DataFrame, cutoff: str) -> dict[str, np.ndarray]:
        f = self.factors
        anchor = m3a(hist, rows, cutoff)
        out = {n: anchor.copy() for n in (REF, *CONFIGS)}
        q = rows.train_n.isin(GROUPS["709/710"]).to_numpy()
        g = rows.train_n.isin(GROUPS["27/28"]).to_numpy()
        a_plain = adjusted(hist, rows, cutoff, f, pull=False)
        a_pull = adjusted(hist, rows, cutoff, f)
        a_s709 = adjusted(hist, rows, cutoff, f, cfg=C2A)
        a_break = adjusted(hist, rows, cutoff, f, winter=True)
        out["RM1_ram_709"][q] = a_plain[q]
        for n in ("RM2_ram_qebele", "RM3_ram_plus_s709", "RM4_ram_full_q1"):
            out[n][q | g] = a_pull[q | g]
        out["RM3_ram_plus_s709"][q] = a_s709[q]
        out["RM4_ram_full_q1"][g] = a_break[g]
        core = rows.train_n.isin(self.gate).to_numpy()
        if core.any():
            q1 = self.core("q1", rows[core])
            for n in (REF, "RM1_ram_709", "RM2_ram_qebele", "RM3_ram_plus_s709"):
                out[n][core] = q1
            out["RM4_ram_full_q1"][core] = self.core("ram", rows[core])
        return out
