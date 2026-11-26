"""TASK-020 tests: dates, as-of factors, composition, D2, poisoning with refit, determinism, champions. No scores."""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ady import count_ens as E
from ady import ramadan as M
from ady.baselines import _CAL, b3_level_profile
from ady.calendar import RELIGIOUS
from ady.combine_v5 import C2A
from ady.data import load
from ady.direct_horizon import ar_pull, m3a
from ady.features_v2 import H17B
from ady.validation import FOLDS, split

ROOT = Path(__file__).resolve().parents[1]
F = {f.name: f for f in FOLDS}
ROUNDS = 30
ALL = (M.REF, *M.CONFIGS)
TEST_CUT = "2026-03-01"


@pytest.fixture(scope="module")
def df():
    return load("train")


def scenario(df, name):
    hist, val = split(df, F[name])
    return hist, val.reset_index(drop=True), F[name].cutoff


@pytest.fixture(scope="module", params=["F1", "F4"])
def fitted(df, request):
    hist, val, c = scenario(df, request.param)
    m = M.Models().fit(hist, c, rounds=ROUNDS)
    return hist, val, c, m, m.predict(hist, val, c)


def test_dates():
    for year, (a, b) in zip((2024, 2025, 2026), M.RAMADAN):
        assert pd.Timestamp(b) + pd.Timedelta(days=1) == pd.Timestamp(f"{year}-{RELIGIOUS[year][0]}")
    d = pd.to_datetime(["2025-02-28", "2025-03-01", "2025-03-29", "2025-03-30", "2026-01-27", "2026-02-01"])
    assert M.is_ramadan(d).tolist() == [False, True, True, False, False, False]
    assert M.is_winter_break(d).tolist() == [False, False, False, False, True, False]


def test_factors_use_only_the_past(df):
    years = {c: M.estimate_ramadan_factors(df, c) for c in ("2025-03-01", "2026-02-01", TEST_CUT)}
    assert years["2025-03-01"]["709/710"]["years"] == [2024] and years["2025-03-01"]["27/28"]["trips"] == 0
    assert years["2026-02-01"]["709/710"]["years"] == [2024, 2025] and years["2026-02-01"]["27/28"]["trips"] == 0
    assert years["2026-02-01"]["27/28"]["factor"] == pytest.approx(years["2026-02-01"]["709/710"]["factor"], abs=1e-12)
    t = years[TEST_CUT]
    assert t["709/710"]["years"] == [2024, 2025, 2026] and t["27/28"]["years"] == [2026] and t["27/28"]["trips"] > 0
    for c, v in years.items():
        bad = df.assign(occupancy=np.where(df.trip_date >= c, 9.0, df.occupancy))
        assert M.estimate_ramadan_factors(bad, c) == v
    empty = M.estimate_ramadan_factors(df, "2024-03-01")
    assert empty["709/710"]["factor"] == 1.0 and empty["27/28"]["factor"] == 1.0


def test_winter_ratio_replicates_h17_young_level(df):
    hist, val, c = scenario(df, "F4")
    old, fdy, fh = M.young_levels(hist, c, H17B, 1.0)
    assert set(old.index) == {27, 28}
    level, _ = b3_level_profile(hist, val, c, H17B | {"return_parts": True})  # level = L x dow x holiday
    r = val.assign(dow=val.trip_date.dt.day_of_week, daytype=_CAL.daytype.reindex(val.trip_date).to_numpy())
    f = r.merge(fdy, on=["train_n", "dow"], how="left").merge(fh, on=["direction", "daytype"], how="left")
    for n in (27, 28):
        i = (val.train_n == n).to_numpy() & f.fdy.notna().to_numpy()
        assert i.any() and np.allclose(level[i] / (f.fdy[i] * f.fh[i].fillna(1.0)), old[n], rtol=0, atol=1e-12)
    ratio = M.winter_ratio(hist, val, c, H17B)
    g = val.train_n.isin((27, 28)).to_numpy()
    assert (ratio[~g] == 1).all() and (ratio[g] != 1).all()


def test_composition(fitted):
    hist, val, c, m, p = fitted
    a = m3a(hist, val, c)
    core = val.train_n.isin(m.gate).to_numpy()
    q = val.train_n.isin((709, 710)).to_numpy()
    g = val.train_n.isin((27, 28)).to_numpy()
    for n in ALL:
        assert np.isfinite(p[n]).all() and (p[n] >= 0).all()
        assert np.array_equal(p[n][~(core | q | g)], a[~(core | q | g)]), n
    for n in (M.REF, "RM1_ram_709"):
        assert np.array_equal(p[n][g], a[g])
    assert np.array_equal(p[M.REF][q], a[q])
    for n in ("RM1_ram_709", "RM2_ram_qebele", "RM3_ram_plus_s709"):
        assert np.array_equal(p[n][core], p[M.REF][core])
    assert not np.array_equal(p["RM4_ram_full_q1"][core], p[M.REF][core])
    assert np.array_equal(p[M.REF], E.CountEnsemble().fit(hist, c, families=("LGBM_poisson",), rounds=ROUNDS)
                          .predict(hist, val, c, names=(M.REF,))[M.REF])
    assert np.array_equal(p["RM3_ram_plus_s709"][q], M.adjusted(hist, val, c, m.factors, cfg=C2A)[q])


def test_neutral_factor_is_the_champion(df):
    hist, val, c = scenario(df, "F4")
    one = {k: {"factor": 1.0} for k in M.GROUPS}
    h17b_pull = np.clip(ar_pull(hist, val, c, np.clip(b3_level_profile(hist, val, c, H17B), 0, None)), 0, None)
    assert np.allclose(M.adjusted(hist, val, c, one), h17b_pull, rtol=0, atol=1e-12)
    g = val.train_n.isin((27, 28)).to_numpy()
    assert np.allclose(h17b_pull[g], m3a(hist, val, c)[g], rtol=0, atol=1e-12)


def test_d2_row_independence(fitted):
    hist, val, c, m, full = fitted
    rng = np.random.default_rng(0)
    idx = {"perm": rng.permutation(len(val)), "half": np.sort(rng.choice(len(val), len(val) // 2, replace=False))}
    ram = M.is_ramadan(val.trip_date)
    for t in (27, 28, 709, 710, 731):
        for flag in (True, False):
            i = np.flatnonzero((val.train_n.to_numpy() == t) & (ram == flag))
            if len(i):
                idx[f"one{t}{flag}"] = i[[0]]
    for key, i in idx.items():
        got = m.predict(hist, val.iloc[i].reset_index(drop=True), c)
        for n in ALL:
            assert np.allclose(got[n], full[n][i], rtol=0, atol=1e-12), (key, n)


def test_label_scramble_poisoning_refit_determinism(df, fitted):
    hist, val, c, _, full = fitted
    bad = df.assign(occupancy=np.where(df.trip_date >= c, 9.0, df.occupancy))
    again = M.Models().fit(bad, c, rounds=ROUNDS)  # unsplit poisoned frame, second fit
    h2, v2, _ = scenario(bad, "F1" if c == F["F1"].cutoff else "F4")
    got = again.predict(h2, v2, c)
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    got_scr = again.predict(hist, scr, c)
    for n in ALL:
        assert np.array_equal(got[n], full[n]), n
        assert np.array_equal(got_scr[n], full[n]), n


def test_champion_modules_untouched():
    files = [f"src/ady/{m}.py" for m in
             ("baselines", "calendar", "combine_v5", "direct_horizon", "joint_glm", "count_ens", "season", "young")]
    out = subprocess.run(["git", "diff", "--stat", "fcbde98", "--", *files], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    assert out == ""
