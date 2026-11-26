"""TASK-009 tests: defaults, gates, robust estimators, season index leakage, D2, determinism. No scores."""

import numpy as np
import pandas as pd
import pytest

from ady.baselines import REDUCED_709, b3_level_profile
from ady.data import load
from ady.features_v2 import H17B
from ady.season import route_season, season_factor
from ady.validation import CORE_TRAINS, CS_FOLDS, FOLDS, split
from ady.young import weighted_huber, weighted_median

TEST_CUT = "2026-03-01"
C = {"C1a": H17B | {"young_loc": "wmedian"}, "C1b": H17B | {"young_loc": "huber"},
     "C2a": H17B | {"season709": "route"}, "C2b": H17B | {"season709": "route+gq"}}


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def test():
    return load("test").reset_index(drop=True)


def scen(df, test):
    out = [(f.name, *split(df, f), f.cutoff) for f in (*FOLDS, *CS_FOLDS)]
    return out + [("test", df, test, TEST_CUT)]


def test_robust_estimators():
    x, w = np.array([0.3, 0.4, 5.0, 0.5, 0.35]), np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    assert weighted_median(x, w) == 0.4
    assert weighted_median(x, np.array([0.1, 0.1, 10, 0.1, 0.1])) == 5.0
    assert 0.35 < weighted_huber(x, w) < 0.6 < x.mean()
    assert weighted_huber(np.full(4, 0.2), np.ones(4)) == 0.2
    y = np.array([0.2, 0.3, 0.4, 0.5, 0.6])  # no outlier: Huber stays at the centre
    assert abs(weighted_huber(y, np.ones(5)) - 0.4) < 1e-9


@pytest.mark.parametrize("name", C)
def test_only_intended_rows_change(df, test, name):
    changed = {}
    for key, hist, rows, cut in scen(df, test):
        a, b = b3_level_profile(hist, rows, cut, H17B), b3_level_profile(hist, rows, cut, C[name])
        changed[key] = set(int(t) for t in rows.train_n[a != b])
        assert np.isfinite(b).all() and (b >= 0).all()
    allowed = {"C1a": {27, 28, *CORE_TRAINS}, "C1b": {27, 28, *CORE_TRAINS}, "C2a": {709, 710},
               "C2b": {27, 28, 709, 710}}[name]
    assert set().union(*changed.values()) <= allowed
    if name.startswith("C1"):
        assert not any(changed[k] for k in ("F1", "F3", "F2")) and not any(changed[k] for k in changed if "QB" in k)
        assert changed["F4"] == {27, 28} and changed["test"] <= {27, 28}
    else:
        assert not any(changed[k] for k in changed if "QB" in k or k == "CSR")
        assert changed["test"] >= {709, 710}


def test_season_uses_only_pre_cutoff_non_regime_months(df):
    S = route_season(df, TEST_CUT)
    assert len(S) == 12 and (S > 0).all() and (S != 1).any()
    regime = df.trip_date.between(*REDUCED_709) & df.train_n.isin((709, 710))
    assert regime.sum() > 0
    poisoned = df.assign(occupancy=np.where(regime, 9.0, df.occupancy))
    assert route_season(poisoned, TEST_CUT).equals(S)
    cut = "2025-03-01"
    after = df.assign(occupancy=np.where(df.trip_date >= cut, 9.0, df.occupancy))
    assert route_season(after, cut).equals(route_season(df[df.trip_date < cut], cut))
    short = df[(df.train_n.isin((709, 710))) & (df.trip_date >= "2025-01-01")]
    assert (route_season(short, "2025-06-01") == 1).all()


@pytest.mark.parametrize("name", C)
def test_d2_batch_shuffle_subset_single(df, test, name):
    for hist, rows, cut in ((df, test, TEST_CUT), (*split(df, FOLDS[3]), FOLDS[3].cutoff)):
        rows = rows.reset_index(drop=True)
        run = lambda r: b3_level_profile(hist, r, cut, C[name])
        p = run(rows)
        perm = np.random.default_rng(0).permutation(len(rows))
        assert np.allclose(run(rows.iloc[perm].reset_index(drop=True)), p[perm], rtol=0, atol=1e-12)
        sub = np.sort(np.random.default_rng(2).choice(len(rows), len(rows) // 7, replace=False))
        assert np.allclose(run(rows.iloc[sub].reset_index(drop=True)), p[sub], rtol=0, atol=1e-12)
        idx = [int(np.flatnonzero(rows.train_n.to_numpy() == t)[3]) for t in sorted(rows.train_n.unique())]
        for i in idx:
            assert np.allclose(run(rows.iloc[[i]]), p[[i]], rtol=0, atol=1e-12)
    assert np.array_equal(season_factor(df, test, TEST_CUT, (27, 28), 56)[~test.train_n.isin((27, 28))],
                          np.ones((~test.train_n.isin((27, 28))).sum()))


@pytest.mark.parametrize("name", C)
def test_label_scramble_poisoning_determinism(df, name):
    f = FOLDS[3]
    hist, val = split(df, f)
    p = b3_level_profile(hist, val, f.cutoff, C[name])
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    assert np.array_equal(b3_level_profile(hist, scr, f.cutoff, C[name]), p)
    bad = df.assign(occupancy=np.where(df.trip_date >= f.cutoff, 9.0, df.occupancy))
    h2, v2 = split(bad, f)
    assert np.array_equal(b3_level_profile(h2, v2, f.cutoff, C[name]), p)
