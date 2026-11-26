"""TASK-010 tests: composition on disjoint rows, D2, label scramble, poisoning, determinism. No scores."""

import numpy as np
import pytest

from ady.baselines import b3_level_profile
from ady.combine_v5 import CANDIDATES, d1, d2, fit_core
from ady.data import load
from ady.features_v2 import H17B
from ady.profile_v2 import gate
from ady.validation import CORE_TRAINS, FOLDS, split

FOLD = FOLDS[2]
ROUNDS = 40


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module")
def models(df, data):
    return fit_core(df, *data, FOLD.cutoff, {}, ROUNDS)


def run(name, models, hist, rows):
    return d1(hist, rows, FOLD.cutoff) if name == "D1" else d2(models, hist, rows, FOLD.cutoff)


def test_parts_act_on_disjoint_rows(data, models):
    hist, val = data
    base = np.clip(b3_level_profile(hist, val, FOLD.cutoff, H17B), 0, None)
    p1, p2 = run("D1", models, hist, val), run("D2", models, hist, val)
    q = val.train_n.isin((709, 710)).to_numpy()
    core = gate(hist, val, FOLD.cutoff)
    assert set(val.train_n[core]) <= set(CORE_TRAINS) and not (q & core).any()
    assert np.array_equal(p1[~q], base[~q]) and not np.array_equal(p1[q], base[q])
    assert np.array_equal(p2[~core], p1[~core]) and not np.array_equal(p2[core], p1[core])


@pytest.mark.parametrize("name", CANDIDATES)
def test_d2_row_independence(data, models, name):
    hist, val = data
    p = run(name, models, hist, val)
    perm = np.random.default_rng(0).permutation(len(val))
    assert np.allclose(run(name, models, hist, val.iloc[perm].reset_index(drop=True)), p[perm], rtol=0, atol=1e-12)
    sub = np.sort(np.random.default_rng(2).choice(len(val), len(val) // 7, replace=False))
    assert np.allclose(run(name, models, hist, val.iloc[sub].reset_index(drop=True)), p[sub], rtol=0, atol=1e-12)
    for t in (27, 709, 710, 731, 734):
        i = np.flatnonzero(val.train_n.to_numpy() == t)
        if len(i):
            assert np.allclose(run(name, models, hist, val.iloc[[int(i[1])]]), p[[int(i[1])]], rtol=0, atol=1e-12)


def test_label_scramble_poisoning_determinism(df, data, models):
    hist, val = data
    full = {n: run(n, models, hist, val) for n in CANDIDATES}
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    bad = df.assign(occupancy=np.where(df.trip_date >= FOLD.cutoff, 9.0, df.occupancy))
    h2, v2 = split(bad, FOLD)
    v2 = v2.reset_index(drop=True)
    again = fit_core(bad, h2, v2, FOLD.cutoff, {}, ROUNDS)
    for n in CANDIDATES:
        assert np.array_equal(run(n, models, hist, scr), full[n]), n
        assert np.array_equal(run(n, again, h2, v2), full[n]), n
