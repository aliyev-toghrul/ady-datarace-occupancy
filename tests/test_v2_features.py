"""TASK-004 tests: defaults unchanged, D2, label poisoning, determinism, gate. No scores computed."""

import numpy as np
import pytest

from ady.baselines import b3_level_profile
from ady.data import load
from ady.features_v2 import H17B, build_features_v2
from ady.ml_v2 import KINDS, StackedGBMv2, gated_trains
from ady.validation import FOLDS, split

FOLD = FOLDS[2]  # F2: both gated and (new-route) non-gated trains are scored
H = {"half_life": 56}


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module")
def models(df):
    cache = {}
    return {k: StackedGBMv2(k, cache, rounds=60).fit(df, FOLD.cutoff) for k in KINDS}


def test_features_leave_baselines_unchanged(data):
    hist, val = data
    a, b = b3_level_profile(hist, val, FOLD.cutoff, H), b3_level_profile(hist, val, FOLD.cutoff, H17B)
    X = build_features_v2(hist, val, FOLD.cutoff)
    assert np.array_equal(X.b3_h56.to_numpy(), a)
    assert np.array_equal(X.base.to_numpy(), b)
    assert np.array_equal(b3_level_profile(hist, val, FOLD.cutoff, H), a)
    assert "month" not in X.columns and len(X) == len(val)


@pytest.mark.parametrize("kind", KINDS)
def test_d2_batch_subset_single_shuffle(data, models, kind):
    hist, val = data
    m = models[kind]
    full = m.predict(hist, val, FOLD.cutoff)
    assert np.isfinite(full).all()
    perm = np.random.default_rng(0).permutation(len(val))
    back = np.empty_like(full)
    back[perm] = m.predict(hist, val.iloc[perm].reset_index(drop=True), FOLD.cutoff)
    assert np.array_equal(back, full)
    sub = np.sort(np.random.default_rng(2).choice(len(val), len(val) // 7, replace=False))
    assert np.array_equal(m.predict(hist, val.iloc[sub].reset_index(drop=True), FOLD.cutoff), full[sub])
    g = np.flatnonzero(val.train_n.isin(gated_trains(hist, val, FOLD.cutoff)).to_numpy())
    ng = np.setdiff1d(np.arange(len(val)), g)
    assert len(g) and len(ng)
    for i in [int(g[0]), int(g[len(g) // 2]), int(g[-1]), int(ng[0]), int(ng[-1])]:
        assert np.array_equal(m.predict(hist, val.iloc[[i]], FOLD.cutoff), full[[i]])


@pytest.mark.parametrize("kind", KINDS)
def test_non_gated_equal_base_and_gated_move(data, models, kind):
    hist, val = data
    p = models[kind].predict(hist, val, FOLD.cutoff)
    base = b3_level_profile(hist, val, FOLD.cutoff, H17B)
    g = val.train_n.isin(gated_trains(hist, val, FOLD.cutoff)).to_numpy()
    assert np.array_equal(p[~g], base[~g])
    assert not np.array_equal(p[g], base[g])


@pytest.mark.parametrize("kind", KINDS)
def test_label_poisoning_and_determinism(df, data, models, kind):
    hist, val = data
    full = models[kind].predict(hist, val, FOLD.cutoff)
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    assert np.array_equal(models[kind].predict(hist, scr, FOLD.cutoff), full)
    # poison every label at or after the cutoff, then refit from a fresh cache and predict again
    bad = df.assign(occupancy=np.where(df.trip_date >= FOLD.cutoff, 9.0, df.occupancy))
    hist2, val2 = split(bad, FOLD)
    m2 = StackedGBMv2(kind, rounds=60).fit(bad, FOLD.cutoff)
    assert m2.best_iter == models[kind].best_iter
    assert np.array_equal(m2.predict(hist2, val2.reset_index(drop=True), FOLD.cutoff), full)


def test_test_cutoff_gate_membership(df):
    test = load("test").reset_index(drop=True)
    assert gated_trains(df, test, "2026-03-01") == [709, 710, 731, 732, 733, 734]
