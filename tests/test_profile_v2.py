"""TASK-005 tests: parts identity, D2, label poisoning, determinism, gate. No scores computed."""

import numpy as np
import pytest

from ady.baselines import b3_level_profile
from ady.data import load
from ady.features_v2 import H17B
from ady.profile_v2 import KINDS, ProfileModel, build_profile_features, gate
from ady.validation import FOLDS, split

FOLD = FOLDS[2]
H = {"half_life": 56}


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def test_rows():
    return load("test").reset_index(drop=True)


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module")
def models(df):
    cache = {}
    return {k: ProfileModel(k, cache, rounds=60).fit(df, FOLD.cutoff) for k in KINDS}


@pytest.mark.parametrize("cfg", [H, H17B], ids=["B3", "H17b"])
def test_return_parts_product_is_prediction(df, data, test_rows, cfg):
    for hist, rows, cut in [(*data, FOLD.cutoff), (df, test_rows, "2026-03-01")]:
        lvl, prof = b3_level_profile(hist, rows, cut, cfg | {"return_parts": True})
        assert np.array_equal(lvl * prof, b3_level_profile(hist, rows, cut, cfg))


def test_excluded_features_absent(data):
    X = build_profile_features(*data, FOLD.cutoff)[0]
    bad = [c for c in X.columns if c.startswith(("lvl_", "doy")) or c in
           ("seg_n_obs", "month", "horizon", "train_age", "train_trips", "base", "ly_month")]
    assert not bad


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
    g = np.flatnonzero(gate(hist, val, FOLD.cutoff))
    ng = np.flatnonzero(~gate(hist, val, FOLD.cutoff))
    assert len(g) and len(ng)
    for i in [int(g[0]), int(g[len(g) // 2]), int(g[-1]), int(ng[0]), int(ng[-1])]:
        assert np.array_equal(m.predict(hist, val.iloc[[i]], FOLD.cutoff), full[[i]])


@pytest.mark.parametrize("kind", KINDS)
def test_non_gated_equal_h17b(data, models, kind):
    hist, val = data
    p = models[kind].predict(hist, val, FOLD.cutoff)
    base = b3_level_profile(hist, val, FOLD.cutoff, H17B)
    g = gate(hist, val, FOLD.cutoff)
    assert np.array_equal(p[~g], base[~g]) and not np.array_equal(p[g], base[g])


@pytest.mark.parametrize("kind", KINDS)
def test_label_poisoning_and_determinism(df, data, models, kind):
    hist, val = data
    full = models[kind].predict(hist, val, FOLD.cutoff)
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    assert np.array_equal(models[kind].predict(hist, scr, FOLD.cutoff), full)
    bad = df.assign(occupancy=np.where(df.trip_date >= FOLD.cutoff, 9.0, df.occupancy))
    hist2, val2 = split(bad, FOLD)
    m2 = ProfileModel(kind, rounds=60).fit(bad, FOLD.cutoff)
    assert np.array_equal(m2.predict(hist2, val2.reset_index(drop=True), FOLD.cutoff), full)


def test_test_cutoff_gate_is_core_only(df, test_rows):
    assert sorted(set(test_rows.train_n[gate(df, test_rows, "2026-03-01")])) == [731, 732, 733, 734]
