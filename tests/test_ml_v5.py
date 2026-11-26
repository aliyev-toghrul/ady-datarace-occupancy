"""TASK-007 tests: whitelist, training population, D2, poisoning, determinism, gate. No scores computed."""

import numpy as np
import pandas as pd
import pytest

from ady.baselines import b3_level_profile
from ady.data import load
from ady.features_v2 import H17B
from ady.ml_v5 import (BLEND, CONFIGS, FEATURES, GATE_DAYS, features, fit_all, old_enough, predict, training_set)
from ady.validation import FOLDS, split

FOLD = FOLDS[2]  # F2: both gated and non-gated trains are scored
ROUNDS = 40
EXCLUDED = {"seg_n_obs", "train_trips", "train_age", "horizon", "lvl_14", "lvl_28", "lvl_56", "lvl_91", "lvl_112",
            "lvl_all", "ly_month", "month", "b2", "b4", "peak_share", "peak_share_class"}


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module")
def cache():
    return {}


@pytest.fixture(scope="module")
def models(df, cache):
    return fit_all(df, FOLD.cutoff, cache, rounds=ROUNDS)


@pytest.fixture(scope="module")
def full(data, models):
    hist, val = data
    return {k: predict(models, k, hist, val, FOLD.cutoff) for k in CONFIGS}


def test_whitelist_and_excluded_features_absent(models):
    assert len(FEATURES) == len(set(FEATURES)) == 35 and not EXCLUDED & set(FEATURES)
    for k in ("A1", "A2", "A3", "A5"):
        assert sorted(models[k].feature_names()) == sorted(FEATURES), k


def test_training_population_windows_and_weights(df, models, cache):
    X, meta = training_set(df, FOLD.cutoff, cache)
    C = pd.Timestamp(FOLD.cutoff)
    first = df.groupby("train_n").trip_date.min()
    age = (meta.window - meta.train_n.map(first)).dt.days
    assert (age >= GATE_DAYS).all()
    assert (meta.window_end <= C).all() and (meta.trip_date < meta.window_end).all()
    assert (meta.trip_date >= meta.window).all()
    assert np.allclose(meta.w, 0.5 ** ((C - meta.trip_date).dt.days / 90) / meta.n_segments, rtol=0, atol=1e-15)
    assert len(X) == len(meta)


def test_defaults_unchanged_and_gate(df, data):
    hist, val = data
    X, gate = features(hist, val, FOLD.cutoff)
    assert np.array_equal(X.base.to_numpy(), b3_level_profile(hist, val, FOLD.cutoff, H17B))
    assert np.array_equal(X.b3_h56.to_numpy(), b3_level_profile(hist, val, FOLD.cutoff, {"half_life": 56}))
    assert np.array_equal(gate, old_enough(hist, val, FOLD.cutoff))
    test = load("test")
    g = old_enough(df, test, "2026-03-01")
    assert sorted(int(t) for t in test.train_n[g].unique()) == [709, 710, 731, 732, 733, 734]


@pytest.mark.parametrize("name", CONFIGS)
def test_d2_batch_shuffle_subset_single(data, models, full, name):
    hist, val = data
    p = full[name]
    assert np.isfinite(p).all()
    run = lambda rows: predict(models, name, hist, rows, FOLD.cutoff)
    perm = np.random.default_rng(0).permutation(len(val))
    assert np.allclose(run(val.iloc[perm].reset_index(drop=True)), p[perm], rtol=0, atol=1e-12)
    sub = np.sort(np.random.default_rng(2).choice(len(val), len(val) // 7, replace=False))
    assert np.allclose(run(val.iloc[sub].reset_index(drop=True)), p[sub], rtol=0, atol=1e-12)
    gate = old_enough(hist, val, FOLD.cutoff)
    g, ng = np.flatnonzero(gate), np.flatnonzero(~gate)
    assert len(g) and len(ng)
    for i in [int(g[0]), int(g[len(g) // 2]), int(g[-1]), int(ng[0]), int(ng[-1])]:
        assert np.allclose(run(val.iloc[[i]]), p[[i]], rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", CONFIGS)
def test_non_gated_equal_base_and_gated_move(data, full, name):
    hist, val = data
    base = b3_level_profile(hist, val, FOLD.cutoff, H17B)
    g = old_enough(hist, val, FOLD.cutoff)
    assert np.array_equal(full[name][~g], base[~g])
    assert not np.array_equal(full[name][g], base[g])


def test_blend_is_mean_of_residuals(data, full):
    hist, val = data
    base = b3_level_profile(hist, val, FOLD.cutoff, H17B)
    assert np.allclose(full["A4"] - base, np.mean([full[k] - base for k in BLEND], axis=0), rtol=0, atol=1e-12)


def test_label_scramble_poisoning_and_determinism(df, data, models, full):
    hist, val = data
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    for k in CONFIGS:
        assert np.array_equal(predict(models, k, hist, scr, FOLD.cutoff), full[k]), k
    # poison every label at or after the cutoff, refit everything from a fresh cache, predict again
    bad = df.assign(occupancy=np.where(df.trip_date >= FOLD.cutoff, 9.0, df.occupancy))
    hist2, val2 = split(bad, FOLD)
    val2 = val2.reset_index(drop=True)
    again = fit_all(bad, FOLD.cutoff, {}, rounds=ROUNDS)
    for k in CONFIGS:
        assert np.array_equal(predict(again, k, hist2, val2, FOLD.cutoff), full[k]), k
