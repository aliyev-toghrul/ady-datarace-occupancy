"""TASK-008 tests: level preservation, D2, poisoning, determinism, gate, population. No scores computed."""

import numpy as np
import pandas as pd
import pytest

from ady.baselines import b3_level_profile
from ady.data import load
from ady.features_v2 import H17B
from ady.profile_v2 import gate
from ady.profile_v5 import (CONFIGS, FAMILIES, KEY, fit_family, parts, predict, reference_segments, training_set)
from ady.validation import CORE_TRAINS, FOLDS, split

FOLD = FOLDS[2]  # F2: gated core and non-gated trains are both scored
ROUNDS = 40
TEST_CUT = "2026-03-01"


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
    return {k: fit_family(df, k, FOLD.cutoff, cache, ROUNDS) for k in FAMILIES}


def run(models, name, hist, rows, cutoff=FOLD.cutoff):
    return predict(models, name, parts(hist, rows, cutoff))


@pytest.fixture(scope="module")
def full(data, models):
    return {k: run(models, k, *data) for k in CONFIGS}


def test_training_population_and_weights(df, cache, models):
    X, meta = training_set(df, FOLD.cutoff, cache)
    C = pd.Timestamp(FOLD.cutoff)
    first = df.groupby("train_n").trip_date.min()
    assert set(meta.train_n) <= set(CORE_TRAINS)
    assert ((meta.window - meta.train_n.map(first)).dt.days >= 120).all()
    assert (meta.window_end <= C).all() and (meta.trip_date < meta.window_end).all()
    assert np.allclose(meta.w, 0.5 ** ((C - meta.trip_date).dt.days / 90) / meta.n_segments * meta.tmean2,
                       rtol=0, atol=1e-15)
    assert not {c for c in X.columns if c.startswith("doy") or c in ("horizon", "train_age", "seg_n_obs")}


@pytest.mark.parametrize("name", CONFIGS)
def test_level_preserved_on_reference_segments_at_test_cutoff(df, name):
    models = {k: fit_family(df, k, TEST_CUT, {}, ROUNDS) for k in FAMILIES}
    test = load("test").reset_index(drop=True)
    S = reference_segments(df, CORE_TRAINS)
    dates = test.trip_date[test.train_n.isin(CORE_TRAINS)].drop_duplicates().iloc[::17]
    rows = pd.concat([
        S.drop(columns=["trip_date", "departure_time"]).merge(
            test.loc[test.trip_date == d, ["train_n", "departure_time", "trip_date"]].drop_duplicates(),
            on="train_n") for d in dates], ignore_index=True)
    pt = parts(df, rows, TEST_CUT)
    assert pt["use"].all()
    p = predict(models, name, pt)
    base = pt["lvl"] * pt["prof"]
    k = [rows[c] for c in KEY]
    a, b = pd.Series(p).groupby(k).mean(), pd.Series(base).groupby(k).mean()
    assert len(a) > 20 and np.max(np.abs(a - b)) <= 1e-9
    assert np.max(np.abs(p - base)) > 1e-4  # the shape did move
    assert gate(df, test, TEST_CUT).sum() == test.train_n.isin(CORE_TRAINS).sum()


@pytest.mark.parametrize("name", CONFIGS)
def test_d2_batch_shuffle_subset_single(data, models, full, name):
    hist, val = data
    p = full[name]
    assert np.isfinite(p).all()
    perm = np.random.default_rng(0).permutation(len(val))
    assert np.allclose(run(models, name, hist, val.iloc[perm].reset_index(drop=True)), p[perm], rtol=0, atol=1e-12)
    sub = np.sort(np.random.default_rng(2).choice(len(val), len(val) // 7, replace=False))
    assert np.allclose(run(models, name, hist, val.iloc[sub].reset_index(drop=True)), p[sub], rtol=0, atol=1e-12)
    g = gate(hist, val, FOLD.cutoff)
    on, off = np.flatnonzero(g), np.flatnonzero(~g)
    assert len(on) and len(off)
    for i in [int(on[0]), int(on[len(on) // 2]), int(on[-1]), int(off[0]), int(off[-1])]:
        assert np.allclose(run(models, name, hist, val.iloc[[i]]), p[[i]], rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", CONFIGS)
def test_non_gated_equal_h17b_and_gated_move(data, full, name):
    hist, val = data
    base = b3_level_profile(hist, val, FOLD.cutoff, H17B)
    g = gate(hist, val, FOLD.cutoff)
    assert set(val.train_n[g]) <= set(CORE_TRAINS)
    assert np.array_equal(full[name][~g], base[~g])
    assert not np.array_equal(full[name][g], base[g])


def test_label_scramble_poisoning_and_determinism(df, data, models, full):
    hist, val = data
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    for k in CONFIGS:
        assert np.array_equal(run(models, k, hist, scr), full[k]), k
    bad = df.assign(occupancy=np.where(df.trip_date >= FOLD.cutoff, 9.0, df.occupancy))
    hist2, val2 = split(bad, FOLD)
    val2 = val2.reset_index(drop=True)
    again = {k: fit_family(bad, k, FOLD.cutoff, {}, ROUNDS) for k in FAMILIES}
    for k in CONFIGS:
        assert np.array_equal(run(again, k, hist2, val2), full[k]), k
