"""TASK-017 tests (reports/v6_t017.md §1): D2, post-cutoff poisoning, determinism, gates, champion identity."""

import numpy as np
import pandas as pd
import pytest

from ady.data import load
from ady.direct_horizon import m3a
from ady.pois_v2 import CONFIGS, FEATURES, compose, fit, gates
from ady.validation import CS_FOLDS, FOLDS, split

FOLD = FOLDS[2]  # F2: core and 709/710 gated
ROUNDS = 25


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module")
def model(data):
    return fit(data[0], FOLD.cutoff, rounds=ROUNDS)


@pytest.fixture(scope="module")
def full(model, data):
    return compose(model, *data, FOLD.cutoff)


def test_d2_row_independence(model, data, full):
    hist, val = data
    one = compose(model, hist, val.iloc[[11]], FOLD.cutoff)
    sub = val.sample(frac=0.5, random_state=5)
    half = compose(model, hist, sub, FOLD.cutoff)
    perm = np.random.default_rng(6).permutation(len(val))
    shuf = compose(model, hist, val.iloc[perm], FOLD.cutoff)
    for n in CONFIGS:
        assert np.isfinite(full[n]).all() and (full[n] >= 0).all()
        assert np.allclose(one[n], full[n][[11]], rtol=0, atol=1e-12)
        assert np.allclose(half[n], full[n][sub.index], rtol=0, atol=1e-12)
        assert np.allclose(shuf[n], full[n][perm], rtol=0, atol=1e-12)


def test_post_cutoff_poison_and_determinism(df, data, full):
    bad = df.copy()
    post = bad.trip_date >= FOLD.cutoff
    bad.loc[post, "occupancy"] = np.random.default_rng(0).uniform(0, 5, post.sum())
    h2, v2 = split(bad, FOLD)
    again = compose(fit(h2, FOLD.cutoff, rounds=ROUNDS), h2, v2.reset_index(drop=True), FOLD.cutoff)
    for n in CONFIGS:
        assert np.array_equal(again[n], full[n])


def test_gates_and_outside_rows_equal_m3a(model, data, full):
    hist, val = data
    g = model.gate
    assert g["core"] == {731, 732, 733, 734, 73} or g["core"] >= {731, 732, 733, 734}
    assert g["q709"] == {709, 710} and not g["young"] & g["core"]
    anchor = m3a(hist, val, FOLD.cutoff)
    core = val.train_n.isin(g["core"]).to_numpy()
    q = val.train_n.isin(g["q709"]).to_numpy()
    assert np.array_equal(full["Q5_pois_v2_core"][~core], anchor[~core])
    assert np.array_equal(full["Q6_709_hybrid"][~(core | q)], anchor[~(core | q)])
    assert np.array_equal(full["Q7_27_28_blend"][q], anchor[q])
    assert np.array_equal(full["Q5_pois_v2_core"][core], full["Q6_709_hybrid"][core])
    assert not np.array_equal(full["Q6_709_hybrid"][q], anchor[q])


def test_young_gate_on_test_and_cold_start(df):
    test = load("test")
    g = gates(df, "2026-03-01")
    assert g["core"] == {731, 732, 733, 734} and g["q709"] == {709, 710}
    assert {27, 28} <= g["young"] and set(test.train_n) & g["young"] == {27, 28}
    assert not gates(*split(df, FOLDS[3])[:1], FOLDS[3].cutoff)["young"] & {27, 28}  # 20 d at F4: below 21
    csqz = next(f for f in CS_FOLDS if f.name == "CS-QZ-25-11")
    gq = gates(split(df, csqz)[0], csqz.cutoff)
    assert {731, 732, 733, 734} <= gq["young"] and not {731, 732, 733, 734} & gq["core"]
    csqb = next(f for f in CS_FOLDS if f.name == "CS-QB-25-11")
    assert not gates(split(df, csqb)[0], csqb.cutoff)["q709"]


def test_feature_list(model):
    assert model.models[0].feature_name() == FEATURES
    assert not {"b3", "d1_pred", "base", "b3_h56", "m3a"} & set(FEATURES)
    assert len(model.models) == 5
