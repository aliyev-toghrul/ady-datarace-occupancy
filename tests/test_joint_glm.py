"""TASK-015 tests (reports/v6_t015.md §1): D2 row independence, post-cutoff poisoning, determinism,
champion identity, regime indicator, season gate. No scores computed."""

import numpy as np
import pandas as pd
import pytest

from ady.combine_v5 import d1
from ady.data import load
from ady.direct_horizon import m3a
from ady.joint_glm import (BLENDS, CONFIGS, P2_FEATURES, blend, fit, is_reduced, m3a_pred, training_rows)
from ady.validation import FOLDS, split

FOLD = FOLDS[0]  # F1: contains regime months and both seasoned and unseasoned trains


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module", params=CONFIGS)
def model(request, data):
    return request.param, fit(request.param, data[0], FOLD.cutoff)


def test_d2_row_independence(model, data):
    _, m = model
    hist, val = data
    full = m.predict(hist, val, FOLD.cutoff)
    assert np.isfinite(full).all() and (full >= 0).all()
    assert np.allclose(m.predict(hist, val.iloc[[7]], FOLD.cutoff), full[[7]], rtol=0, atol=1e-12)
    sub = val.sample(frac=0.5, random_state=3)
    assert np.allclose(m.predict(hist, sub, FOLD.cutoff), full[sub.index], rtol=0, atol=1e-12)
    perm = np.random.default_rng(4).permutation(len(val))
    assert np.allclose(m.predict(hist, val.iloc[perm], FOLD.cutoff), full[perm], rtol=0, atol=1e-12)


def test_post_cutoff_poison(model, df, data):
    name, m = model
    hist, val = data
    base = m.predict(hist, val, FOLD.cutoff)
    bad = df.copy()
    post = bad.trip_date >= FOLD.cutoff
    bad.loc[post, "occupancy"] = np.random.default_rng(0).uniform(0, 5, post.sum())
    h2, v2 = split(bad, FOLD)
    m2 = fit(name, h2, FOLD.cutoff)
    assert np.array_equal(m2.predict(h2, v2.reset_index(drop=True), FOLD.cutoff), base)


def test_determinism(model, data):
    name, m = model
    hist, val = data
    assert np.array_equal(fit(name, hist, FOLD.cutoff).predict(hist, val, FOLD.cutoff),
                          m.predict(hist, val, FOLD.cutoff))


def test_champions_and_blend_weights(data):
    hist, val = data
    assert np.array_equal(m3a_pred(hist, val, FOLD.cutoff), m3a(hist, val, FOLD.cutoff))
    assert np.isfinite(d1(hist, val, FOLD.cutoff)).all()
    for wts in BLENDS.values():
        assert abs(sum(wts.values()) - 1) < 1e-12
    parts = {k: np.full(3, 1.0) for k in ("M3a", *CONFIGS)}
    assert np.allclose(blend("P3b_blend_all", parts), 1.0)


def test_regime_indicator_and_population(data):
    hist, val = data
    tr = training_rows(hist, FOLD.cutoff)
    assert tr.trip_date.max() < pd.Timestamp(FOLD.cutoff)
    assert (tr[~tr.train_n.isin((709, 710))].trip_date >= "2024-06-14").all()
    assert tr[tr.train_n.isin((709, 710))].trip_date.min() < pd.Timestamp("2024-06-14")
    assert is_reduced(val, test_time=True).sum() == 0
    r = is_reduced(hist, test_time=False)
    assert r.sum() == 0  # F1 cutoff 2025-03-01 precedes the regime
    h_all = load("train")
    assert is_reduced(h_all, False)[(~h_all.train_n.isin((709, 710))).to_numpy()].sum() == 0


def test_season_gate_and_features(data):
    hist, _ = data
    m = fit("P1_joint_log_ridge", hist, FOLD.cutoff)
    assert 27 not in m.seasoned and 709 in m.seasoned
    p2 = fit("P2_poisson_lgbm", hist, FOLD.cutoff)
    assert p2.models[0].feature_name() == P2_FEATURES
    assert not {"b3", "d1_pred", "base", "b3_h56"} & set(P2_FEATURES)
