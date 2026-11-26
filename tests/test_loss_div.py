"""TASK-019 tests (reports/v6_t019.md §1): D2, post-cutoff poisoning with refit, determinism, gate, Q1 identity."""

import numpy as np
import pytest

from ady.count_ens import CountEnsemble
from ady.data import load
from ady.direct_horizon import m3a
from ady.loss_div import CONFIGS, fit
from ady.validation import FOLDS, split

FOLD = FOLDS[2]
ROUNDS = 25
NAMES = ("Q1", *CONFIGS)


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
    return model.predict(*data, FOLD.cutoff)


def test_d2_row_independence(model, data, full):
    hist, val = data
    one = model.predict(hist, val.iloc[[9]], FOLD.cutoff)
    sub = val.sample(frac=0.5, random_state=7)
    half = model.predict(hist, sub, FOLD.cutoff)
    perm = np.random.default_rng(8).permutation(len(val))
    shuf = model.predict(hist, val.iloc[perm], FOLD.cutoff)
    for n in NAMES:
        assert np.isfinite(full[n]).all() and (full[n] >= 0).all()
        assert np.allclose(one[n], full[n][[9]], rtol=0, atol=1e-12)
        assert np.allclose(half[n], full[n][sub.index], rtol=0, atol=1e-12)
        assert np.allclose(shuf[n], full[n][perm], rtol=0, atol=1e-12)


def test_post_cutoff_poison_refit_and_determinism(df, full):
    bad = df.copy()
    post = bad.trip_date >= FOLD.cutoff
    bad.loc[post, "occupancy"] = np.random.default_rng(0).uniform(0, 5, post.sum())
    h2, v2 = split(bad, FOLD)
    again = fit(h2, FOLD.cutoff, rounds=ROUNDS).predict(h2, v2.reset_index(drop=True), FOLD.cutoff)
    for n in NAMES:
        assert np.array_equal(again[n], full[n])


def test_gate_outside_rows_m3a_and_q1_identity(model, data, full):
    hist, val = data
    on = val.train_n.isin(model.gate).to_numpy()
    assert {731, 732, 733, 734} <= model.gate
    anchor = m3a(hist, val, FOLD.cutoff)
    for n in NAMES:
        assert np.array_equal(full[n][~on], anchor[~on])
    ref = CountEnsemble().fit(hist, FOLD.cutoff, families=("LGBM_poisson",), rounds=ROUNDS)
    q1 = ref.predict(hist, val, FOLD.cutoff, names=("Q1_poisson_gated",))["Q1_poisson_gated"]
    assert np.array_equal(full["Q1"], q1)


def test_xgb_uses_native_categoricals(model):
    for f in ("L2_xgb_cat_pois", "L3_xgb_cat_l2"):
        types = model.models[f][0].feature_types
        assert types is not None and "c" in types
    assert len(model.models) == 4 and all(len(v) == 3 for v in model.models.values())
