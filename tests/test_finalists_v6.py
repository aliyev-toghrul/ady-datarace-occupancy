"""TASK-021 tests (reports/v6_t021.md §1): D2, poisoning + refit, determinism, F2 == F1 off 27/28, gates."""

import numpy as np
import pytest

from ady import ramadan as R
from ady.data import load
from ady.direct_horizon import m3a
from ady.finalists_v6 import CONFIGS, fit
from ady.validation import FOLDS, split

FOLD = FOLDS[3]  # F4: core gated, 27/28 present and inside Ramadan (Feb 18-28)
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
    return model.predict(*data, FOLD.cutoff)


def test_d2_row_independence(model, data, full):
    hist, val = data
    i = int(np.flatnonzero(val.train_n.isin((27, 28)).to_numpy())[0])
    one = model.predict(hist, val.iloc[[i]], FOLD.cutoff)
    sub = val.sample(frac=0.5, random_state=9)
    half = model.predict(hist, sub, FOLD.cutoff)
    perm = np.random.default_rng(10).permutation(len(val))
    shuf = model.predict(hist, val.iloc[perm], FOLD.cutoff)
    for n in CONFIGS:
        assert np.isfinite(full[n]).all() and (full[n] >= 0).all()
        assert np.allclose(one[n], full[n][[i]], rtol=0, atol=1e-12)
        assert np.allclose(half[n], full[n][sub.index], rtol=0, atol=1e-12)
        assert np.allclose(shuf[n], full[n][perm], rtol=0, atol=1e-12)


def test_post_cutoff_poison_refit_and_determinism(df, full):
    bad = df.copy()
    post = bad.trip_date >= FOLD.cutoff
    bad.loc[post, "occupancy"] = np.random.default_rng(0).uniform(0, 5, post.sum())
    h2, v2 = split(bad, FOLD)
    again = fit(h2, FOLD.cutoff, rounds=ROUNDS).predict(h2, v2.reset_index(drop=True), FOLD.cutoff)
    for n in CONFIGS:
        assert np.array_equal(again[n], full[n])


def test_f2_equals_f1_except_27_28_and_gates(model, data, full):
    hist, val = data
    g27 = val.train_n.isin((27, 28)).to_numpy()
    assert g27.any()
    assert np.array_equal(full["F2_ens_ram27"][~g27], full["F1_ens_core"][~g27])
    assert not np.array_equal(full["F2_ens_ram27"][g27], full["F1_ens_core"][g27])
    assert np.array_equal(full["F2_ens_ram27"][g27], R.adjusted(hist, val[g27], FOLD.cutoff, model.factors))
    anchor = m3a(hist, val, FOLD.cutoff)
    core = val.train_n.isin(model.gate).to_numpy()
    assert model.gate == {731, 732, 733, 734}
    for n in ("F1_ens_core", "F3_q1_shallow_bag"):
        assert np.array_equal(full[n][~core], anchor[~core])
    q = val.train_n.isin((709, 710)).to_numpy()
    assert np.array_equal(full["F2_ens_ram27"][q], anchor[q])
    assert np.allclose(full["F1_ens_core"][core], 0.4 * full["Q1"][core] + 0.3 * full["T4"][core]
                       + 0.3 * full["L1"][core], rtol=0, atol=1e-15)
