"""TASK-016 tests: gate, D2, poisoning with refit, determinism, composition, champion safety. No scores."""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ady import count_ens as E
from ady import joint_glm as J
from ady.data import load
from ady.direct_horizon import m3a
from ady.validation import CS_FOLDS, FOLDS, split

ROOT = Path(__file__).resolve().parents[1]
FOLD = FOLDS[2]
ROUNDS = 30
TEST_CUT = "2026-03-01"


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module")
def model(data):
    return E.CountEnsemble().fit(data[0], FOLD.cutoff, rounds=ROUNDS)


@pytest.fixture(scope="module")
def full(data, model):
    return model.predict(*data, FOLD.cutoff)


def test_gate_on_test_cutoff_and_cold_start(df):
    assert E.mature_daily(df, TEST_CUT) == {731, 732, 733, 734}
    for f in CS_FOLDS:
        if "QZ" in f.name:
            hist, val = split(df, f)
            val = val.reset_index(drop=True)
            assert E.mature_daily(hist, f.cutoff) == set(), f.name
            m = E.CountEnsemble().fit(hist, f.cutoff, rounds=ROUNDS)
            a = m3a(hist, val, f.cutoff)
            assert not m.models
            assert all(np.array_equal(p, a) for p in m.predict(hist, val, f.cutoff).values())


def test_composition(data, model, full):
    hist, val = data
    a = m3a(hist, val, FOLD.cutoff)
    on = val.train_n.isin(model.gate).to_numpy()
    assert on.any() and (~on).any() and not (set(val.train_n[on]) & {27, 28, 709, 710})
    for n, p in full.items():
        assert np.isfinite(p).all() and (p >= 0).all()
        assert np.array_equal(p[~on], a[~on]) and not np.array_equal(p[on], a[on]), n
    assert np.allclose(full["Q3_count_ens_blend25"][on], 0.75 * full["Q2_count_ens"][on] + 0.25 * a[on],
                       rtol=0, atol=1e-12)
    parts = {f: model.family_pred(f, val[on]) for f in E.FAMILIES}
    assert np.array_equal(full["Q1_poisson_gated"][on], parts["LGBM_poisson"])
    assert np.array_equal(full["Q4_xgb_poisson_gated"][on], parts["XGB_poisson"])
    assert not np.array_equal(parts["LGBM_poisson"], parts["LGBM_tweedie"])


def test_d2_row_independence(data, model, full):
    hist, val = data
    rng = np.random.default_rng(0)
    idx = {"perm": rng.permutation(len(val)), "half": np.sort(rng.choice(len(val), len(val) // 2, replace=False))}
    idx |= {f"one{t}": np.flatnonzero(val.train_n.to_numpy() == t)[[1]] for t in (27, 709, 731, 732, 733, 734)
            if (val.train_n == t).sum() > 1}
    for key, i in idx.items():
        got = model.predict(hist, val.iloc[i].reset_index(drop=True), FOLD.cutoff)
        for n in E.CONFIGS:
            assert np.allclose(got[n], full[n][i], rtol=0, atol=1e-12), (key, n)


def test_label_scramble_poisoning_refit_determinism(df, data, full):
    hist, val = data
    bad = df.assign(occupancy=np.where(df.trip_date >= FOLD.cutoff, 9.0, df.occupancy))
    again = E.CountEnsemble().fit(bad, FOLD.cutoff, rounds=ROUNDS)  # unsplit poisoned frame, second fit
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    h2, v2 = split(bad, FOLD)
    got = again.predict(h2, v2.reset_index(drop=True), FOLD.cutoff)
    got_scr = again.predict(hist, scr, FOLD.cutoff)
    for n in E.CONFIGS:
        assert np.array_equal(got[n], full[n]), n
        assert np.array_equal(got_scr[n], full[n]), n


def test_poisson_matches_p2_and_codes_are_fixed(data, model):
    hist, val = data
    X = model.base._features(val, test_time=True)
    one = E.codes(X.iloc[[5]])
    assert np.array_equal(one.to_numpy(), E.codes(X).iloc[[5]].to_numpy(), equal_nan=True)
    assert model.base._features(val, test_time=True).columns.tolist() == J.P2_FEATURES
    assert not {"b3", "d1", "base"} & set(J.P2_FEATURES)


def test_champion_modules_untouched():
    files = [f"src/ady/{m}.py" for m in ("baselines", "combine_v5", "direct_horizon", "joint_glm")]
    out = subprocess.run(["git", "diff", "--stat", "c678ba5", "--", *files], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    assert out == ""
