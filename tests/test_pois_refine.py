"""TASK-018 tests: gates, Q1 identity, composition, D2, poisoning with refit, determinism, champions. No scores."""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ady import count_ens as E
from ady import joint_glm as J
from ady import pois_refine as R
from ady.baselines import _decay
from ady.data import load
from ady.direct_horizon import m3a
from ady.validation import CS_FOLDS, FOLDS, split

ROOT = Path(__file__).resolve().parents[1]
FOLD = FOLDS[2]
SMALL = {"rounds": 30, "hgb_rounds": 30}
ALL = (R.REF, *R.CONFIGS)


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module")
def model(data):
    return R.Refine().fit(data[0], FOLD.cutoff, **SMALL)


@pytest.fixture(scope="module")
def full(data, model):
    return model.predict(*data, FOLD.cutoff)


def test_gates_and_training_population(df, data):
    assert E.mature_daily(df, "2026-03-01") == {731, 732, 733, 734}
    assert R.q709_gate(df, "2026-03-01") == {709, 710}
    d = R.daily_rows(df, "2026-03-01")
    assert {731, 732, 733, 734, 27, 28} <= set(d.train_n) and not (set(d.train_n) & {709, 710, 71, 72, 74})
    assert d.trip_date.min() >= J.DAILY_ERA and d.trip_date.max() < pd.Timestamp("2026-03-01")
    for f in CS_FOLDS:
        if "QZ" in f.name:
            assert E.mature_daily(split(df, f)[0], f.cutoff) == set(), f.name


def test_q1_identity_and_composition(data, model, full):
    hist, val = data
    a = m3a(hist, val, FOLD.cutoff)
    q1 = E.CountEnsemble().fit(hist, FOLD.cutoff, families=("LGBM_poisson",), rounds=30) \
        .predict(hist, val, FOLD.cutoff, names=(R.REF,))[R.REF]
    assert np.array_equal(full[R.REF], q1)
    core = val.train_n.isin(model.gate).to_numpy()
    q = val.train_n.isin(model.q709).to_numpy()
    assert core.any() and q.any() and not (core & q).any()
    for n, p in full.items():
        assert np.isfinite(p).all() and (p >= 0).all()
        out = ~(core | q) if n == "T3_q1_plus_709_hybrid" else ~core
        assert np.array_equal(p[out], a[out]) and not np.array_equal(p[core], a[core]), n
    t3 = full["T3_q1_plus_709_hybrid"]
    assert np.array_equal(t3[core], q1[core])
    assert np.allclose(t3[q], 0.5 * model.raw(R.BASE_HL, val[q]) + 0.5 * a[q], rtol=0, atol=1e-12)
    assert np.allclose(full["T2b_q1_hgb_50_50"][core], 0.5 * q1[core] + 0.5 * full["T2a_hgb_only"][core],
                       rtol=0, atol=1e-12)
    assert np.allclose(full["T4_multi_hl_pois"][core],
                       np.mean([model.raw(hl, val[core]) for hl in R.HALF_LIVES], axis=0), rtol=0, atol=1e-12)
    assert not np.array_equal(model.raw(56, val[core]), model.raw(224, val[core]))


def test_features(data, model):
    hist, val = data
    assert model.base._features(val, True).columns.tolist() == J.P2_FEATURES
    assert model.daily._features(val, True).columns.tolist() == [*J.P2_FEATURES, *R.CAL_FEATURES]
    assert not {"b3", "d1", "base"} & set(J.P2_FEATURES + R.CAL_FEATURES)


def test_hgb_seeds_are_identical(data, model):
    hist, _ = data
    h = J.training_rows(hist, FOLD.cutoff)
    X, y = model.base._features(h, False), h.occupancy.to_numpy()
    w = _decay(h.trip_date, FOLD.cutoff, R.BASE_HL) / h.n_segments.to_numpy()
    a, b = (R.fit_hgb(X, y, w, seed=s, rounds=30).predict(E.codes(X)) for s in (0, 2))
    assert np.array_equal(a, b)


def test_d2_row_independence(data, model, full):
    hist, val = data
    rng = np.random.default_rng(0)
    idx = {"perm": rng.permutation(len(val)), "half": np.sort(rng.choice(len(val), len(val) // 2, replace=False))}
    idx |= {f"one{t}": np.flatnonzero(val.train_n.to_numpy() == t)[[1]] for t in (27, 709, 710, 731, 732, 733, 734)
            if (val.train_n == t).sum() > 1}
    for key, i in idx.items():
        got = model.predict(hist, val.iloc[i].reset_index(drop=True), FOLD.cutoff)
        for n in ALL:
            assert np.allclose(got[n], full[n][i], rtol=0, atol=1e-12), (key, n)


def test_label_scramble_poisoning_refit_determinism(df, data, full):
    hist, val = data
    bad = df.assign(occupancy=np.where(df.trip_date >= FOLD.cutoff, 9.0, df.occupancy))
    again = R.Refine().fit(bad, FOLD.cutoff, **SMALL)  # unsplit poisoned frame, second fit
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    h2, v2 = split(bad, FOLD)
    got = again.predict(h2, v2.reset_index(drop=True), FOLD.cutoff)
    got_scr = again.predict(hist, scr, FOLD.cutoff)
    for n in ALL:
        assert np.array_equal(got[n], full[n]), n
        assert np.array_equal(got_scr[n], full[n]), n


def test_champion_modules_untouched():
    files = [f"src/ady/{m}.py" for m in
             ("baselines", "combine_v5", "direct_horizon", "joint_glm", "count_ens", "pois_v2")]
    out = subprocess.run(["git", "diff", "--stat", "e0b18e9", "--", *files], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    assert out == ""
