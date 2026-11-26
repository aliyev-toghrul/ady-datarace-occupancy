"""TASK-014 tests: D2 row independence, poisoning, determinism, hist-only lags, champion identity. No scores."""

import numpy as np
import pandas as pd
import pytest

from ady import direct_horizon as H
from ady.baselines import b3_level_profile
from ady.combine_v5 import d1
from ady.data import load
from ady.features_v2 import H17B
from ady.validation import FOLDS, split

FOLD = FOLDS[2]
ROUNDS = 30


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def data(df):
    hist, val = split(df, FOLD)
    return hist, val.reset_index(drop=True)


@pytest.fixture(scope="module")
def fitted(data):
    cache = {}
    return {n: H.fit(n, data[0], FOLD.cutoff, cache, rounds=ROUNDS) for n in H.SPECS}


def run(name, fitted, hist, rows):
    if name in H.SPECS:
        return H.predict(fitted[name], hist, rows, FOLD.cutoff)
    return {"M3a_ar_pull": H.m3a, "M3b_decayed_dow": H.m3b}[name](hist, rows, FOLD.cutoff)


@pytest.mark.parametrize("name", H.CONFIGS)
def test_d2_row_independence(data, fitted, name):
    hist, val = data
    p = run(name, fitted, hist, val)
    assert np.isfinite(p).all() and (p >= 0).all()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(val))
    assert np.allclose(run(name, fitted, hist, val.iloc[perm].reset_index(drop=True)), p[perm], rtol=0, atol=1e-12)
    sub = np.sort(rng.choice(len(val), len(val) // 2, replace=False))
    assert np.allclose(run(name, fitted, hist, val.iloc[sub].reset_index(drop=True)), p[sub], rtol=0, atol=1e-12)
    hz = H.horizon(val, FOLD.cutoff)
    for lo, hi in ((0, 6), (7, 13), (14, 27), (28, 999)):
        for t in (27, 709, 731):
            i = np.flatnonzero((val.train_n.to_numpy() == t) & (hz >= lo) & (hz <= hi))
            if len(i):
                assert np.allclose(run(name, fitted, hist, val.iloc[[int(i[0])]]), p[[int(i[0])]], rtol=0, atol=1e-12)


def test_reverts_to_d1_outside_its_horizon(data, fitted):
    hist, val = data
    base = np.clip(d1(hist, val, FOLD.cutoff), 0, None)
    hz = H.horizon(val, FOLD.cutoff)
    for name, last in (("M1_w1_direct_lgbm", 6), ("M2_multi_horizon_lgbm", 27), ("M3a_ar_pull", 27)):
        p = run(name, fitted, hist, val)
        assert np.array_equal(p[hz > last], base[hz > last]), name
        assert not np.array_equal(p[hz <= last], base[hz <= last]), name


def test_lags_are_exact_hist_values_only(data):
    hist, val = data
    X = H.features(hist, val, FOLD.cutoff)
    C = pd.Timestamp(FOLD.cutoff)
    seg = hist.groupby([*H.SEG_KEY, "trip_date"]).occupancy.mean()
    for k in (7, 14, 364):
        d = val.trip_date - pd.Timedelta(days=k)
        assert X[f"seg_lag_{k}d"][(d >= C).to_numpy()].isna().all()
        for i in np.flatnonzero((d < C).to_numpy())[:60]:
            key = (*val.loc[i, H.SEG_KEY], d[i])
            got = X[f"seg_lag_{k}d"].iat[i]
            assert (np.isnan(got) and key not in seg.index) or got == pytest.approx(seg[key], abs=1e-12)
    i = int(np.flatnonzero(X.seg_mean_2_same_dow.notna().to_numpy())[0])
    r = val.loc[i]
    past = hist[(hist[H.SEG_KEY] == r[H.SEG_KEY].to_numpy()).all(axis=1)
                & (hist.trip_date.dt.day_of_week == r.trip_date.day_of_week)]
    past = past.groupby("trip_date").occupancy.mean().sort_index()
    assert X.seg_mean_2_same_dow.iat[i] == pytest.approx(past.iloc[-2:].mean(), abs=1e-12)


def test_pull_formula_and_no_recent_obs(data):
    hist, val = data
    base = np.full(len(val), 0.5)
    got = H.ar_pull(hist.assign(occupancy=0.5), val, FOLD.cutoff, base)
    assert np.allclose(got, base, rtol=0, atol=1e-12)
    old = hist[hist.trip_date < pd.Timestamp(FOLD.cutoff) - pd.Timedelta(days=28)]
    assert np.array_equal(H.ar_pull(old, val, FOLD.cutoff, base), base)
    high = H.ar_pull(hist.assign(occupancy=1.0), val, FOLD.cutoff, base)
    hz = H.horizon(val, FOLD.cutoff)
    assert (high >= base).all() and (high[hz >= 28] == 0.5).all()
    assert high.max() <= 0.5 + 0.45 * 0.5


def test_label_scramble_poisoning_determinism(df, data, fitted):
    hist, val = data
    full = {n: run(n, fitted, hist, val) for n in H.CONFIGS}
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    bad = df.assign(occupancy=np.where(df.trip_date >= FOLD.cutoff, 9.0, df.occupancy))
    h2, v2 = split(bad, FOLD)
    v2 = v2.reset_index(drop=True)
    cache = {}
    again = {n: H.fit(n, bad, FOLD.cutoff, cache, rounds=ROUNDS) for n in H.SPECS}  # unsplit, poisoned frame
    for n in H.CONFIGS:
        assert np.array_equal(run(n, fitted, hist, scr), full[n]), n
        assert np.array_equal(run(n, again, h2, v2), full[n]), n


def test_champions_untouched(data):
    hist, val = data
    for cfg in ({"half_life": 56}, H17B, H17B | {"season709": "route"}):
        a = b3_level_profile(hist, val, FOLD.cutoff, cfg)
        assert np.array_equal(a, b3_level_profile(hist, val, FOLD.cutoff, cfg | {"fd_half_life": None}))
    a = b3_level_profile(hist, val, FOLD.cutoff, H17B)
    assert not np.array_equal(a, b3_level_profile(hist, val, FOLD.cutoff, H17B | {"fd_half_life": 112}))
