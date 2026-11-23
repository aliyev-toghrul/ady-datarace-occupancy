"""H14 tests: hand-computed formula, age gate, cold-start rows bit-identical to B3, D2, determinism."""

import numpy as np
import pandas as pd
import pytest

from ady.blend import MIN_AGE, H14Blend, blend, train_age
from ady.data import RAW, load
from ady.validation import CS_FOLDS, FOLDS, split

needs_data = pytest.mark.skipif(not (RAW / "train.csv").exists(), reason="local competition data not present")


def test_blend_formula_gate_and_nonnegativity():
    b3 = np.array([0.4, 0.4, 0.1, 0.2])
    g = np.array([0.6, 0.6, -0.5, 1.6])
    age = np.array([MIN_AGE, MIN_AGE - 1, 400, 400])
    np.testing.assert_allclose(blend(b3, g, age), [0.5, 0.4, 0.0, 0.9])  # 0.1 + 0.5 * (-0.6) clips to 0; no cap at 1
    np.testing.assert_array_equal(blend(b3, g, age, alpha=0.0), np.clip(b3, 0, None))
    np.testing.assert_allclose(blend(b3, g, age, alpha=1.0, min_age=-np.inf), np.clip(g, 0, None))


def test_train_age_uses_history_only_and_unseen_is_zero():
    hist = pd.DataFrame({"train_n": [1, 1, 2], "trip_date": pd.to_datetime(["2025-01-01", "2025-02-01", "2025-02-20"])})
    rows = pd.DataFrame({"train_n": [1, 2, 3]})
    np.testing.assert_array_equal(train_age(hist, rows, "2025-03-01"), [59, 9, 0])


@pytest.fixture(scope="module")
def fitted():
    df = load("train")
    out = {}
    for f in (FOLDS[3], CS_FOLDS[1]):  # F4 (27/28 cold, others warm) and CS-QZ-25-03 (truncated route)
        hist, val = split(df, f)
        m = H14Blend().fit(f.data(df)[lambda d: d.trip_date < f.cutoff], f.cutoff, key=f.name)
        out[f.name] = (f, hist, val, m)
    return out


@needs_data
def test_cold_start_rows_bit_identical_to_b3_and_warm_rows_change(fitted):
    f, hist, val, m = fitted["F4"]
    b3, g, age = m.components(hist, val, f.cutoff)
    p = m.predict(hist, val, f.cutoff)
    cold = val.train_n.isin([27, 28]).to_numpy()
    assert (age[cold] < MIN_AGE).all() and (age[~cold] >= MIN_AGE).all()
    np.testing.assert_array_equal(p[cold], np.clip(b3[cold], 0, None))
    assert not np.array_equal(p[~cold], b3[~cold])
    f, hist, val, m = fitted["CS-QZ-25-03"]  # truncated route -> every scored row is gated out
    np.testing.assert_array_equal(m.predict(hist, val, f.cutoff), np.clip(m.components(hist, val, f.cutoff)[0], 0, None))


@needs_data
def test_h14_row_independent_single_row_order_target_blind_deterministic(fitted):
    f, hist, val, m = fitted["F4"]
    full = m.predict(hist, val, f.cutoff)
    np.testing.assert_array_equal(m.predict(hist, val, f.cutoff), full)
    np.testing.assert_allclose(m.predict(hist, val.iloc[::7], f.cutoff), full[::7])
    perm = np.random.default_rng(3).permutation(len(val))
    np.testing.assert_allclose(m.predict(hist, val.iloc[perm], f.cutoff), full[perm])
    for i in [0, len(val) - 1, *np.flatnonzero(val.train_n.isin([27, 709, 731]).to_numpy())[[0, -1]]]:
        np.testing.assert_allclose(m.predict(hist, val.iloc[[i]], f.cutoff), full[[i]])
    blind = val.assign(occupancy=np.random.default_rng(4).permutation(val.occupancy.to_numpy()))
    np.testing.assert_allclose(m.predict(hist, blind, f.cutoff), full)
