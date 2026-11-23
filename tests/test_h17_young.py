"""H17 (young daily trains: own level / own dow factor) on B3: identity, gate, D2. Pre-registered in reports/phase3_h17.md §1."""

import numpy as np
import pytest

from ady.baselines import _trip_table, b3_level_profile
from ady.data import load
from ady.validation import CS_FOLDS, FOLDS, split
from ady.young import young_daily

H = {"half_life": 56}
H17A = H | {"young_ml": 0}
H17B = H | {"young_ml": 0, "young_mf": 1}
CFGS = [H17A, H17B]
IDS = ["H17a", "H17b"]
TEST_CUT = "2026-03-01"
CSF = {f.name: f for f in CS_FOLDS}
IDENT_FOLDS = [*FOLDS, CSF["CSR"], CSF["CS-QZ-25-03"], CSF["CS-QB-25-03"]]


@pytest.fixture(scope="module")
def df():
    return load("train")


@pytest.fixture(scope="module")
def test_rows():
    return load("test").reset_index(drop=True)


def gate(hist, cutoff):
    return set(young_daily(_trip_table(hist), hist, cutoff))


def test_defaults_bit_identical_to_champion(df, test_rows):
    hist, val = split(df, FOLDS[0])
    off = H | {"young_ml": None, "young_mf": None, "young_days": 120}
    assert np.array_equal(b3_level_profile(hist, val, FOLDS[0].cutoff, H), b3_level_profile(hist, val, FOLDS[0].cutoff, off))
    assert np.array_equal(b3_level_profile(df, test_rows, TEST_CUT, H), b3_level_profile(df, test_rows, TEST_CUT, off))


def test_gate_membership_test_cutoff_and_f4(df):
    assert gate(df, TEST_CUT) == {27, 28}
    hist, _ = split(df, FOLDS[3])
    assert gate(hist, FOLDS[3].cutoff) == {27, 28}
    for f in FOLDS[:3]:
        hist, val = split(df, f)
        assert not gate(hist, f.cutoff) & set(val.train_n)  # no scored train gated in F1/F3/F2


@pytest.mark.parametrize("cfg", CFGS, ids=IDS)
@pytest.mark.parametrize("fold", IDENT_FOLDS, ids=[f.name for f in IDENT_FOLDS])
def test_non_gated_bit_identical(df, cfg, fold):
    hist, val = split(df, fold)
    g = val.train_n.isin(gate(hist, fold.cutoff)).to_numpy()
    a, b = b3_level_profile(hist, val, fold.cutoff, cfg), b3_level_profile(hist, val, fold.cutoff, H)
    assert np.array_equal(a[~g], b[~g])
    if fold.name in ("F4", "CSR"):
        assert g.any() and not np.array_equal(a[g], b[g])


@pytest.mark.parametrize("cfg", CFGS, ids=IDS)
def test_test_cutoff_only_27_28_change(df, test_rows, cfg):
    a, b = b3_level_profile(df, test_rows, TEST_CUT, cfg), b3_level_profile(df, test_rows, TEST_CUT, H)
    g = test_rows.train_n.isin((27, 28)).to_numpy()
    assert np.array_equal(a[~g], b[~g]) and not np.array_equal(a[g], b[g])


@pytest.mark.parametrize("cfg", CFGS, ids=IDS)
@pytest.mark.parametrize("fold", [FOLDS[3], CSF["CSR"]], ids=["F4", "CSR"])
def test_d2_batch_single_subset_order_poison_deterministic(df, cfg, fold):
    hist, val = split(df, fold)
    val = val.reset_index(drop=True)
    full = b3_level_profile(hist, val, fold.cutoff, cfg)
    perm = np.random.default_rng(0).permutation(len(val))
    back = np.empty_like(full)
    back[perm] = b3_level_profile(hist, val.iloc[perm].reset_index(drop=True), fold.cutoff, cfg)
    assert np.array_equal(back, full)
    g = np.flatnonzero(val.train_n.isin(gate(hist, fold.cutoff)).to_numpy())
    assert np.array_equal(b3_level_profile(hist, val.iloc[g].reset_index(drop=True), fold.cutoff, cfg), full[g])
    idx = [int(g[0]), int(g[-1]), 0, len(val) - 1]
    single = [b3_level_profile(hist, val.iloc[[i]].reset_index(drop=True), fold.cutoff, cfg)[0] for i in idx]
    assert np.array_equal(np.array(single), full[idx])
    scr = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    assert np.array_equal(b3_level_profile(hist, scr, fold.cutoff, cfg), full)
    poisoned = df.assign(occupancy=np.where(df.trip_date >= fold.cutoff, 9.0, df.occupancy))
    hist2, val2 = split(poisoned, fold)
    assert np.array_equal(b3_level_profile(hist2, val2.reset_index(drop=True), fold.cutoff, cfg), full)
    assert np.array_equal(b3_level_profile(hist, val, fold.cutoff, cfg), full)
