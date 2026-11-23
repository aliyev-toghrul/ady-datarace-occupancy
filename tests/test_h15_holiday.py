"""H15 (holiday scheme / pooled factor) and H5 (extra-day level) flags on B3: identity, calendar, D2."""

import numpy as np
import pandas as pd
import pytest

from ady.baselines import b3_level_profile
from ady.data import load
from ady.holiday import daytypes
from ady.validation import FOLDS, split

H = {"half_life": 56}
FLAGS = [H | {"hol_scheme": "half"}, H | {"hol_pool": True}, H | {"extra_level": False}, H | {"hol_daily": True}]


@pytest.fixture(scope="module")
def df():
    return load("train")


def test_half_scheme_labels_2026_block():
    d = daytypes("half")
    assert d["2026-03-20"] == "long_first" and d["2026-03-30"] == "long_last"
    assert (d["2026-03-21":"2026-03-24"] == "long_mid_h1").all()
    assert (d["2026-03-25":"2026-03-29"] == "long_mid_h2").all()
    base = daytypes("base")
    same = ~base.str.startswith("long_mid")
    assert (d[same] == base[same]).all()


def test_default_cfg_bit_identical_to_champion(df):
    for f in (FOLDS[0], FOLDS[3]):
        hist, val = split(df, f)
        a = b3_level_profile(hist, val, f.cutoff, H)
        b = b3_level_profile(hist, val, f.cutoff, H | {"hol_scheme": "base", "hol_pool": False, "extra_level": True})
        assert np.array_equal(a, b)


def test_pool_gives_unseen_direction_a_holiday_factor(df):
    hist, _ = split(df, FOLDS[0])
    row = hist[hist.train_n == 731].iloc[[0]].assign(direction="Nowhere-Somewhere", trip_date=pd.Timestamp("2025-03-23"))
    p0 = b3_level_profile(hist, row, FOLDS[0].cutoff, H)[0]
    p1 = b3_level_profile(hist, row, FOLDS[0].cutoff, H | {"hol_pool": True})[0]
    assert np.isfinite(p1) and p0 != p1


@pytest.mark.parametrize("cfg", FLAGS)
def test_d2_row_independent_and_label_blind(df, cfg):
    f = FOLDS[0]
    hist, val = split(df, f)
    val = val.reset_index(drop=True)
    full = b3_level_profile(hist, val, f.cutoff, cfg)
    perm = np.random.default_rng(0).permutation(len(val))
    back = np.empty_like(full)
    back[perm] = b3_level_profile(hist, val.iloc[perm].reset_index(drop=True), f.cutoff, cfg)
    assert np.array_equal(back, full)
    idx = [0, 7, len(val) - 1]
    single = [b3_level_profile(hist, val.iloc[[i]].reset_index(drop=True), f.cutoff, cfg)[0] for i in idx]
    assert np.array_equal(np.array(single), full[idx])
    blind = b3_level_profile(hist, val.assign(occupancy=0.0), f.cutoff, cfg)
    assert np.array_equal(blind, full)
    assert np.array_equal(b3_level_profile(hist, val, f.cutoff, cfg), full)  # deterministic


@pytest.mark.parametrize("cfg", FLAGS)
def test_flags_change_predictions(df, cfg):
    f = FOLDS[0]
    hist, val = split(df, f)
    assert not np.array_equal(b3_level_profile(hist, val, f.cutoff, H), b3_level_profile(hist, val, f.cutoff, cfg))
