import numpy as np
import pandas as pd
import pytest

from ady.baselines import MODELS
from ady.calendar import calendar_table
from ady.data import RAW, load
from ady.validation import FOLDS, TEST_TRAINS, split

needs_data = pytest.mark.skipif(not (RAW / "train.csv").exists(), reason="competition data not present")


def test_calendar_2026_blocks_match_official_calendar():
    c = calendar_table()
    assert c.loc["2026-03-20":"2026-03-30"].nonwork.all()
    assert (c.loc["2026-03-20":"2026-03-30"].block_len == 11).all()
    assert not c.loc["2026-03-31"].nonwork and not c.loc["2026-03-19"].nonwork
    assert (c.loc["2026-05-27":"2026-05-31"].block_len == 5).all()
    assert c.loc["2025-04-01"].holiday and c.loc["2025-03-30"].holiday


@pytest.fixture(scope="module")
def train():
    return load("train")


@needs_data
@pytest.mark.parametrize("fold", FOLDS, ids=lambda f: f.name)
def test_fold_is_temporal_and_scores_test_trains_only(train, fold):
    hist, val = split(train, fold)
    assert hist.trip_date.max() < pd.Timestamp(fold.cutoff) <= val.trip_date.min()
    assert set(val.train_n) <= set(TEST_TRAINS)


@needs_data
@pytest.mark.parametrize("model", ["B1", "B2", "B3"])
def test_predictions_are_row_independent_and_target_blind(train, model):
    """D2: a row's prediction must not depend on other target rows or on their labels."""
    fold = FOLDS[0]
    hist, val = split(train, fold)
    cfg = {"half_life": 56}
    full = MODELS[model](hist, val, fold.cutoff, cfg)
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(val), size=200, replace=False))
    part = MODELS[model](hist, val.iloc[sub], fold.cutoff, cfg)
    np.testing.assert_allclose(part, full[sub])
    scrambled = val.assign(occupancy=rng.permutation(val.occupancy.to_numpy()))
    np.testing.assert_allclose(MODELS[model](hist, scrambled, fold.cutoff, cfg), full)


@needs_data
def test_test_schema_matches_train(train):
    test = load("test")
    assert set(train.columns) - set(test.columns) == {"occupancy"}
    assert test.id.is_unique and len(test) == 8014


@needs_data
def test_cold_start_scenario_truncates_route_history(train):
    from ady.validation import CS_FOLDS
    for fold in CS_FOLDS[1:]:
        hist, val = split(train, fold)
        r = hist[hist.route == fold.truncate_route]
        assert r.trip_date.min() >= pd.Timestamp(fold.cutoff) - pd.Timedelta(days=fold.keep_days)
        assert set(val.train_n) <= set(fold.score_trains)
        assert (hist.route != fold.truncate_route).any()  # other routes keep full history


@needs_data
def test_b4_row_independent(train):
    fold = FOLDS[0]
    hist, val = split(train, fold)
    full = MODELS["B4"](hist, val, fold.cutoff, {"tau": 45})
    part = MODELS["B4"](hist, val.iloc[::7], fold.cutoff, {"tau": 45})
    np.testing.assert_allclose(part, full[::7])


@needs_data
def test_gbm_features_row_independent_and_target_blind(train):
    """D2 for the LightGBM feature builder: features of a row never depend on other target rows."""
    from ady.gbm import build_features
    fold = FOLDS[2]
    hist, val = split(train, fold)
    full = build_features(hist, val, fold.cutoff)
    sub = val.iloc[::11]
    part = build_features(hist, sub, fold.cutoff)
    pd.testing.assert_frame_equal(part, full.iloc[::11])
    blind = build_features(hist, val.assign(occupancy=0.0), fold.cutoff)
    pd.testing.assert_frame_equal(blind, full)


@needs_data
def test_gbm_features_single_row_matches_batch(train):
    """Strongest D2 check: predicting each row alone gives the same features as predicting in batch."""
    from ady.gbm import build_features
    fold = FOLDS[0]
    hist, val = split(train, fold)
    pick = val[val.segment_order >= 5].iloc[[0, 500, 1500]]  # rows whose segment_order != batch min
    full = build_features(hist, val, fold.cutoff).loc[pick.index]
    for i in pick.index:
        one = build_features(hist, val.loc[[i]], fold.cutoff)
        pd.testing.assert_frame_equal(one, full.loc[[i]], check_categorical=False)


# ---- Phase 3 exp 1: route-aware level prior (B5) ----
B5_CFGS = [{"prior": "route", "m_level": 10, "m_route": 10},
           {"prior": "route", "m_level": "eb", "m_route": "eb"},
           {"prior": "route", "m_level": "eb", "m_route": "eb", "sigma2_local": True},
           {"prior": "global", "m_level": "eb"},
           {"prior": "route", "m_level": 10, "m_route": "bt"}]


@needs_data
@pytest.mark.parametrize("fold", FOLDS, ids=lambda f: f.name)
def test_b5_global_m10_reproduces_b3_exactly(train, fold):
    """B5 with the network prior and m_level=10 is the champion B3_h56, bit for bit."""
    from ady.route_prior import b5_route_prior
    hist, val = split(train, fold)
    b3 = MODELS["B3"](hist, val, fold.cutoff, {"half_life": 56})
    b5 = b5_route_prior(hist, val, fold.cutoff, {"half_life": 56, "prior": "global", "m_level": 10})
    np.testing.assert_array_equal(b5, b3)


@needs_data
@pytest.mark.parametrize("cfg", B5_CFGS, ids=lambda c: "-".join(map(str, c.values())))
def test_b5_row_independent_single_row_and_target_blind(train, cfg):
    """D2: batch == subset == single row, and scrambling target labels changes nothing."""
    from ady.route_prior import b5_route_prior
    fold = FOLDS[3]  # F4: includes 27/28 with ~3 weeks of history
    hist, val = split(train, fold)
    full = b5_route_prior(hist, val, fold.cutoff, cfg)
    np.testing.assert_allclose(b5_route_prior(hist, val.iloc[::9], fold.cutoff, cfg), full[::9])
    for i in [0, len(val) // 2, len(val) - 1]:
        np.testing.assert_allclose(b5_route_prior(hist, val.iloc[[i]], fold.cutoff, cfg), full[[i]])
    blind = val.assign(occupancy=np.random.default_rng(1).permutation(val.occupancy.to_numpy()))
    np.testing.assert_allclose(b5_route_prior(hist, blind, fold.cutoff, cfg), full)


@needs_data
@pytest.mark.parametrize("cfg", B5_CFGS, ids=lambda c: "-".join(map(str, c.values())))
def test_b5_level_table_is_sane_and_deterministic(train, cfg):
    """Shrink weights are in [0, 1], levels finite, and two runs are identical."""
    from ady.route_prior import level_table
    fold = FOLDS[3]
    hist, _ = split(train, fold)
    a, _, ga = level_table(hist, fold.cutoff, cfg)
    b, _, gb = level_table(hist, fold.cutoff, cfg)
    pd.testing.assert_frame_equal(a, b)
    assert ga == gb and a.B.between(0, 1).all() and np.isfinite(a.L).all()
