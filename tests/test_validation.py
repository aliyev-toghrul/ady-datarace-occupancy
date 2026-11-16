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
