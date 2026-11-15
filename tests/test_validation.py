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
