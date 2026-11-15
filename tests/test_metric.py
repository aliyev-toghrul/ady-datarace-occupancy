import math

import numpy as np
import pandas as pd
import pytest

from ady.metric import weighted_rmse
from ady.submission import validate_submission


def test_official_worked_example():
    # Trip A: 2 segments, y=1, pred=0. Trip B: 1 segment, y=1, pred=1. Expected sqrt(0.5).
    score = weighted_rmse([1, 1, 1], [0, 0, 1], [2, 2, 1])
    assert score == pytest.approx(math.sqrt(0.5), abs=1e-12)


def test_each_trip_weighs_one():
    # A 10-segment trip with uniform error e and a 1-segment perfect trip -> sqrt(e^2 / 2).
    y = np.r_[np.ones(10), 1.0]
    p = np.r_[np.full(10, 0.7), 1.0]
    n = np.r_[np.full(10, 10), 1]
    assert weighted_rmse(y, p, n) == pytest.approx(math.sqrt(0.09 / 2))


def test_negative_predictions_scored_as_zero():
    assert weighted_rmse([0.2], [-5.0], [1]) == pytest.approx(0.2)


def test_values_above_one_allowed():
    assert weighted_rmse([1.3], [1.3], [1]) == 0.0


@pytest.mark.parametrize("bad", [[np.nan], [np.inf]])
def test_rejects_nonfinite(bad):
    with pytest.raises(ValueError):
        weighted_rmse([1.0], bad, [1])


def test_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        weighted_rmse([1.0, 2.0], [1.0], [1, 1])


def test_submission_gate():
    ids = pd.Series(["a", "b", "c"])
    ok = pd.DataFrame({"id": ["c", "a", "b"], "occupancy": [0.1, 0.0, 1.4]})
    assert validate_submission(ok, ids) == []
    bad = pd.DataFrame({"id": ["a", "a", "x"], "occupancy": [0.1, None, -1]})
    errs = " ".join(validate_submission(bad, ids))
    assert "duplicate" in errs and "missing" in errs and "not in test" in errs and "NaN" in errs
    wrong_cols = pd.DataFrame({"occupancy": [0.1], "id": ["a"]})
    assert "columns" in validate_submission(wrong_cols, ids)[0]
