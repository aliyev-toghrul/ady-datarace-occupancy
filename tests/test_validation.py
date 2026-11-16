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


# ---- Phase 3 exp 2: route-pooled day-of-week factor (H12) ----
H12_CFGS = [{"half_life": 56, "prior": "global", "m_level": 10, "dow_pool": True},
            {"half_life": 56, "prior": "route", "m_level": 10, "m_route": 50, "dow_pool": True}]


def test_h12_factor_matches_hand_computation():
    """Synthetic: two daily trains on route R pool their weekday ratios; a weekend train is untouched."""
    from ady.dow_pool import pooled_dow_factor
    rows = []
    for tn, rr in [(1, 2.0), (2, 4.0)]:
        for d in range(7):
            rows += [{"train_n": tn, "dow": d, "r": rr if d == 6 else 0.5}] * 2
    rows += [{"train_n": 9, "dow": 6, "r": 1.0}] * 3
    t = pd.DataFrame(rows)
    f = pooled_dow_factor(t, pd.Series({1: "R", 2: "R", 9: "R"}), mf=5).set_index(["train_n", "dow"]).f
    f_route_sun = (2 * 2.0 + 2 * 4.0 + 5) / (4 + 5)
    assert f[(1, 6)] == pytest.approx((2 * 2.0 + 5 * f_route_sun) / (2 + 5))
    assert f[(9, 6)] == pytest.approx((3 * 1.0 + 5) / (3 + 5))  # B3 formula, not pooled
    assert (9, 0) not in f.index  # weekday it never ran: lookup falls back to 1.0 as in B3


@needs_data
@pytest.mark.parametrize("fold", FOLDS, ids=lambda f: f.name)
def test_h12_leaves_non_daily_trains_exactly_as_b3(train, fold):
    from ady.baselines import _factor, _trip_table
    from ady.dow_pool import daily_trains, pooled_dow_factor
    hist, _ = split(train, fold)
    t = _trip_table(hist)
    daily = set(daily_trains(t))
    assert {731, 732, 733, 734} <= daily and not daily & {709, 710, 71, 72}
    if fold.name == "F4":
        assert {27, 28} <= daily
    b3 = _factor(t, ["train_n", "dow"], "r", 5).set_index(["train_n", "dow"]).f
    h12 = pooled_dow_factor(t, hist.groupby("train_n").route.first(), 5).set_index(["train_n", "dow"]).f
    other = [k for k in b3.index if k[0] not in daily]
    np.testing.assert_array_equal(h12.loc[other].to_numpy(), b3.loc[other].to_numpy())
    assert set(h12.index) - set(b3.index) <= {k for k in h12.index if k[0] in daily}


@needs_data
@pytest.mark.parametrize("cfg", H12_CFGS, ids=["B3+H12", "B5r50+H12"])
@pytest.mark.parametrize("fi", [0, 3], ids=["F1", "F4"])
def test_h12_row_independent_single_row_target_blind_deterministic(train, cfg, fi):
    from ady.route_prior import b5_route_prior
    fold = FOLDS[fi]
    hist, val = split(train, fold)
    full = b5_route_prior(hist, val, fold.cutoff, cfg)
    np.testing.assert_array_equal(b5_route_prior(hist, val, fold.cutoff, cfg), full)
    np.testing.assert_allclose(b5_route_prior(hist, val.iloc[::13], fold.cutoff, cfg), full[::13])
    gq = np.flatnonzero(val.train_n.isin([27, 28]).to_numpy())
    for i in [0, len(val) - 1, *(gq[[0, -1]] if len(gq) else [])]:
        np.testing.assert_allclose(b5_route_prior(hist, val.iloc[[i]], fold.cutoff, cfg), full[[i]])
    blind = val.assign(occupancy=np.random.default_rng(2).permutation(val.occupancy.to_numpy()))
    np.testing.assert_allclose(b5_route_prior(hist, blind, fold.cutoff, cfg), full)


# ---- Phase 3 H13: direction-preserving weekday/weekend pooling ----
H13_CFGS = [{"half_life": 56, "prior": "global", "m_level": 10, "dow_split": True},
            {"half_life": 56, "prior": "route", "m_level": 10, "m_route": 50, "dow_split": True}]


def test_h13_factor_matches_hand_computation_and_keeps_own_weekend_split():
    """Two daily trains with mirrored weekend peaks: the contrast is pooled, the Sat/Sun split is not."""
    from ady.dow_split import split_dow_table
    rows = []
    for tn, (sat, sun) in [(1, (3.0, 1.0)), (2, (1.0, 3.0))]:
        for d in range(7):
            rows += [{"train_n": tn, "dow": d, "r": {5: sat, 6: sun}.get(d, 0.5)}] * 2
    t = pd.DataFrame(rows)
    g = split_dow_table(t, pd.Series({1: "R", 2: "R"}), mf=5).set_index(["train_n", "dow"])
    c_route_we = (2 * (3 + 1 + 1 + 3) + 5) / (8 + 5)
    c1_we = (2 * (3 + 1) + 5 * c_route_we) / (4 + 5)
    s1_sat = (2 * (3.0 / 2.0) + 5) / (2 + 5)
    assert g.loc[(1, 5), "C"] == pytest.approx(c1_we)
    assert g.loc[(1, 5), "S"] == pytest.approx(s1_sat)
    assert g.loc[(1, 5), "f"] == pytest.approx(c1_we * s1_sat)
    assert g.loc[(1, 5), "f"] > g.loc[(1, 6), "f"] and g.loc[(2, 6), "f"] > g.loc[(2, 5), "f"]  # own peaks kept
    c_route_wd = (20 * 0.5 + 5) / (20 + 5)
    assert g.loc[(1, 0), "C"] == pytest.approx((10 * 0.5 + 5 * c_route_wd) / (10 + 5))
    assert g.loc[(1, 0), "S"] == pytest.approx(1.0)


@needs_data
@pytest.mark.parametrize("fold", FOLDS, ids=lambda f: f.name)
def test_h13_non_daily_trains_bit_identical_to_b3_and_cutoff_only(train, fold):
    from ady.baselines import _factor, _trip_table
    from ady.dow_pool import daily_trains
    from ady.dow_split import split_dow_factor
    hist, _ = split(train, fold)
    assert hist.trip_date.max() < pd.Timestamp(fold.cutoff)
    t = _trip_table(hist)
    daily = set(daily_trains(t))
    b3 = _factor(t, ["train_n", "dow"], "r", 5).set_index(["train_n", "dow"]).f
    h13 = split_dow_factor(t, hist.groupby("train_n").route.first(), 5).set_index(["train_n", "dow"]).f
    other = [k for k in b3.index if k[0] not in daily]
    np.testing.assert_array_equal(h13.loc[other].to_numpy(), b3.loc[other].to_numpy())
    # overwriting every label on/after the cutoff must not change any prediction (cutoff discipline)
    from ady.route_prior import b5_route_prior
    _, val = split(train, fold)
    poisoned = train.assign(occupancy=np.where(train.trip_date >= fold.cutoff, 9.0, train.occupancy))
    hist2, val2 = split(poisoned, fold)
    for cfg in H13_CFGS:
        np.testing.assert_array_equal(b5_route_prior(hist2, val2, fold.cutoff, cfg),
                                      b5_route_prior(hist, val, fold.cutoff, cfg))


@needs_data
@pytest.mark.parametrize("cfg", H13_CFGS, ids=["B3+H13", "B5r50+H13"])
@pytest.mark.parametrize("fi", [0, 3], ids=["F1", "F4"])
def test_h13_row_independent_single_row_order_target_blind_deterministic(train, cfg, fi):
    from ady.route_prior import b5_route_prior
    fold = FOLDS[fi]
    hist, val = split(train, fold)
    full = b5_route_prior(hist, val, fold.cutoff, cfg)
    np.testing.assert_array_equal(b5_route_prior(hist, val, fold.cutoff, cfg), full)
    np.testing.assert_allclose(b5_route_prior(hist, val.iloc[::13], fold.cutoff, cfg), full[::13])
    perm = np.random.default_rng(3).permutation(len(val))
    np.testing.assert_allclose(b5_route_prior(hist, val.iloc[perm], fold.cutoff, cfg), full[perm])
    gq = np.flatnonzero(val.train_n.isin([27, 28]).to_numpy())
    for i in [0, len(val) - 1, *(gq[[0, -1]] if len(gq) else [])]:
        np.testing.assert_allclose(b5_route_prior(hist, val.iloc[[i]], fold.cutoff, cfg), full[[i]])
    blind = val.assign(occupancy=np.random.default_rng(4).permutation(val.occupancy.to_numpy()))
    np.testing.assert_allclose(b5_route_prior(hist, blind, fold.cutoff, cfg), full)


# ---- Phase 3 H11: 709/710 reduced-trainset regime ----
H11_CFGS = [{"half_life": 56, "prior": "global", "m_level": 10, "regime": True},
            {"half_life": 56, "prior": "route", "m_level": 10, "m_route": 50, "regime": True}]


def _synthetic_regime_hist(reg_factor):
    rows, i = [], 0
    for month in pd.period_range("2024-07", "2025-12", freq="M"):
        ctrl = 0.6 * (1 + 0.1 * (month.month % 3))          # control moves with "season"
        reg = 0.5 * (1 + 0.1 * (month.month % 3)) * (reg_factor if pd.Period("2025-04", "M") <= month <= pd.Period("2025-11", "M") else 1)
        for tn, occ, n in [(709, reg, 4), (731, ctrl, 12)]:
            for k in range(n):
                i += 1
                rows.append({"trip_id": i, "train_n": tn, "trip_date": month.to_timestamp() + pd.Timedelta(days=k), "occupancy": occ})
    return pd.DataFrame(rows)


def test_h11_rho_recovers_a_known_regime_factor_and_is_one_without_reference():
    from ady.regime import regime_ratio
    h = _synthetic_regime_hist(0.7)
    assert regime_ratio(h) == pytest.approx(0.7)
    assert regime_ratio(_synthetic_regime_hist(1.0)) == pytest.approx(1.0)
    assert regime_ratio(h[h.trip_date < "2025-04-01"]) == 1.0           # no regime months yet
    assert regime_ratio(h[h.trip_date < "2025-05-01"]) == 1.0           # only 1 regime month (< 2)
    assert regime_ratio(h[(h.trip_date >= "2025-04-01") & (h.trip_date < "2025-12-01")]) == 1.0  # no normal months


@needs_data
@pytest.mark.parametrize("cfg", H11_CFGS, ids=["B3+H11", "B5r50+H11"])
def test_h11_is_inert_where_rho_is_undefined(train, cfg):
    """F1 and every cold-start scenario have no regime+normal reference: predictions equal the base."""
    from ady.regime import regime_ratio
    from ady.route_prior import b5_route_prior
    from ady.validation import CS_FOLDS
    base = {k: v for k, v in cfg.items() if k != "regime"}
    for fold in (FOLDS[0], *CS_FOLDS):
        hist, val = split(train, fold)
        assert regime_ratio(hist) == 1.0
        np.testing.assert_array_equal(b5_route_prior(hist, val, fold.cutoff, cfg), b5_route_prior(hist, val, fold.cutoff, base))


@needs_data
@pytest.mark.parametrize("fi", [1, 2, 3], ids=["F3", "F2", "F4"])
def test_h11_target_multiplier_only_on_709_710_inside_window_and_cutoff_safe(train, fi):
    from ady.regime import in_regime, regime_ratio
    from ady.route_prior import b5_route_prior
    fold = FOLDS[fi]
    hist, val = split(train, fold)
    rho = regime_ratio(hist)
    assert 0.5 < rho < 1.0
    cfg = H11_CFGS[0]
    full = b5_route_prior(hist, val, fold.cutoff, cfg)
    # moving a 709/710 row's own date in/out of the window changes only that row, by exactly rho
    m = in_regime(val.train_n, val.trip_date)
    if m.any():
        i = np.flatnonzero(m)[0]
        one = b5_route_prior(hist, val.iloc[[i]], fold.cutoff, cfg)
        np.testing.assert_allclose(one, full[[i]])
    poisoned = train.assign(occupancy=np.where(train.trip_date >= fold.cutoff, 9.0, train.occupancy))
    hist2, val2 = split(poisoned, fold)
    assert regime_ratio(hist2) == rho
    np.testing.assert_array_equal(b5_route_prior(hist2, val2, fold.cutoff, cfg), full)


@needs_data
@pytest.mark.parametrize("cfg", H11_CFGS, ids=["B3+H11", "B5r50+H11"])
@pytest.mark.parametrize("fi", [2, 3], ids=["F2", "F4"])
def test_h11_row_independent_single_row_order_target_blind_deterministic(train, cfg, fi):
    from ady.route_prior import b5_route_prior
    fold = FOLDS[fi]
    hist, val = split(train, fold)
    full = b5_route_prior(hist, val, fold.cutoff, cfg)
    np.testing.assert_array_equal(b5_route_prior(hist, val, fold.cutoff, cfg), full)
    np.testing.assert_allclose(b5_route_prior(hist, val.iloc[::11], fold.cutoff, cfg), full[::11])
    perm = np.random.default_rng(5).permutation(len(val))
    np.testing.assert_allclose(b5_route_prior(hist, val.iloc[perm], fold.cutoff, cfg), full[perm])
    q = np.flatnonzero(val.train_n.isin([709, 710]).to_numpy())
    for i in [0, len(val) - 1, *(q[[0, -1]] if len(q) else [])]:
        np.testing.assert_allclose(b5_route_prior(hist, val.iloc[[i]], fold.cutoff, cfg), full[[i]])
    blind = val.assign(occupancy=np.random.default_rng(6).permutation(val.occupancy.to_numpy()))
    np.testing.assert_allclose(b5_route_prior(hist, blind, fold.cutoff, cfg), full)


# ---- Calendar v2 (final audit A-1, official sosial.gov.az pages) ----
V2_NEW_NONWORK = ["2024-02-07", "2024-11-11", "2025-01-03", "2025-01-20", "2025-01-29", "2025-03-10",
                  "2025-06-16", "2025-11-10", "2025-11-11", "2026-01-20", "2026-03-09", "2026-05-11"]


@pytest.mark.parametrize("d", V2_NEW_NONWORK)
def test_calendar_v2_verified_rest_days_are_nonwork_and_v1_frozen(d):
    v2, v1 = calendar_table(), calendar_table(version="v1")
    assert v2.loc[d].nonwork
    assert not v1.loc[d].nonwork  # v1 stays exactly the historical encoding


def test_calendar_v2_holiday_vs_election_vs_workday_semantics():
    c = calendar_table()
    assert c.loc["2025-01-20"].holiday and c.loc["2024-01-20"].holiday and c.loc["2026-01-20"].holiday
    for d in ("2024-02-07", "2025-01-29"):  # election days: non-working, not holidays
        assert c.loc[d].nonwork and not c.loc[d].holiday
    assert not c.loc["2024-01-07"].nonwork  # Sunday made a working day
    assert calendar_table(version="v1").loc["2024-01-07"].nonwork
    assert not c.loc["2024-12-23"].nonwork  # provisional placeholder only, not a rest day


@pytest.mark.parametrize("a,b,n", [("2025-03-08", "2025-03-10", 3), ("2025-11-08", "2025-11-11", 4),
                                   ("2026-03-07", "2026-03-09", 3), ("2026-05-09", "2026-05-11", 3),
                                   ("2025-06-14", "2025-06-16", 3), ("2025-01-18", "2025-01-20", 3)])
def test_calendar_v2_new_long_blocks(a, b, n):
    c = calendar_table()
    blk = c.loc[a:b]
    assert blk.nonwork.all() and (blk.block_len == n).all()
    assert blk.daytype.iloc[0] == "long_first" and blk.daytype.iloc[-1] == "long_last"
    before, after = pd.Timestamp(a) - pd.Timedelta(days=1), pd.Timestamp(b) + pd.Timedelta(days=1)
    assert not c.loc[before].nonwork and not c.loc[after].nonwork
    assert c.loc[after].daytype == "post_long" and c.loc[before].daytype == "pre_long"


def test_calendar_v2_changes_nothing_outside_the_verified_dates_and_neighbours():
    v2, v1 = calendar_table(), calendar_table(version="v1")
    changed = v2.index[(v2.nonwork != v1.nonwork) | (v2.holiday != v1.holiday)]
    expected = set(pd.DatetimeIndex(V2_NEW_NONWORK + ["2024-01-07", "2024-01-20"]))  # 2024-01-20: holiday flag on a Saturday
    assert set(changed) == expected


@needs_data
def test_calendar_v1_reproduces_historical_champion_score(train):
    """Old ledger rows stay reproducible: B3_h56 on F1 with calendar v1 = ledger E008 (0.12381)."""
    import ady.baselines as bl
    from ady.metric import weighted_rmse
    saved = bl._CAL
    try:
        bl._CAL = calendar_table(version="v1")
        hist, val = split(train, FOLDS[0])
        p = np.clip(bl.b3_level_profile(hist, val, FOLDS[0].cutoff, {"half_life": 56}), 0, None)
        assert weighted_rmse(val.occupancy, p, val.n_segments) == pytest.approx(0.12381, abs=6e-6)
    finally:
        bl._CAL = saved


# ---- Phase 3 H11b: regime correction, network prior on the uncorrected scale ----
H11B = {"half_life": 56, "prior": "global", "m_level": 10, "regime": True, "regime_glob": "raw"}


@needs_data
@pytest.mark.parametrize("fold", FOLDS, ids=lambda f: f.name)
def test_h11b_unaffected_trains_bit_identical_to_b3(train, fold):
    from ady.route_prior import b5_route_prior, level_table
    hist, val = split(train, fold)
    b3 = MODELS["B3"](hist, val, fold.cutoff, {"half_life": 56})
    h11b = b5_route_prior(hist, val, fold.cutoff, H11B)
    other = ~val.train_n.isin([709, 710]).to_numpy()
    np.testing.assert_array_equal(h11b[other], b3[other])
    _, _, g_b = level_table(hist, fold.cutoff, H11B)
    _, _, g_3 = level_table(hist, fold.cutoff, {"half_life": 56, "prior": "global", "m_level": 10})
    assert g_b == g_3  # network prior on the uncorrected scale


@needs_data
@pytest.mark.parametrize("fi", [1, 2, 3], ids=["F3", "F2", "F4"])
def test_h11b_formula_and_cutoff_safety(train, fi):
    """709/710 level = (S_corrected + 10*glob_raw)/(W + 10); poisoning post-cutoff labels changes nothing."""
    from ady.route_prior import _decay, _trip_levels, b5_route_prior, level_table
    fold = FOLDS[fi]
    hist, val = split(train, fold)
    tr, _, glob = level_table(hist, fold.cutoff, H11B)
    t, _, _ = _trip_levels(hist, 5, True, regime=True)
    w = _decay(t.trip_date, fold.cutoff, 56)
    assert glob == pytest.approx(float((w * t.level_raw).sum() / w.sum()), rel=1e-12)
    for tn in (709, 710):
        m = (t.train_n == tn).to_numpy()
        expect = ((w[m] * t.level[m]).sum() + 10 * glob) / (w[m].sum() + 10)
        assert tr.loc[tn, "L"] == pytest.approx(expect, rel=1e-12)
    poisoned = train.assign(occupancy=np.where(train.trip_date >= fold.cutoff, 9.0, train.occupancy))
    h2, v2 = split(poisoned, fold)
    np.testing.assert_array_equal(b5_route_prior(h2, v2, fold.cutoff, H11B), b5_route_prior(hist, val, fold.cutoff, H11B))


@needs_data
def test_h11b_inert_where_rho_undefined_and_rejects_route_prior(train):
    from ady.route_prior import b5_route_prior
    from ady.validation import CS_FOLDS
    for fold in (FOLDS[0], *CS_FOLDS):
        hist, val = split(train, fold)
        np.testing.assert_array_equal(b5_route_prior(hist, val, fold.cutoff, H11B),
                                      MODELS["B3"](hist, val, fold.cutoff, {"half_life": 56}))
    hist, val = split(train, FOLDS[3])
    with pytest.raises(AssertionError):
        b5_route_prior(hist, val, FOLDS[3].cutoff, H11B | {"prior": "route", "m_route": 50})


@needs_data
@pytest.mark.parametrize("fi", [2, 3], ids=["F2", "F4"])
def test_h11b_row_independent_single_row_order_target_blind_deterministic(train, fi):
    from ady.route_prior import b5_route_prior
    fold = FOLDS[fi]
    hist, val = split(train, fold)
    full = b5_route_prior(hist, val, fold.cutoff, H11B)
    np.testing.assert_array_equal(b5_route_prior(hist, val, fold.cutoff, H11B), full)
    np.testing.assert_allclose(b5_route_prior(hist, val.iloc[::11], fold.cutoff, H11B), full[::11])
    perm = np.random.default_rng(7).permutation(len(val))
    np.testing.assert_allclose(b5_route_prior(hist, val.iloc[perm], fold.cutoff, H11B), full[perm])
    q = np.flatnonzero(val.train_n.isin([709, 710]).to_numpy())
    for i in [0, len(val) - 1, *(q[[0, -1]] if len(q) else [])]:
        np.testing.assert_allclose(b5_route_prior(hist, val.iloc[[i]], fold.cutoff, H11B), full[[i]])
    blind = val.assign(occupancy=np.random.default_rng(8).permutation(val.occupancy.to_numpy()))
    np.testing.assert_allclose(b5_route_prior(hist, blind, fold.cutoff, H11B), full)
