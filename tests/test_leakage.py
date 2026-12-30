"""The checks that decide whether any reported number can be trusted."""
import numpy as np
import pandas as pd
import pytest

from src.config import CANDIDATE_GROUPS, FEATURES
from src.features.build import FoldState, build_features, panel
from src.features.legacy import LEGACY_FEATURES, legacy_table
from src.models.split import folds, test_window

COUNTS = ["crime_count", "violent_crime_count", "property_crime_count", "drug_crime_count"]
DAY = pd.Timestamp("2022-06-15")


def corrupt(daily, first_day):
    """Same frame with absurd counts from `first_day` on."""
    out = daily.copy()
    out.loc[out["date"] >= first_day, COUNTS] = 9999
    return out


@pytest.mark.parametrize("horizon", [1, 8])
def test_features_ignore_unpublished_days(data, horizon):
    state = FoldState.fit(data.daily, data.weather, "2022-01-31")
    cols = FEATURES + CANDIDATE_GROUPS["anomaly"]

    def row(daily):
        return state.apply(build_features(daily, data.weather, data.adjacency, horizon, dates=[DAY], with_candidates=True))[cols]
    clean = row(data.daily)
    # Everything after day - horizon may change without any effect...
    pd.testing.assert_frame_equal(clean, row(corrupt(data.daily, DAY - pd.Timedelta(days=horizon - 1))))
    # ...and the last published day must matter, or the test proves nothing.
    assert not np.allclose(clean, row(corrupt(data.daily, DAY - pd.Timedelta(days=horizon))))


@pytest.mark.parametrize("horizon", [1, 8])
def test_legacy_features_ignore_unpublished_days(data, horizon):
    def row(daily):
        t = legacy_table(daily, data.weather, horizon)
        return t.loc[t["date"] == DAY, LEGACY_FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(row(data.daily), row(corrupt(data.daily, DAY - pd.Timedelta(days=horizon - 1))))
    assert not np.allclose(row(data.daily), row(corrupt(data.daily, DAY - pd.Timedelta(days=horizon))))


def test_horizon_zero_is_rejected(data):
    with pytest.raises(ValueError, match="horizon"):
        build_features(data.daily, data.weather, data.adjacency, 0)


def test_fold_state_sees_training_days_only(data):
    end = "2022-06-30"
    weather = data.weather.copy()
    weather.loc[weather["date"] > end, ["TMAX", "TMIN"]] = 500.0
    a, b = FoldState.fit(data.daily, data.weather, end), FoldState.fit(corrupt(data.daily, "2022-07-01"), weather, end)
    for name in ("threshold", "area_rate", "area_mean", "area_dispersion"):
        pd.testing.assert_series_equal(getattr(a, name), getattr(b, name))
    np.testing.assert_allclose(a.climatology, b.climatology)


def test_threshold_window_stops_at_configured_date(data):
    late = FoldState.fit(data.daily, data.weather, "2023-12-31")
    assert late.threshold_end == pd.Timestamp("2022-12-31")
    expected = data.daily[data.daily["date"] <= "2022-12-31"].groupby("community_area")["crime_count"].quantile(0.75)
    np.testing.assert_allclose(late.threshold, expected)


@pytest.mark.parametrize("horizon", [1, 8])
def test_windows_are_chronological_and_do_not_touch_test_years(horizon):
    test = test_window(horizon)
    assert (test.val_start - test.train_end).days == horizon
    previous_end = None
    for w in folds(horizon):
        # Labels newer than this are not published yet on the first validation day.
        assert (w.val_start - w.train_end).days == horizon
        assert w.val_start <= w.val_end < test.val_start
        assert previous_end is None or w.val_start > previous_end
        previous_end = w.val_end


def test_split_keeps_order(data):
    x = data.table(1)
    for w in folds(1):
        train, val = w.split(x)
        assert train["date"].max() < val["date"].min()


def test_gru_ignores_unpublished_days(data):
    pytest.importorskip("torch")
    from src.models.gru import GRUModel
    x = data.table(8)
    state = FoldState.fit(data.daily, data.weather, "2022-01-31")
    x = state.apply(x)
    train, row = x[x["date"] <= "2022-01-31"], x[x["date"] == DAY]
    mu = [GRUModel(8).fit(train, panel(d), state.threshold).predict(row)[0]
          for d in (data.daily, corrupt(data.daily, DAY - pd.Timedelta(days=7)))]
    np.testing.assert_allclose(mu[0], mu[1])


def test_grid_with_a_missing_day_is_rejected(data):
    with pytest.raises(ValueError, match="incomplete"):
        panel(data.daily.drop(data.daily.index[5]))
