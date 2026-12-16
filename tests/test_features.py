import numpy as np
import pandas as pd
import pytest

from freight.features import (
    FEATURES, bearing_degrees, build_features, city_table, december_frame, haversine_miles,
)


def test_haversine_new_york_to_los_angeles():
    # Great-circle distance NYC -> LA is about 2,445 miles.
    d = haversine_miles(40.7128, -74.0060, 34.0522, -118.2437)
    assert abs(d - 2445) < 6


def test_haversine_zero_for_same_point():
    assert haversine_miles(35.0, -90.0, 35.0, -90.0) == pytest.approx(0.0, abs=1e-9)


def test_bearing_north_and_east():
    assert bearing_degrees(0.0, 0.0, 1.0, 0.0) == pytest.approx(0.0, abs=1e-6)
    assert bearing_degrees(0.0, 0.0, 0.0, 1.0) == pytest.approx(90.0, abs=1e-6)


def _loads():
    return pd.DataFrame({
        "pickup": ["A", "B"], "delivery": ["B", "C"],
        "pickup_lat": [30.0, 31.0], "pickup_lon": [-90.0, -91.0],
        "delivery_lat": [31.0, 32.0], "delivery_lon": [-91.0, -92.0],
    })


def test_city_table_collects_both_ends():
    cities = city_table(_loads())
    assert cities.loc["A", "lat"] == 30.0
    assert cities.loc["C", "lon"] == -92.0
    assert sorted(cities.index) == ["A", "B", "C"]


def test_city_table_rejects_conflicting_coordinates():
    df = _loads()
    df.loc[1, "pickup_lat"] = 99.0  # B appears with two latitudes
    with pytest.raises(ValueError, match="B"):
        city_table(df)


def _clean_rows():
    return pd.DataFrame({
        "pickup_lat": [30.0], "pickup_lon": [-90.0], "delivery_lat": [31.0], "delivery_lon": [-91.0],
        "distance": [150.0], "equipment": ["Reefer"], "weight": [np.nan],
        "weight_clipped": [False], "weight_missing": [True],
        "date": [pd.Timestamp("2025-01-11")], "market_index": [1.1], "quote_signal": [2.0],
    })


def test_build_features_columns_and_values():
    daily = pd.Series({pd.Timestamp("2025-01-10"): 0.9, pd.Timestamp("2025-01-11"): 1.0})
    X = build_features(_clean_rows(), daily)
    assert list(X.columns) == FEATURES
    assert X.loc[0, "days_since_origin"] == 10
    assert X.loc[0, "log_distance"] == pytest.approx(np.log(150.0))
    assert X.loc[0, "market_index_day"] == 1.0
    assert X.loc[0, "market_index_dev"] == pytest.approx(0.1)
    assert X.loc[0, "market_index_roll7"] == pytest.approx(0.95)
    assert X.loc[0, "equipment"] == "Reefer"
    assert np.isnan(X.loc[0, "weight"])


def test_december_frame_fills_coordinates_and_daily_market_inputs():
    dec = pd.DataFrame({
        "pickup": ["A"] * 2, "delivery": ["C"] * 2, "distance": [360.0] * 2,
        "equipment": ["Dry Van"] * 2, "weight": [32_000.0] * 2,
        "date": pd.to_datetime(["2025-12-01", "2025-12-02"]), "predicted_rate": [np.nan] * 2,
    })
    validation = pd.DataFrame({
        "date": pd.to_datetime(["2025-12-01", "2025-12-01", "2025-12-02"]),
        "market_index": [0.9, 1.1, np.nan],
        "quote_signal": [2.0, 2.2, 1.8],
    })
    out = december_frame(dec, validation, city_table(_loads()))
    assert out.loc[0, "pickup_lat"] == 30.0 and out.loc[0, "delivery_lon"] == -92.0
    assert out.loc[0, "market_index"] == pytest.approx(1.0)
    assert out.loc[0, "quote_signal"] == pytest.approx(2.1)
    assert np.isnan(out.loc[1, "market_index"])  # filled later by cleaning from the daily series


def test_calendar_position_features():
    daily = pd.Series({pd.Timestamp("2025-01-11"): 1.0, pd.Timestamp("2025-12-31"): 1.0})
    rows = pd.concat([_clean_rows(), _clean_rows().assign(date=pd.Timestamp("2025-12-31"))], ignore_index=True)
    X = build_features(rows, daily)
    # Jan 11: 10 days into Q1, 79 days before Mar 31
    assert X.loc[0, "day_of_quarter"] == 10
    assert X.loc[0, "days_to_quarter_end"] == 79
    assert X.loc[0, "day_of_month"] == 11
    # Dec 31: last day of Q4 (Oct 1 is day 0)
    assert X.loc[1, "day_of_quarter"] == 91
    assert X.loc[1, "days_to_quarter_end"] == 0
