"""Feature building.

No city identifiers are used: 8 validation cities never appear in training, so
geography enters through coordinates, which every city has. No month or
day-of-year feature either: November and December never appear in training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from freight import config

EARTH_RADIUS_MILES = 3958.8

# quote_signal is left out on purpose: its link to rate per mile flips sign from month to
# month and it is noise in August, November and December (docs/plan.md, H9).
NUMERIC_FEATURES = [
    "distance", "log_distance", "haversine", "road_factor",
    "weight", "weight_missing", "weight_clipped",
    "market_index", "market_index_day", "market_index_dev",
    "market_index_roll7", "market_index_roll28",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "delta_lat", "delta_lon", "bearing",
    "day_of_week", "day_of_month", "day_of_quarter", "days_to_quarter_end",
    "days_since_origin",
]
CATEGORICAL_FEATURES = ["equipment"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def haversine_miles(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(a))


def bearing_degrees(lat1, lon1, lat2, lon2):
    """Initial compass bearing from point 1 to point 2, 0-360 degrees."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlmb = np.radians(np.asarray(lon2) - np.asarray(lon1))
    x = np.sin(dlmb) * np.cos(p2)
    y = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dlmb)
    return np.degrees(np.arctan2(x, y)) % 360


def city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon), from both ends of every load. Each city must have one position."""
    parts = []
    for f in frames:
        for end in ("pickup", "delivery"):
            if end in f.columns and f"{end}_lat" in f.columns:
                parts.append(f[[end, f"{end}_lat", f"{end}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    rows = pd.concat(parts, ignore_index=True).drop_duplicates()
    conflicts = rows["city"][rows["city"].duplicated()].unique()
    if len(conflicts):
        raise ValueError(f"cities with more than one position: {sorted(conflicts)}")
    return rows.set_index("city").sort_index()


def build_features(df: pd.DataFrame, daily_index: pd.Series) -> pd.DataFrame:
    """Model inputs from a cleaned frame (see cleaning.clean_features)."""
    full_days = pd.date_range(daily_index.index.min(), daily_index.index.max(), freq="D") if len(daily_index) else []
    daily = daily_index.reindex(full_days).interpolate(limit_direction="both") if len(daily_index) else daily_index
    roll7 = daily.rolling(7, min_periods=1).mean()
    roll28 = daily.rolling(28, min_periods=1).mean()

    X = pd.DataFrame(index=df.index)
    X["distance"] = df["distance"].astype(float)
    X["log_distance"] = np.log(X["distance"])
    X["haversine"] = haversine_miles(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    X["road_factor"] = X["distance"] / X["haversine"].clip(lower=1.0)
    X["weight"] = df["weight"].astype(float)
    X["weight_missing"] = df["weight_missing"].astype(int)
    X["weight_clipped"] = df["weight_clipped"].astype(int)
    X["market_index"] = df["market_index"].astype(float)
    X["market_index_day"] = df["date"].map(daily).astype(float)
    X["market_index_dev"] = X["market_index"] - X["market_index_day"]
    X["market_index_roll7"] = df["date"].map(roll7).astype(float)
    X["market_index_roll28"] = df["date"].map(roll28).astype(float)
    for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
        X[col] = df[col].astype(float)
    X["delta_lat"] = X["delivery_lat"] - X["pickup_lat"]
    X["delta_lon"] = X["delivery_lon"] - X["pickup_lon"]
    X["bearing"] = bearing_degrees(df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"])
    X["day_of_week"] = df["date"].dt.dayofweek
    # Rates rise over the last weeks of each quarter (see docs/plan.md, H8), so the
    # position in the quarter is a feature. December sits at the end of Q4.
    quarter_start = df["date"].dt.to_period("Q").dt.start_time
    quarter_end = df["date"].dt.to_period("Q").dt.end_time.dt.normalize()
    X["day_of_month"] = df["date"].dt.day
    X["day_of_quarter"] = (df["date"] - quarter_start).dt.days
    X["days_to_quarter_end"] = (quarter_end - df["date"]).dt.days
    X["days_since_origin"] = (df["date"] - pd.Timestamp(config.TIME_ORIGIN)).dt.days
    X["equipment"] = pd.Categorical(df["equipment"], categories=list(config.EQUIPMENT_TYPES))
    return X[FEATURES]


def december_frame(december: pd.DataFrame, validation: pd.DataFrame, cities: pd.DataFrame) -> pd.DataFrame:
    """Give the fixed December lane the inputs the model needs.

    Coordinates come from the city table. `market_index` and `quote_signal` are
    the means of that date's rows in validation.csv: inputs, not labels. A date
    with no observed index stays missing and is filled by cleaning from the daily series.
    """
    out = december.copy()
    for end in ("pickup", "delivery"):
        out[f"{end}_lat"] = out[end].map(cities["lat"])
        out[f"{end}_lon"] = out[end].map(cities["lon"])
    by_day = validation.groupby("date")[["market_index", "quote_signal"]].mean()
    out["market_index"] = out["date"].map(by_day["market_index"])
    out["quote_signal"] = out["date"].map(by_day["quote_signal"])
    return out
