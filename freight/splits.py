"""Time-ordered splits. Every split tests on dates later than it trains on,
because the loads to predict (Nov-Dec) come after all the training data."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_origin_folds(dates: pd.Series, test_months) -> list[tuple[pd.Index, pd.Index]]:
    """Expanding window: train on everything before the test month, test on that month."""
    folds = []
    month = dates.dt.strftime("%Y-%m")
    for m in test_months:
        start = pd.Timestamp(f"{m}-01")
        train_idx = dates.index[dates < start]
        test_idx = dates.index[month == m]
        folds.append((train_idx, test_idx))
    return folds


def holdout_split(dates: pd.Series, start) -> tuple[pd.Index, pd.Index]:
    start = pd.Timestamp(start)
    return dates.index[dates < start], dates.index[dates >= start]


def cold_city_split(df: pd.DataFrame, start, n_cities: int, seed: int):
    """Hold out `n_cities` random cities: training never sees a load touching them,
    and the test set is the later loads that do touch them."""
    rng = np.random.default_rng(seed)
    all_cities = np.array(sorted(set(df["pickup"]) | set(df["delivery"])))
    cities = sorted(rng.choice(all_cities, n_cities, replace=False).tolist())
    touches = df["pickup"].isin(cities) | df["delivery"].isin(cities)
    start = pd.Timestamp(start)
    train_idx = df.index[(df["date"] < start) & ~touches]
    test_idx = df.index[(df["date"] >= start) & touches]
    return train_idx, test_idx, cities
