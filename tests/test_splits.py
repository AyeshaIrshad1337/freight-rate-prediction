import numpy as np
import pandas as pd

from freight.splits import cold_city_split, holdout_split, rolling_origin_folds


def _df():
    dates = pd.date_range("2025-01-01", "2025-10-31", freq="D")
    rng = np.random.default_rng(1)
    cities = [f"C{i}" for i in range(20)]
    n = len(dates) * 5
    return pd.DataFrame({
        "date": np.repeat(dates, 5),
        "pickup": rng.choice(cities, n),
        "delivery": rng.choice(cities, n),
    })


def test_rolling_origin_folds_train_strictly_before_test_month():
    df = _df()
    folds = rolling_origin_folds(df["date"], ("2025-07", "2025-08"))
    assert len(folds) == 2
    for (train_idx, test_idx), month in zip(folds, ("2025-07", "2025-08")):
        train_dates, test_dates = df.loc[train_idx, "date"], df.loc[test_idx, "date"]
        assert train_dates.max() < test_dates.min()
        assert (test_dates.dt.strftime("%Y-%m") == month).all()
        # expanding window: every row before the test month is used for training
        assert len(train_idx) == int((df["date"] < pd.Timestamp(month + "-01")).sum())


def test_holdout_split():
    df = _df()
    train_idx, test_idx = holdout_split(df["date"], "2025-09-01")
    assert df.loc[train_idx, "date"].max() < pd.Timestamp("2025-09-01")
    assert df.loc[test_idx, "date"].min() >= pd.Timestamp("2025-09-01")
    assert len(train_idx) + len(test_idx) == len(df)


def test_cold_city_split_keeps_held_out_cities_out_of_training():
    df = _df()
    train_idx, test_idx, cities = cold_city_split(df, "2025-09-01", n_cities=4, seed=3)
    assert len(cities) == 4
    train, test = df.loc[train_idx], df.loc[test_idx]
    assert not train["pickup"].isin(cities).any()
    assert not train["delivery"].isin(cities).any()
    assert (test["pickup"].isin(cities) | test["delivery"].isin(cities)).all()
    assert train["date"].max() < pd.Timestamp("2025-09-01") <= test["date"].min()
