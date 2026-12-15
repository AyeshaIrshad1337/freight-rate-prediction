import numpy as np
import pandas as pd

from freight.cleaning import clean_features, daily_market_index, label_outlier_mask


def _frame(**overrides):
    base = {
        "load_id": ["L1"],
        "pickup": ["A"], "delivery": ["B"],
        "pickup_lat": [30.0], "pickup_lon": [-90.0], "delivery_lat": [31.0], "delivery_lon": [-91.0],
        "distance": [150.0], "equipment": ["Dry Van"], "weight": [30_000.0],
        "date": [pd.Timestamp("2025-02-01")], "market_index": [1.0], "quote_signal": [2.0],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_negative_weight_becomes_positive_and_is_flagged():
    out = clean_features(_frame(weight=[-25_000.0]), pd.Series(dtype=float))
    assert out.loc[0, "weight"] == 25_000.0
    assert bool(out.loc[0, "weight_negative"])


def test_weight_at_cap_or_floor_is_flagged_as_clipped():
    df = _frame(weight=[47_500.0, -47_500.0, 5_000.0, 30_000.0],
                **{k: v * 4 for k, v in _frame().drop(columns="weight").to_dict("list").items()})
    out = clean_features(df, pd.Series(dtype=float))
    assert out["weight_clipped"].tolist() == [True, True, True, False]


def test_missing_weight_stays_missing_and_is_flagged():
    out = clean_features(_frame(weight=[np.nan]), pd.Series(dtype=float))
    assert np.isnan(out.loc[0, "weight"])
    assert bool(out.loc[0, "weight_missing"])


def test_missing_market_index_takes_that_days_mean():
    daily = pd.Series({pd.Timestamp("2025-02-01"): 1.234})
    out = clean_features(_frame(market_index=[np.nan]), daily)
    assert out.loc[0, "market_index"] == 1.234
    assert bool(out.loc[0, "market_index_missing"])


def test_present_market_index_is_kept():
    daily = pd.Series({pd.Timestamp("2025-02-01"): 1.234})
    out = clean_features(_frame(market_index=[0.9]), daily)
    assert out.loc[0, "market_index"] == 0.9
    assert not bool(out.loc[0, "market_index_missing"])


def test_distance_at_floor_is_flagged():
    out = clean_features(_frame(distance=[70.0]), pd.Series(dtype=float))
    assert bool(out.loc[0, "distance_at_floor"])


def test_clean_does_not_modify_its_input():
    df = _frame(weight=[-25_000.0])
    clean_features(df, pd.Series(dtype=float))
    assert df.loc[0, "weight"] == -25_000.0


def test_daily_market_index_pools_frames_and_ignores_missing():
    d = pd.Timestamp("2025-02-01")
    a = pd.DataFrame({"date": [d, d], "market_index": [1.0, np.nan]})
    b = pd.DataFrame({"date": [d], "market_index": [2.0]})
    daily = daily_market_index(a, b)
    assert daily[d] == 1.5


def test_label_outlier_mask_finds_exactly_the_planted_rows():
    rng = np.random.default_rng(0)
    n = 400
    distance = rng.uniform(80, 2500, n)
    equipment = rng.choice(["Dry Van", "Reefer", "Flatbed"], n)
    mult = pd.Series(equipment).map({"Dry Van": 1.0, "Reefer": 1.13, "Flatbed": 1.08}).to_numpy()
    rate = 3.0 * distance ** 0.88 * mult * np.exp(rng.normal(0, 0.03, n))
    planted_high = [5, 50, 200]
    planted_low = [7, 99, 333]
    rate[planted_high] *= 3.6
    rate[planted_low] *= 0.27
    df = pd.DataFrame({
        "distance": distance, "equipment": equipment, "posted_rate": rate,
        "market_index": 1.0, "weight": 30_000.0,
        "date": pd.Timestamp("2025-03-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D"),
    })
    mask = label_outlier_mask(df)
    assert sorted(np.flatnonzero(mask.to_numpy())) == sorted(planted_high + planted_low)
