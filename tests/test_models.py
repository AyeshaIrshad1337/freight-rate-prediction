import numpy as np
import pandas as pd
import pytest

from freight.features import FEATURES
from freight.models import TIME_FEATURE, TrendWrapper, inner_split, make_model, resolve_device


FAST = {
    "ridge": {}, "rpm_table": {},
    "lightgbm": {"n_estimators": 600, "learning_rate": 0.1},
    "xgboost": {"n_estimators": 600, "learning_rate": 0.1},
    "catboost": {"iterations": 600, "learning_rate": 0.15, "depth": 6},
}


def _calendar(X):
    """Calendar columns consistent with days_since_origin, as build_features makes them."""
    date = pd.Timestamp("2025-01-01") + pd.to_timedelta(X[TIME_FEATURE], unit="D")
    period = date.dt.to_period("Q")
    X["day_of_month"] = date.dt.day
    X["day_of_quarter"] = (date - period.dt.start_time).dt.days
    X["days_to_quarter_end"] = (period.dt.end_time.dt.normalize() - date).dt.days
    X["day_of_week"] = date.dt.dayofweek


def _synthetic(n=3000, drift_per_day=0.0, seed=0):
    """Rates built from a known formula, so a working model must recover it closely."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES if c != "equipment"})
    X["distance"] = rng.uniform(80, 2500, n)
    X["log_distance"] = np.log(X["distance"])
    X["market_index"] = rng.uniform(0.8, 1.4, n)
    X["weight"] = rng.uniform(5000, 47500, n)
    X[TIME_FEATURE] = rng.integers(0, 300, n)
    _calendar(X)
    X["equipment"] = pd.Categorical(rng.choice(["Dry Van", "Reefer", "Flatbed"], n),
                                    categories=["Dry Van", "Reefer", "Flatbed"])
    eq = X["equipment"].map({"Dry Van": 0.0, "Reefer": 0.12, "Flatbed": 0.08}).astype(float)
    y = (1.3 + 0.87 * X["log_distance"] + eq + 0.13 * X["market_index"] + drift_per_day * X[TIME_FEATURE]
         + rng.normal(0, 0.02, n)).to_numpy()
    return X[FEATURES], y


def test_resolve_device_rejects_unknown():
    with pytest.raises(ValueError):
        resolve_device("tpu")
    assert resolve_device("cpu") == "cpu"


def test_inner_split_holds_out_the_latest_days():
    X, _ = _synthetic()
    a, b = inner_split(X)
    assert X.loc[a, TIME_FEATURE].max() < X.loc[b, TIME_FEATURE].min()
    assert 0.1 < b.mean() < 0.2


@pytest.mark.parametrize("family", ["ridge", "lightgbm", "xgboost", "catboost"])
def test_models_recover_a_known_formula(family):
    X, y = _synthetic()
    train, test = slice(0, 2500), slice(2500, None)
    model = make_model(family, device="cpu", trend="feature", **FAST[family])
    model.fit(X.iloc[train], y[train])
    pred = model.predict(X.iloc[test])
    mae_pct = np.mean(np.abs(np.exp(pred) - np.exp(y[test])) / np.exp(y[test]))
    assert mae_pct < 0.04, f"{family}: {mae_pct:.3f}"


def test_rate_per_mile_table_is_the_weakest_but_sane():
    X, y = _synthetic()
    model = make_model("rpm_table", trend="none").fit(X.iloc[:2500], y[:2500])
    mae_pct = np.mean(np.abs(np.exp(model.predict(X.iloc[2500:])) - np.exp(y[2500:])) / np.exp(y[2500:]))
    assert mae_pct < 0.15


def test_linear_trend_recovers_a_planted_drift():
    X, y = _synthetic(drift_per_day=0.0002)
    slope = TrendWrapper._slope(X, y)
    assert slope == pytest.approx(0.0002, abs=0.00003)


def test_drift_slope_is_not_pulled_by_a_quarter_end_rise():
    # Window ends on June 30, at the top of a +3% last-month rise: a plain time regression
    # reads the rise as drift. The slope must stay near the planted 0.0002 a day.
    X, y = _synthetic(n=6000, drift_per_day=0.0002, seed=3)
    X[TIME_FEATURE] = np.random.default_rng(3).integers(0, 181, len(X))
    _calendar(X)
    y = 1.3 + 0.87 * X["log_distance"].to_numpy() + 0.13 * X["market_index"].to_numpy() \
        + 0.0002 * X[TIME_FEATURE].to_numpy() + 0.03 * (X["days_to_quarter_end"] <= 30).to_numpy() \
        + np.random.default_rng(4).normal(0, 0.02, len(X))
    assert TrendWrapper._slope(X, y) == pytest.approx(0.0002, abs=0.00003)


def test_linear_trend_extrapolates_beyond_training_dates():
    X, y = _synthetic(drift_per_day=0.0004, n=4000)
    early = (X[TIME_FEATURE] < 240).to_numpy()
    late = ~early
    flat = make_model("lightgbm", trend="feature", **FAST["lightgbm"]).fit(X[early], y[early])
    linear = make_model("lightgbm", trend="linear", **FAST["lightgbm"]).fit(X[early], y[early])
    # Days 240-299 sit on average 30 days past the last training day, so a model that holds
    # the last level flat under-predicts by about 0.0004 * 30 = 0.012 on the log scale.
    bias_flat = np.mean(flat.predict(X[late]) - y[late])
    bias_linear = np.mean(linear.predict(X[late]) - y[late])
    assert bias_flat < -0.008
    assert abs(bias_linear) < 0.004


def test_trend_none_hides_time_from_the_model():
    model = make_model("lightgbm", trend="none")
    assert TIME_FEATURE not in model.model.columns()
    assert TIME_FEATURE in make_model("lightgbm", trend="feature").model.columns()


@pytest.mark.parametrize("family", ["ridge", "lightgbm"])
def test_predictions_ignore_quote_signal(family):
    # quote_signal flips sign by month and is noise in Nov-Dec (plan H9): even when it carries
    # the rate in training, a model must not move when it changes.
    X, y = _synthetic(n=2000, seed=5)
    X = X.assign(quote_signal=y + np.random.default_rng(6).normal(0, 0.01, len(X)))
    model = make_model(family, device="cpu", trend="linear", **FAST[family]).fit(X, y)
    shuffled = X.assign(quote_signal=np.random.default_rng(7).permutation(X["quote_signal"].to_numpy()))
    np.testing.assert_allclose(model.predict(X), model.predict(shuffled))
