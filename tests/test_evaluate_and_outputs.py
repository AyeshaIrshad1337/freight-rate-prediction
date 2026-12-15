import numpy as np
import pandas as pd
import pytest

import score
from freight.evaluate import metrics
from freight.outputs import fill_december, write_validation_predictions


def test_metrics_on_hand_computed_values():
    m = metrics(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert m["mae"] == pytest.approx(15.0)
    assert m["rmse"] == pytest.approx(np.sqrt((10**2 + 20**2) / 2))
    assert m["mape"] == pytest.approx(0.10)
    assert m["bias_pct"] == pytest.approx(0.0)
    assert m["n"] == 2


def test_validation_predictions_pass_the_scorer(tmp_path):
    ids = [f"TE-{i:06d}" for i in range(1, 12_001)]
    template = pd.DataFrame({"load_id": ids, "predicted_rate": np.nan})
    preds = pd.Series(np.linspace(100, 5000, 12_000), index=ids[::-1])  # deliberately out of order
    path = tmp_path / "validation_predictions.csv"
    write_validation_predictions(template, preds, path)
    written = pd.read_csv(path)
    score.validate_predictions(written)  # raises SystemExit on any problem
    assert written.loc[0, "load_id"] == "TE-000001"
    assert written.loc[0, "predicted_rate"] == pytest.approx(5000.0)


def test_write_validation_predictions_refuses_missing_ids(tmp_path):
    template = pd.DataFrame({"load_id": ["TE-000001", "TE-000002"], "predicted_rate": np.nan})
    with pytest.raises(ValueError):
        write_validation_predictions(template, pd.Series([1.0], index=["TE-000001"]), tmp_path / "x.csv")


def test_filled_december_passes_the_scorer(tmp_path):
    dates = pd.date_range("2025-12-01", "2025-12-31")
    dec = pd.DataFrame({
        "pickup": "Lexington", "delivery": "Fort Wayne", "distance": 360, "equipment": "Dry Van",
        "weight": 32000, "date": dates.strftime("%Y-%m-%d"), "predicted_rate": [np.nan] * 30 + [" "],
    })
    path = tmp_path / "december_chart_inputs.csv"
    fill_december(dec, np.linspace(800, 900, 31), path)
    written = pd.read_csv(path)
    result = score.validate_december(written)
    assert len(result) == 31
    assert result["predicted_rate"].iloc[0] == pytest.approx(800.0)
