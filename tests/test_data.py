import pandas as pd
import pytest

from freight.data import resolve_path, load_train


def test_resolve_prefers_readme_name(tmp_path):
    (tmp_path / "train_test.csv").write_text("a\n1\n")
    (tmp_path / "train-test.csv").write_text("a\n2\n")
    assert resolve_path(tmp_path, "train_test").name == "train_test.csv"


def test_resolve_falls_back_to_hyphenated_name(tmp_path):
    (tmp_path / "validation-predictions-template.csv").write_text("a\n1\n")
    assert resolve_path(tmp_path, "validation_predictions_template").name == "validation-predictions-template.csv"


def test_resolve_raises_when_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_path(tmp_path, "train_test")


def test_load_train_parses_dates_and_checks_columns(tmp_path):
    cols = ("load_id,pickup,delivery,pickup_lat,pickup_lon,delivery_lat,delivery_lon,distance,"
            "equipment,weight,date,market_index,quote_signal,posted_rate")
    row = "TR-1,A,B,30,-90,31,-91,100,Dry Van,20000,2025-03-04,1.0,2.0,300"
    (tmp_path / "train_test.csv").write_text(cols + "\n" + row + "\n")
    df = load_train(tmp_path)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert df.loc[0, "date"] == pd.Timestamp("2025-03-04")


def test_load_train_rejects_missing_column(tmp_path):
    (tmp_path / "train_test.csv").write_text("load_id,pickup\nTR-1,A\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_train(tmp_path)
