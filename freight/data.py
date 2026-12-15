"""Load the provided CSVs and check their columns."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from freight import config

FEATURE_COLUMNS = [
    "pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "distance", "equipment", "weight", "date", "market_index", "quote_signal",
]
TRAIN_COLUMNS = ["load_id", *FEATURE_COLUMNS, config.TARGET]
VALIDATION_COLUMNS = ["load_id", *FEATURE_COLUMNS]
DECEMBER_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]


def resolve_path(data_dir: Path | str, stem: str) -> Path:
    """Find `stem.csv`, or the hyphenated name the files were delivered with."""
    data_dir = Path(data_dir)
    for name in (f"{stem}.csv", f"{stem.replace('_', '-')}.csv"):
        candidate = data_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no {stem}.csv (or hyphenated variant) in {data_dir}")


def _read(data_dir, stem: str, required: list[str], parse_dates: bool = True) -> pd.DataFrame:
    df = pd.read_csv(resolve_path(data_dir, stem))
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{stem}: missing columns {missing}")
    if parse_dates and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="raise")
    return df


def load_train(data_dir=config.DATA_DIR) -> pd.DataFrame:
    return _read(data_dir, config.TRAIN_STEM, TRAIN_COLUMNS)


def load_validation(data_dir=config.DATA_DIR) -> pd.DataFrame:
    return _read(data_dir, config.VALIDATION_STEM, VALIDATION_COLUMNS)


def load_template(data_dir=config.DATA_DIR) -> pd.DataFrame:
    return _read(data_dir, config.TEMPLATE_STEM, ["load_id", "predicted_rate"], parse_dates=False)


def load_december(data_dir=config.DATA_DIR) -> pd.DataFrame:
    return _read(data_dir, config.DECEMBER_STEM, DECEMBER_COLUMNS)
