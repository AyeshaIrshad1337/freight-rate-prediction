"""Write the two files score.py checks."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def write_validation_predictions(template: pd.DataFrame, predictions: pd.Series, path: Path) -> pd.DataFrame:
    """Fill the template's predicted_rate by load_id, keeping the template's order."""
    out = template[["load_id"]].copy()
    out["predicted_rate"] = out["load_id"].map(predictions)
    bad = out["predicted_rate"].isna() | ~np.isfinite(out["predicted_rate"]) | (out["predicted_rate"] <= 0)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} load_ids have a missing or non-positive prediction")
    out["predicted_rate"] = out["predicted_rate"].round(2)
    out.to_csv(path, index=False)
    return out


def fill_december(december: pd.DataFrame, predictions, path: Path) -> pd.DataFrame:
    """Fill predicted_rate in the December file, keeping its seven columns and their order."""
    out = december.copy()
    preds = np.asarray(predictions, dtype=float)
    if len(preds) != len(out) or not np.isfinite(preds).all() or (preds <= 0).any():
        raise ValueError("December predictions must be 31 positive finite numbers")
    out["predicted_rate"] = preds.round(2)
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False)
    return out
