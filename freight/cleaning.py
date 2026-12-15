"""Cleaning rules. Each rule is backed by a measurement recorded in docs/plan.md.

Feature cleaning runs on every frame (training, validation, December), because
validation rows carry the same problems and cannot be dropped. Label cleaning
(dropping corrupted rates) runs on training rows only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from freight import config


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean `market_index` per date, pooled over every frame given.

    `market_index` is a daily value plus small per-load noise (within-day std
    0.025 against 0.167 between days), so the day's mean is a sound fill for a
    missing value and a feature in its own right. Only inputs are used, never labels.
    """
    rows = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    return rows.groupby("date")["market_index"].mean().sort_index()


def clean_features(df: pd.DataFrame, daily_index: pd.Series) -> pd.DataFrame:
    """Apply the feature rules and add a flag per rule. Returns a new frame."""
    out = df.copy()

    weight = out["weight"].astype(float)
    out["weight_missing"] = weight.isna()
    # Negative weights are sign flips: |negative| has the same distribution as
    # the positive weights, and their rates look normal.
    out["weight_negative"] = weight < 0
    weight = weight.abs()
    out["weight_clipped"] = weight.isin([config.WEIGHT_CAP, config.WEIGHT_FLOOR])
    out["weight"] = weight

    mi = out["market_index"].astype(float)
    out["market_index_missing"] = mi.isna()
    out["market_index"] = mi.fillna(out["date"].map(daily_index))

    out["distance_at_floor"] = out["distance"] <= config.DISTANCE_FLOOR
    return out


def _design(df: pd.DataFrame) -> np.ndarray:
    """Reference design for spotting corrupted labels: log distance, equipment,
    market index and month. Labels are compared within their own period, so the
    month terms are fine here; they are not model features."""
    month = df["date"].dt.month
    cols = [
        np.ones(len(df)),
        np.log(df["distance"].to_numpy(dtype=float)),
        (df["equipment"] == "Reefer").to_numpy(dtype=float),
        (df["equipment"] == "Flatbed").to_numpy(dtype=float),
        df["market_index"].fillna(df["market_index"].median()).to_numpy(dtype=float),
    ]
    for m in sorted(month.unique())[1:]:
        cols.append((month == m).to_numpy(dtype=float))
    return np.column_stack(cols)


def label_log_ratio(df: pd.DataFrame, iterations: int = 3) -> pd.Series:
    """log(actual rate / expected rate) from an iteratively trimmed log-linear fit.

    Each pass refits on the rows inside the outlier threshold, so corrupted labels
    do not pull the reference toward themselves.
    """
    X = _design(df)
    y = np.log(df[config.TARGET].to_numpy(dtype=float))
    keep = np.ones(len(df), dtype=bool)
    for _ in range(iterations):
        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        resid = y - X @ beta
        keep = np.abs(resid) <= config.LABEL_OUTLIER_LOG_RATIO
    return pd.Series(resid, index=df.index, name="label_log_ratio")


def label_outlier_mask(df: pd.DataFrame) -> pd.Series:
    """True for rates far outside the body (the ~3.6x and ~0.27x clusters)."""
    return label_log_ratio(df).abs() > config.LABEL_OUTLIER_LOG_RATIO
