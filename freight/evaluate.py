"""Error metrics, reported in dollars and percent."""
from __future__ import annotations

import numpy as np


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mape": float(np.mean(np.abs(err) / y_true)),
        "bias_pct": float(np.mean(err / y_true)),
        "n": int(len(y_true)),
    }
