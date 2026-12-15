"""Paths and constants. Every threshold here is backed by a measurement in docs/plan.md."""
from __future__ import annotations

import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

SEED = 42

# File stems as named in the challenge README. The loader also accepts the
# hyphenated names the files were delivered with.
TRAIN_STEM = "train_test"
VALIDATION_STEM = "validation"
TEMPLATE_STEM = "validation_predictions_template"
DECEMBER_STEM = "december_chart_inputs"

TARGET = "posted_rate"
ID = "load_id"
EQUIPMENT_TYPES = ("Dry Van", "Reefer", "Flatbed")

# Weight: values stop at exactly these two numbers (1,191 rows at the cap,
# 31 at the floor, none beyond), so they are clipping limits.
WEIGHT_CAP = 47_500.0
WEIGHT_FLOOR = 5_000.0

# Distance: 70 miles is a minimum. Pairs of cities 7-60 miles apart all carry 70.
DISTANCE_FLOOR = 70.0

# Labels: log(actual / expected) has a main body inside +-0.3 and two clusters
# near log(3.6) and log(0.27). The gap between them sits around 0.5-0.69,
# so anything beyond log(1.8) is a corrupted label.
LABEL_OUTLIER_LOG_RATIO = math.log(1.8)

# The first day of the training data: the origin of the time-trend feature.
TIME_ORIGIN = "2025-01-01"

# Model selection: rolling-origin folds (train up to the month before, test one month)
BACKTEST_TEST_MONTHS = ("2025-07", "2025-08", "2025-09", "2025-10")
# Two-month horizon check: train Jan-Aug, test Sep-Oct
HOLDOUT_START = "2025-09-01"

# Cold-city check
COLD_CITY_COUNT = 8
COLD_CITY_REPEATS = 3

# December chart: the fixed lane from score.py
DECEMBER_LANE = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360.0,
    "equipment": "Dry Van",
    "weight": 32_000.0,
}

# Palette (dataviz reference palette, light mode). Equipment always takes the same slot.
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
EQUIPMENT_COLORS = {"Dry Van": SERIES[0], "Reefer": SERIES[1], "Flatbed": SERIES[2]}
CONTEXT_GRAY = "#b5b5b5"
