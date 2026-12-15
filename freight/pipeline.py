"""Data preparation shared by selection, tuning, training and prediction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from freight import config
from freight.cleaning import clean_features, daily_market_index, label_log_ratio
from freight.data import load_december, load_template, load_train, load_validation
from freight.features import build_features, city_table, december_frame


@dataclass
class Prepared:
    train: pd.DataFrame        # cleaned training rows, with label flags
    validation: pd.DataFrame   # cleaned validation rows
    december: pd.DataFrame     # December lane, cleaned, inputs filled
    december_raw: pd.DataFrame
    template: pd.DataFrame
    daily: pd.Series           # daily mean market index over both files
    X: pd.DataFrame            # training features
    y: np.ndarray              # log(posted_rate)
    X_validation: pd.DataFrame
    X_december: pd.DataFrame

    @property
    def clean(self) -> pd.Series:
        """Rows whose label is usable for training."""
        return ~self.train["label_outlier"]


def prepare(data_dir=config.DATA_DIR) -> Prepared:
    train_raw, valid_raw = load_train(data_dir), load_validation(data_dir)
    december_raw, template = load_december(data_dir), load_template(data_dir)
    daily = daily_market_index(train_raw, valid_raw)
    cities = city_table(train_raw, valid_raw)

    train = clean_features(train_raw, daily)
    train["label_log_ratio"] = label_log_ratio(train)
    train["label_outlier"] = train["label_log_ratio"].abs() > config.LABEL_OUTLIER_LOG_RATIO
    validation = clean_features(valid_raw, daily)
    december = clean_features(december_frame(december_raw, valid_raw, cities), daily)

    return Prepared(
        train=train, validation=validation, december=december, december_raw=december_raw,
        template=template, daily=daily,
        X=build_features(train, daily), y=np.log(train[config.TARGET].to_numpy(float)),
        X_validation=build_features(validation, daily), X_december=build_features(december, daily),
    )
