"""Candidate models behind one interface: fit(X, y_log) and predict(X) -> log rate.

All models learn log(rate). Corrupted labels are dropped before training, so a
squared loss on the log scale is safe, and exp(prediction) is close to the median
rate, which is what minimises mean absolute error in dollars.
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from freight import config
from freight.features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

TIME_FEATURE = "days_since_origin"
EARLY_STOPPING_ROUNDS = 200
INNER_VALID_SHARE = 0.15


class ModelUnavailable(RuntimeError):
    """The library a candidate needs is not installed here."""


def resolve_device(requested: str) -> str:
    """'auto' picks cuda when an NVIDIA GPU is visible, else cpu."""
    if requested == "auto":
        return "cuda" if shutil.which("nvidia-smi") else "cpu"
    if requested not in ("cpu", "cuda"):
        raise ValueError(f"device must be cpu, cuda or auto, not {requested!r}")
    return requested


def inner_split(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Most recent 15% of training days as the early-stopping set (time-ordered, no shuffling)."""
    t = X[TIME_FEATURE].to_numpy()
    cut = np.quantile(t, 1 - INNER_VALID_SHARE)
    return t < cut, t >= cut


class Model:
    name = "base"
    uses_time_feature = True

    def columns(self) -> list[str]:
        return FEATURES if self.uses_time_feature else [c for c in FEATURES if c != TIME_FEATURE]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "Model":
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


# ------------------------------------------------------------------ baselines


class RatePerMileTable(Model):
    """Naive floor: median log(rate per mile) by equipment and distance band, times distance."""
    name = "rpm_table"
    BANDS = [0, 150, 300, 500, 750, 1000, 1500, 2000, 2500, 1e9]

    def fit(self, X, y):
        band = pd.cut(X["distance"], self.BANDS)
        lrpm = pd.Series(y - np.log(X["distance"].to_numpy()), index=X.index)
        self.table_ = lrpm.groupby([X["equipment"].astype(str), band], observed=True).median()
        self.fallback_ = float(lrpm.median())
        return self

    def predict(self, X):
        band = pd.cut(X["distance"], self.BANDS)
        keys = pd.MultiIndex.from_arrays([X["equipment"].astype(str), band])
        lrpm = self.table_.reindex(keys).fillna(self.fallback_).to_numpy()
        return lrpm + np.log(X["distance"].to_numpy())


def _design_matrix(X: pd.DataFrame, cols: list[str], state: dict | None):
    """Numeric features imputed and standardised, equipment one-hot. Shared by Ridge and the MLP."""
    num = [c for c in cols if c in NUMERIC_FEATURES]
    Z = X[num].astype(float).copy()
    if state is None:
        state = {"median": Z.median(), "mean": None, "std": None}
    Z = Z.fillna(state["median"])
    if state["mean"] is None:
        state["mean"], state["std"] = Z.mean(), Z.std().replace(0, 1.0)
    Z = (Z - state["mean"]) / state["std"]
    for eq in config.EQUIPMENT_TYPES[1:]:
        Z[f"eq_{eq}"] = (X["equipment"].astype(str) == eq).astype(float)
    return Z.to_numpy(dtype=np.float32), state


class RidgeModel(Model):
    """Linear in standardised features, plus splines where the effect is curved: log distance
    (the per-mile taper) and days to quarter end (the late-quarter rise, H8)."""
    name = "ridge"
    SPLINES = {"log_distance": 8, "days_to_quarter_end": 6}

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def _splines(self, X):
        return np.hstack([self.splines_[c].transform(X[[c]]) for c in self.splines_])

    def fit(self, X, y):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import SplineTransformer
        Z, self.state_ = _design_matrix(X, self.columns(), None)
        self.splines_ = {c: SplineTransformer(n_knots=k, degree=3).fit(X[[c]])
                         for c, k in self.SPLINES.items() if c in self.columns()}
        self.model_ = Ridge(alpha=self.alpha).fit(np.hstack([Z, self._splines(X)]), y)
        return self

    def predict(self, X):
        Z, _ = _design_matrix(X, self.columns(), self.state_)
        return self.model_.predict(np.hstack([Z, self._splines(X)]))


# ------------------------------------------------------------ gradient boosting


class LightGBMModel(Model):
    name = "lightgbm"
    DEFAULTS = dict(n_estimators=6000, learning_rate=0.03, num_leaves=63, min_child_samples=20,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0)

    def __init__(self, device: str = "cpu", **params):
        self.params = {**self.DEFAULTS, **params}  # LightGBM's pip build is CPU-only

    def _make(self, n_estimators=None):
        import lightgbm as lgb
        p = dict(self.params)
        if n_estimators:
            p["n_estimators"] = n_estimators
        return lgb.LGBMRegressor(objective="regression", random_state=config.SEED, n_jobs=-1, verbose=-1, **p)

    def fit(self, X, y):
        import lightgbm as lgb
        cols = self.columns()
        a, b = inner_split(X)
        probe = self._make().fit(X.loc[a, cols], y[a], eval_set=[(X.loc[b, cols], y[b])],
                                 callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
        self.best_iteration_ = int(probe.best_iteration_ or self.params["n_estimators"])
        self.model_ = self._make(self.best_iteration_).fit(X[cols], y)
        return self

    def predict(self, X):
        return self.model_.predict(X[self.columns()])

    def importance(self) -> pd.Series:
        return pd.Series(self.model_.booster_.feature_importance("gain"), index=self.columns())


class XGBoostModel(Model):
    name = "xgboost"
    DEFAULTS = dict(n_estimators=6000, learning_rate=0.03, max_depth=8, min_child_weight=5,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)

    def __init__(self, device: str = "cpu", **params):
        self.device = device
        self.params = {**self.DEFAULTS, **params}

    def _make(self, n_estimators=None, early_stopping=False):
        import xgboost as xgb
        p = dict(self.params)
        if n_estimators:
            p["n_estimators"] = n_estimators
        if early_stopping:
            p["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS
        return xgb.XGBRegressor(tree_method="hist", device=self.device, enable_categorical=True,
                                random_state=config.SEED, **p)

    def fit(self, X, y):
        cols = self.columns()
        a, b = inner_split(X)
        probe = self._make(early_stopping=True).fit(X.loc[a, cols], y[a], eval_set=[(X.loc[b, cols], y[b])], verbose=False)
        self.best_iteration_ = int(probe.best_iteration) + 1
        self.model_ = self._make(self.best_iteration_).fit(X[cols], y, verbose=False)
        return self

    def predict(self, X):
        return self.model_.predict(X[self.columns()])

    def importance(self) -> pd.Series:
        gain = self.model_.get_booster().get_score(importance_type="total_gain")
        return pd.Series({c: gain.get(c, 0.0) for c in self.columns()})


class CatBoostModel(Model):
    name = "catboost"
    DEFAULTS = dict(iterations=6000, learning_rate=0.05, depth=8, l2_leaf_reg=3.0)

    def __init__(self, device: str = "cpu", **params):
        self.device = device
        self.params = {**self.DEFAULTS, **params}

    def _make(self, iterations=None):
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ModelUnavailable("catboost is not installed") from exc
        p = dict(self.params)
        if iterations:
            p["iterations"] = iterations
        return CatBoostRegressor(loss_function="RMSE", random_seed=config.SEED, verbose=False,
                                 task_type="GPU" if self.device == "cuda" else "CPU",
                                 cat_features=CATEGORICAL_FEATURES, allow_writing_files=False, **p)

    @staticmethod
    def _cat(X, cols):
        Z = X[cols].copy()
        Z["equipment"] = Z["equipment"].astype(str)
        return Z

    def fit(self, X, y):
        cols = self.columns()
        a, b = inner_split(X)
        probe = self._make().fit(self._cat(X.loc[a], cols), y[a], eval_set=(self._cat(X.loc[b], cols), y[b]),
                                 early_stopping_rounds=EARLY_STOPPING_ROUNDS)
        self.best_iteration_ = int(probe.get_best_iteration()) + 1
        self.model_ = self._make(self.best_iteration_).fit(self._cat(X, cols), y)
        return self

    def predict(self, X):
        return self.model_.predict(self._cat(X, self.columns()))

    def importance(self) -> pd.Series:
        return pd.Series(self.model_.get_feature_importance(), index=self.columns())


# ------------------------------------------------------------------ neural net


class MLPModel(Model):
    """Three-layer perceptron in PyTorch; runs on the GPU when asked."""
    name = "mlp"

    def __init__(self, device: str = "cpu", hidden: int = 256, layers: int = 3, lr: float = 1e-3,
                 weight_decay: float = 1e-5, batch_size: int = 512, max_epochs: int = 300, patience: int = 20):
        self.device = device
        self.hidden, self.layers, self.lr, self.weight_decay = hidden, layers, lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience

    def fit(self, X, y):
        try:
            import torch
            from torch import nn
        except ImportError as exc:
            raise ModelUnavailable("torch is not installed") from exc
        torch.manual_seed(config.SEED)
        Z, self.state_ = _design_matrix(X, self.columns(), None)
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std())
        yz = ((y - self.y_mean_) / self.y_std_).astype(np.float32)
        a, b = inner_split(X)
        dev = torch.device(self.device)
        blocks, width = [], Z.shape[1]
        for _ in range(self.layers):
            blocks += [nn.Linear(width, self.hidden), nn.ReLU()]
            width = self.hidden
        net = nn.Sequential(*blocks, nn.Linear(width, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
        loss_fn = nn.L1Loss()
        Xa, ya = torch.tensor(Z[a], device=dev), torch.tensor(yz[a], device=dev)
        Xb, yb = torch.tensor(Z[b], device=dev), torch.tensor(yz[b], device=dev)

        def train(epochs, Xt, yt, track):
            best, best_state, best_epoch, waited = np.inf, None, 0, 0
            g = torch.Generator(device="cpu").manual_seed(config.SEED)
            for epoch in range(epochs):
                net.train()
                perm = torch.randperm(len(Xt), generator=g).to(dev)
                for i in range(0, len(Xt), self.batch_size):
                    idx = perm[i:i + self.batch_size]
                    opt.zero_grad()
                    loss = loss_fn(net(Xt[idx]).squeeze(1), yt[idx])
                    loss.backward()
                    opt.step()
                if track:
                    net.eval()
                    with torch.no_grad():
                        val = loss_fn(net(Xb).squeeze(1), yb).item()
                    sched.step(val)
                    if val < best - 1e-5:
                        best, best_epoch, waited = val, epoch + 1, 0
                        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    else:
                        waited += 1
                        if waited >= self.patience:
                            break
            return best_epoch, best_state

        self.best_epoch_, _ = train(self.max_epochs, Xa, ya, track=True)
        # Refit from scratch on all rows for the number of epochs early stopping chose.
        for layer in net:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=6)
        train(max(self.best_epoch_, 1), torch.tensor(Z, device=dev), torch.tensor(yz, device=dev), track=False)
        self.net_ = net.eval()
        return self

    def predict(self, X):
        import torch
        Z, _ = _design_matrix(X, self.columns(), self.state_)
        with torch.no_grad():
            out = self.net_(torch.tensor(Z, device=next(self.net_.parameters()).device)).squeeze(1).cpu().numpy()
        return out * self.y_std_ + self.y_mean_


# --------------------------------------------------------------- trend handling


class TrendWrapper(Model):
    """How a model treats the upward drift in rates (+0.62% a month, see EDA).

    'none'    the model never sees time: it predicts the average level of its training period.
    'feature' the model sees days_since_origin: trees then hold the latest level flat.
    'linear'  the slope of the drift is estimated on the training rows, removed before
              fitting, and added back for each prediction date, so it extrapolates.
    """

    def __init__(self, model: Model, mode: str):
        if mode not in ("none", "feature", "linear"):
            raise ValueError(mode)
        self.model, self.mode = model, mode
        self.model.uses_time_feature = mode == "feature"
        self.name = f"{model.name}[{mode}]"

    @staticmethod
    def _slope(X, y) -> float:
        """Drift per day: regress log rate on the main drivers plus time, take the time coefficient.

        First- and last-month-of-quarter terms absorb the quarter-end rise (H8); without them a
        window that stops at a quarter end reads the rise as drift and the slope doubles."""
        t = X[TIME_FEATURE].to_numpy(float)
        D = np.column_stack([
            np.ones(len(X)), X["log_distance"], (X["equipment"] == "Reefer").astype(float),
            (X["equipment"] == "Flatbed").astype(float), X["market_index"],
            (X["day_of_quarter"] <= 30).astype(float), (X["days_to_quarter_end"] <= 30).astype(float), t,
        ])
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        return float(beta[-1])

    def fit(self, X, y):
        if self.mode == "linear":
            self.slope_ = self._slope(X, y)
            self.t_ref_ = float(X[TIME_FEATURE].max())
            y = y - self.slope_ * (X[TIME_FEATURE].to_numpy(float) - self.t_ref_)
        self.model.fit(X, y)
        return self

    def predict(self, X):
        pred = self.model.predict(X)
        if self.mode == "linear":
            pred = pred + self.slope_ * (X[TIME_FEATURE].to_numpy(float) - self.t_ref_)
        return pred

    def importance(self):
        return self.model.importance()


FAMILIES = {
    "rpm_table": RatePerMileTable,
    "ridge": RidgeModel,
    "lightgbm": LightGBMModel,
    "xgboost": XGBoostModel,
    "catboost": CatBoostModel,
    "mlp": MLPModel,
}
NEEDS_DEVICE = {"lightgbm", "xgboost", "catboost", "mlp"}


def make_model(family: str, device: str = "cpu", trend: str = "feature", **params) -> Model:
    cls = FAMILIES[family]
    base = cls(device=device, **params) if family in NEEDS_DEVICE else cls(**params)
    return TrendWrapper(base, trend)
