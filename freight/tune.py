"""Bounded hyperparameter search for the chosen family, on the same rolling-origin folds.

Run with `python -m freight tune --device cuda --trials 30`. Trials that are clearly worse
after the first folds are pruned. The tuned parameters are used only if they are reliably
better than the defaults fold by fold (the same paired test model selection uses): the best of
many noisy trials nearly always edges out the defaults by luck alone.
"""
from __future__ import annotations

import numpy as np

from freight import config
from freight.pipeline import Prepared
from freight.select import _score, run_split
from freight.splits import rolling_origin_folds

SPACES = {
    "lightgbm": lambda t: dict(
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
        num_leaves=t.suggest_int("num_leaves", 15, 255, log=True),
        min_child_samples=t.suggest_int("min_child_samples", 5, 100, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    ),
    "xgboost": lambda t: dict(
        learning_rate=t.suggest_float("learning_rate", 0.01, 0.1, log=True),
        max_depth=t.suggest_int("max_depth", 4, 10),
        min_child_weight=t.suggest_float("min_child_weight", 1.0, 50.0, log=True),
        subsample=t.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=t.suggest_float("colsample_bytree", 0.4, 1.0),
        reg_lambda=t.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    ),
    "catboost": lambda t: dict(
        learning_rate=t.suggest_float("learning_rate", 0.02, 0.15, log=True),
        depth=t.suggest_int("depth", 4, 10),
        l2_leaf_reg=t.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
    ),
    "mlp": lambda t: dict(
        hidden=t.suggest_categorical("hidden", [128, 256, 512]),
        layers=t.suggest_int("layers", 2, 4),
        lr=t.suggest_float("lr", 3e-4, 3e-3, log=True),
        weight_decay=t.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
    ),
}


def keep_tuned(tuned_folds, default_folds) -> bool:
    """True when the tuned parameters beat the defaults by more than one standard error of the
    per-fold MAE gaps."""
    gap = np.asarray(tuned_folds, float) - np.asarray(default_folds, float)
    se = gap.std(ddof=1) / np.sqrt(len(gap))
    return bool(gap.mean() < -se)


def run(P: Prepared, family: str, trend: str, device: str, n_trials: int, default_folds: list[float],
        log=print) -> dict:
    import optuna

    if family not in SPACES:
        return {"family": family, "tuned": False, "reason": "no search space (baseline model)"}
    folds = rolling_origin_folds(P.train["date"], config.BACKTEST_TEST_MONTHS)

    def objective(trial):
        params = SPACES[family](trial)
        maes = []
        for step, (train_idx, test_idx) in enumerate(folds):
            _, pred, _ = run_split(P, family, trend, device, train_idx, test_idx, params)
            maes.append(_score(P, test_idx, pred.to_numpy())["clean"]["mae"])
            trial.report(float(np.mean(maes)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("fold_mae", maes)
        return float(np.mean(maes))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=config.SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    study.optimize(objective, n_trials=n_trials,
                   callbacks=[lambda s, t: log(f"trial {t.number:3d} {t.state.name:8s} "
                                               f"{'' if t.value is None else f'MAE ${t.value:.2f}'}  best ${s.best_value:.2f}")])
    default_mae = float(np.mean(default_folds))
    best_folds = study.best_trial.user_attrs["fold_mae"]
    improved = keep_tuned(best_folds, default_folds)
    return {
        "family": family, "trend": trend, "tuned": True, "n_trials": n_trials,
        "default_mae": default_mae, "best_mae": study.best_value, "improved": improved,
        "default_fold_mae": list(default_folds), "best_fold_mae": best_folds,
        "rule": "tuned parameters are kept only if their per-fold MAE gap to the defaults is below minus one standard error",
        "best_params": study.best_params if improved else {},
        "trials": [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params} for t in study.trials],
    }
