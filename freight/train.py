"""Final fit on all clean January-October rows, and the two prediction files.

`python -m freight train` reads reports/selection.json (and reports/tuning.json if present).
`python -m freight predict` writes validation_predictions.csv and fills
data/december_chart_inputs.csv, then draws the December context chart.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from freight import config, plots
from freight.models import make_model
from freight.outputs import fill_december, write_validation_predictions
from freight.pipeline import Prepared


def final_config(reports_dir: Path) -> dict:
    selection = json.loads((reports_dir / "selection.json").read_text())
    winner = selection["winner"]
    tuning_path = reports_dir / "tuning.json"
    params = {}
    if tuning_path.exists():
        tuning = json.loads(tuning_path.read_text())
        if tuning.get("family") == winner["family"] and tuning.get("improved"):
            params = tuning["best_params"]
    members = winner["blend"] or [[winner["family"], winner["trend"]]]
    return {"members": [{"family": f, "trend": t, "params": params if (f, t) == (winner["family"], winner["trend"]) else {}}
                        for f, t in members]}


def fit(P: Prepared, cfg: dict, device: str) -> list:
    keep = P.clean.to_numpy()
    models = []
    for m in cfg["members"]:
        model = make_model(m["family"], device=device, trend=m["trend"], **m["params"])
        model.fit(P.X.loc[keep], P.y[keep])
        models.append(model)
    return models


def predict(models: list, X: pd.DataFrame) -> np.ndarray:
    return np.exp(np.mean([m.predict(X) for m in models], axis=0))


def save_models(models: list, cfg: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump({"config": cfg, "models": models}, fh)


def load_models(path: Path) -> tuple[list, dict]:
    with open(path, "rb") as fh:
        bundle = pickle.load(fh)
    return bundle["models"], bundle["config"]


def write_outputs(P: Prepared, models: list, project_dir: Path, data_dir: Path, reports_dir: Path) -> dict:
    val_pred = predict(models, P.X_validation)
    preds = pd.Series(val_pred, index=P.validation["load_id"].to_numpy())
    write_validation_predictions(P.template, preds, project_dir / "validation_predictions.csv")

    dec_pred = predict(models, P.X_december)
    from freight.data import resolve_path
    dec_path = resolve_path(data_dir, config.DECEMBER_STEM)
    filled = fill_december(P.december_raw, dec_pred, dec_path)
    filled.to_csv(reports_dir / "december_predictions.csv", index=False)

    v = P.validation.assign(pred=val_pred)
    train_cities = set(P.train["pickup"]) | set(P.train["delivery"])
    new_city = ~(v["pickup"].isin(train_cities) & v["delivery"].isin(train_cities))
    summary = {
        "validation": {
            "n": int(len(v)), "mean": float(v["pred"].mean()), "min": float(v["pred"].min()), "max": float(v["pred"].max()),
            "mean_rate_per_mile": float((v["pred"] / v["distance"]).mean()),
            "mean_rate_per_mile_by_month": (v["pred"] / v["distance"]).groupby(v["date"].dt.strftime("%Y-%m")).mean().round(4).to_dict(),
            "rows_touching_new_city": int(new_city.sum()),
        },
        "december": {"min": float(dec_pred.min()), "max": float(dec_pred.max()), "mean": float(dec_pred.mean())},
        "training_rate_per_mile_by_month": (P.train.loc[P.clean, config.TARGET] / P.train.loc[P.clean, "distance"])
            .groupby(P.train.loc[P.clean, "date"].dt.strftime("%Y-%m")).mean().round(4).to_dict(),
    }
    figure_december(P, dec_pred, reports_dir / "figures")
    return summary


def figure_december(P: Prepared, dec_pred, out_dir: Path) -> None:
    lane = P.train[(P.train["pickup"] == config.DECEMBER_LANE["pickup"]) & (P.train["delivery"] == config.DECEMBER_LANE["delivery"])
                   & (P.train["equipment"] == config.DECEMBER_LANE["equipment"]) & P.clean]
    dates = pd.to_datetime(P.december_raw["date"])
    BLUE, ORANGE = config.SERIES[0], config.SERIES[1]
    fig, (a, b) = plots.new_figure(2, 1, width=11, height=7.2, gridspec_kw={"height_ratios": [1.1, 1]})
    a.scatter(lane["date"], lane[config.TARGET], s=26, color=config.CONTEXT_GRAY, label="Dry Van loads on this lane, Jan-Oct", zorder=2)
    a.plot(dates, dec_pred, color=BLUE, marker="o", markersize=3.5, label="Predicted, December (360 mi, 32,000 lb)", zorder=3)
    plots.dollars(a)
    a.set_ylabel("Rate")
    a.legend(loc="upper left")
    a.set_title("December predictions sit inside the lane's history and rise into the quarter end")
    mi = P.december["market_index"].to_numpy()
    b.plot(dates, mi, color=ORANGE, marker="o", markersize=3.5)
    b.set_ylabel("Market index (Dec, from validation.csv)")
    b.set_title("The day-to-day wiggle follows the market index for each December day")
    import matplotlib.dates as mdates
    b.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22, 29]))
    b.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.subplots_adjust(hspace=0.42)
    plots.subtitle(fig, "Only the date changes across December. The market index for each date is the mean of that date's rows in "
                        "validation.csv (an input, not a label); the late rise is mostly the position in the quarter, plus the drift.")
    plots.save(fig, "model_07_december_in_context", out_dir)
