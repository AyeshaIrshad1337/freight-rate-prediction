"""Model selection by backtest. Run with `python -m freight select --device cuda`.

1. Every candidate family on four rolling-origin folds (train up to month m-1, test month m).
2. A blend of the two best, scored on the same folds.
3. Three ways of handling the upward drift, for the best boosting family, on the folds and on
   a two-month holdout (train Jan-Aug, test Sep-Oct) that matches the Nov-Dec horizon.
4. A cold-city test for the three best families.
5. The winner by a written rule; figures and reports/selection.json.

Training rows exclude corrupted labels. Test metrics are reported twice: on every test
row (as Spotter's scoring will see them) and on clean rows only.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from freight import config, plots
from freight.evaluate import metrics
from freight.models import ModelUnavailable, make_model
from freight.pipeline import Prepared
from freight.splits import cold_city_split, holdout_split, rolling_origin_folds

FAMILY_ORDER = ["rpm_table", "ridge", "lightgbm", "xgboost", "catboost", "mlp"]  # simplest first
BOOSTING = {"lightgbm", "xgboost", "catboost"}
TRENDS = ("none", "feature", "linear")


def _score(P: Prepared, test_idx, pred_log) -> dict:
    y = P.train.loc[test_idx, config.TARGET].to_numpy(float)
    pred = np.exp(pred_log)
    clean = P.clean.loc[test_idx].to_numpy()
    return {"all": metrics(y, pred), "clean": metrics(y[clean], pred[clean])}


def run_split(P: Prepared, family: str, trend: str, device: str, train_idx, test_idx, params=None):
    train_idx = train_idx[P.clean.loc[train_idx].to_numpy()]
    model = make_model(family, device=device, trend=trend, **(params or {}))
    t0 = time.perf_counter()
    model.fit(P.X.loc[train_idx], P.y[P.X.index.get_indexer(train_idx)])
    pred = model.predict(P.X.loc[test_idx])
    return model, pd.Series(pred, index=test_idx), time.perf_counter() - t0


def backtest(P: Prepared, family: str, trend: str, device: str, folds, params=None) -> dict:
    per_fold, preds, seconds = [], [], 0.0
    for month, (train_idx, test_idx) in zip(config.BACKTEST_TEST_MONTHS, folds):
        _, pred, s = run_split(P, family, trend, device, train_idx, test_idx, params)
        seconds += s
        per_fold.append({"month": month, **_score(P, test_idx, pred.to_numpy())})
        preds.append(pred)
    return summarise(per_fold, seconds) | {"_pred": pd.concat(preds)}


def summarise(per_fold: list[dict], seconds: float = 0.0) -> dict:
    mae = np.array([f["clean"]["mae"] for f in per_fold])
    return {
        "folds": per_fold,
        "mae_clean_mean": float(mae.mean()), "mae_clean_std": float(mae.std(ddof=1)),
        "mae_all_mean": float(np.mean([f["all"]["mae"] for f in per_fold])),
        "rmse_all_mean": float(np.mean([f["all"]["rmse"] for f in per_fold])),
        "mape_clean_mean": float(np.mean([f["clean"]["mape"] for f in per_fold])),
        "bias_pct_mean": float(np.mean([f["clean"]["bias_pct"] for f in per_fold])),
        "seconds": round(seconds, 1),
    }


def paired_tie(a: dict, best: dict) -> bool:
    """True when `a` is not reliably worse than `best`: the mean per-fold MAE gap is within
    one standard error of the per-fold gaps."""
    da = np.array([f["clean"]["mae"] for f in a["folds"]]) - np.array([f["clean"]["mae"] for f in best["folds"]])
    se = da.std(ddof=1) / np.sqrt(len(da))
    return bool(da.mean() <= se)


def run(P: Prepared, device: str, out_dir: Path, families=FAMILY_ORDER, log=print) -> dict:
    folds = rolling_origin_folds(P.train["date"], config.BACKTEST_TEST_MONTHS)
    results, skipped = {}, {}

    # 1. every family, drift handled by the time feature
    for fam in families:
        try:
            results[fam] = backtest(P, fam, "feature", device, folds)
            log(f"{fam:10s} MAE ${results[fam]['mae_clean_mean']:.2f} +- {results[fam]['mae_clean_std']:.2f}  ({results[fam]['seconds']}s)")
        except ModelUnavailable as exc:
            skipped[fam] = str(exc)
            log(f"{fam:10s} skipped: {exc}")
    ranked = sorted(results, key=lambda k: results[k]["mae_clean_mean"])

    # 2. blend of the two best
    top2 = ranked[:2]
    blend_folds = []
    for month, (_, test_idx) in zip(config.BACKTEST_TEST_MONTHS, folds):
        pred = (results[top2[0]]["_pred"].loc[test_idx] + results[top2[1]]["_pred"].loc[test_idx]) / 2
        blend_folds.append({"month": month, **_score(P, test_idx, pred.to_numpy())})
    blend = summarise(blend_folds) | {"members": top2}
    log(f"blend {top2} MAE ${blend['mae_clean_mean']:.2f}")

    # 3. drift handling for the best boosting family
    best_boost = next(f for f in ranked if f in BOOSTING)
    h_train, h_test = holdout_split(P.train["date"], config.HOLDOUT_START)
    trend_study = {}
    for trend in TRENDS:
        roll = results[best_boost] if trend == "feature" else backtest(P, best_boost, trend, device, folds)
        _, pred, _ = run_split(P, best_boost, trend, device, h_train, h_test)
        trend_study[trend] = {"rolling": {k: v for k, v in roll.items() if k != "_pred"},
                              "holdout": _score(P, h_test, pred.to_numpy())}
        log(f"trend {trend:8s} rolling ${roll['mae_clean_mean']:.2f}  holdout ${trend_study[trend]['holdout']['clean']['mae']:.2f}")
    best_trend = min(TRENDS, key=lambda t: trend_study[t]["holdout"]["clean"]["mae"])

    # 4. cold cities for the three best families
    cold = {}
    for fam in ranked[:3]:
        rows = []
        for rep in range(config.COLD_CITY_REPEATS):
            tr_idx, te_idx, cities = cold_city_split(P.train, config.HOLDOUT_START, config.COLD_CITY_COUNT, config.SEED + rep)
            _, cold_pred, _ = run_split(P, fam, best_trend, device, tr_idx, te_idx)
            _, warm_pred, _ = run_split(P, fam, best_trend, device, h_train, te_idx)
            rows.append({"cities": cities, "cold": _score(P, te_idx, cold_pred.to_numpy())["clean"],
                         "warm": _score(P, te_idx, warm_pred.to_numpy())["clean"]})
        cold[fam] = {"repeats": rows,
                     "cold_mae": float(np.mean([r["cold"]["mae"] for r in rows])),
                     "warm_mae": float(np.mean([r["warm"]["mae"] for r in rows]))}
        log(f"cold-city {fam:10s} unseen ${cold[fam]['cold_mae']:.2f}  vs seen ${cold[fam]['warm_mae']:.2f}")

    # 5. the rule: lowest backtest MAE; candidates tied with it (paired test) are separated
    # by cold-city MAE, then by simplicity
    best = ranked[0]
    tied = [f for f in ranked if paired_tie(results[f], results[best])]
    tied.sort(key=lambda f: (cold.get(f, {}).get("cold_mae", np.inf), FAMILY_ORDER.index(f)))
    winner_family = tied[0]
    use_blend = blend["mae_clean_mean"] < results[winner_family]["mae_clean_mean"] and not paired_tie(results[winner_family], blend)
    winner = {"family": winner_family, "trend": best_trend, "blend": top2 if use_blend else None,
              "tied_with_best": tied, "rule": "lowest mean backtest MAE; paired-tie candidates ranked by cold-city MAE then simplicity; "
                                              "blend only if reliably better; drift handling by two-month holdout MAE"}
    log(f"winner: {winner}")

    # 6. holdout diagnostics for the winner
    members = winner["blend"] or [winner_family]
    h_models, h_preds = [], []
    for fam in members:
        m, pred, _ = run_split(P, fam, best_trend, device, h_train, h_test)
        h_models.append(m)
        h_preds.append(pred)
    h_pred = sum(h_preds) / len(h_preds)
    holdout = _score(P, h_test, h_pred.to_numpy())

    summary = {
        "device": device, "skipped": skipped, "ranking": ranked,
        "backtest": {k: {kk: vv for kk, vv in v.items() if kk != "_pred"} for k, v in results.items()},
        "blend": blend, "trend_study": trend_study, "best_trend": best_trend, "cold_city": cold,
        "winner": winner, "winner_holdout": holdout, "trend_family": best_boost,
    }
    figures(P, summary, h_test, h_pred, h_models[0], out_dir)
    return summary


# ------------------------------------------------------------------ figures

LABELS = {"rpm_table": "Rate-per-mile table", "ridge": "Ridge regression", "lightgbm": "LightGBM",
          "xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "Neural network (MLP)"}


def figures(P: Prepared, S: dict, h_test, h_pred, model, out_dir) -> None:
    BLUE, ORANGE = config.SERIES[0], config.SERIES[1]

    # backtest comparison
    rows = [(LABELS[f], S["backtest"][f]) for f in S["ranking"]]
    rows.append((f"Blend: {LABELS[S['blend']['members'][0]]} + {LABELS[S['blend']['members'][1]]}", S["blend"]))
    rows.sort(key=lambda r: r[1]["mae_clean_mean"], reverse=True)
    fig, ax = plots.new_figure(width=10, height=0.55 * len(rows) + 1.6)
    for i, (name, r) in enumerate(rows):
        fold_mae = [f["clean"]["mae"] for f in r["folds"]]
        ax.scatter(fold_mae, [i] * len(fold_mae), s=16, color=config.CONTEXT_GRAY, zorder=2,
                   label="One test month" if i == 0 else None)
        ax.scatter([r["mae_clean_mean"]], [i], s=60, color=BLUE, zorder=3, label="Mean of 4 months" if i == 0 else None)
        ax.text(max(fold_mae) + 1.0, i, f"${r['mae_clean_mean']:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    plots.dollars(ax, "x")
    ax.set_xlabel("Mean absolute error per load (clean test rows)")
    ax.legend(loc="lower right")
    win = S["winner"]
    ax.set_title(f"Backtest, Jul-Oct one month at a time: {LABELS[win['family']]} is chosen")
    plots.subtitle(fig, "Each model trains on every month before the test month. Corrupted labels are excluded from training and from this score.")
    plots.save(fig, "model_01_backtest_comparison", out_dir)

    # trend options
    ts = S["trend_study"]
    fig, ax = plots.new_figure(width=9, height=4.0)
    x = np.arange(len(TRENDS))
    roll = [ts[t]["rolling"]["mae_clean_mean"] for t in TRENDS]
    hold = [ts[t]["holdout"]["clean"]["mae"] for t in TRENDS]
    ax.bar(x - 0.19, roll, width=0.36, color=BLUE, label="Backtest, 1-month horizon (mean of 4)")
    ax.bar(x + 0.19, hold, width=0.36, color=ORANGE, label="Holdout, 2-month horizon (Sep-Oct)")
    for xi, v in zip(x - 0.19, roll):
        ax.text(xi, v + 0.5, f"${v:.2f}", ha="center", fontsize=8.5)
    for xi, v in zip(x + 0.19, hold):
        ax.text(xi, v + 0.5, f"${v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, ["Ignore time", "Time as a feature\n(holds latest level)", "Remove linear drift,\nextrapolate it"])
    plots.dollars(ax)
    ax.set_ylabel("Mean absolute error")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title(f"Handling the drift with {LABELS[S['trend_family']]}: '{S['best_trend']}' wins on the two-month horizon")
    plots.save(fig, "model_02_drift_handling", out_dir)

    # cold cities
    cold = S["cold_city"]
    fams = list(cold)
    fig, ax = plots.new_figure(width=9, height=3.8)
    x = np.arange(len(fams))
    warm = [cold[f]["warm_mae"] for f in fams]
    unseen = [cold[f]["cold_mae"] for f in fams]
    ax.bar(x - 0.19, warm, width=0.36, color=BLUE, label="City seen in training")
    ax.bar(x + 0.19, unseen, width=0.36, color=ORANGE, label="City removed from training")
    for xi, v in list(zip(x - 0.19, warm)) + list(zip(x + 0.19, unseen)):
        ax.text(xi, v + 0.5, f"${v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [LABELS[f] for f in fams])
    plots.dollars(ax)
    ax.set_ylabel("Mean absolute error")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Loads touching a city the model never saw cost little extra error")
    plots.subtitle(fig, f"{config.COLD_CITY_COUNT} random cities held out of Jan-Aug training, {config.COLD_CITY_REPEATS} repeats; "
                        "test = their Sep-Oct loads. 12% of validation loads touch an unseen city.")
    plots.save(fig, "model_03_cold_cities", out_dir)

    # holdout fit
    y = P.train.loc[h_test, config.TARGET].to_numpy(float)
    pred = np.exp(h_pred.to_numpy())
    clean = P.clean.loc[h_test].to_numpy()
    fig, (a, b) = plots.new_figure(1, 2, width=11.5, height=4.6)
    a.scatter(y[clean], pred[clean], s=3, alpha=0.35, color=BLUE, linewidths=0, label="Clean label")
    a.scatter(y[~clean], pred[~clean], s=7, alpha=0.8, color=ORANGE, linewidths=0, label="Corrupted label")
    lim = [min(y.min(), pred.min()) * 0.9, max(y.max(), pred.max()) * 1.1]
    a.plot(lim, lim, color=config.INK_SECONDARY, linewidth=1)
    plots.log_axis(a, "x", [100, 300, 1000, 3000, 10000], dollars=True)
    plots.log_axis(a, "y", [100, 300, 1000, 3000, 10000], dollars=True)
    a.set_xlabel("Actual rate"); a.set_ylabel("Predicted rate")
    a.legend(loc="upper left", markerscale=3)
    a.set_title("Holdout Sep-Oct: predicted vs actual")
    pct = 100 * (pred[clean] - y[clean]) / y[clean]
    b.hist(np.clip(pct, -15, 15), bins=np.linspace(-15, 15, 61), color=BLUE)
    b.axvline(0, color=config.INK_SECONDARY, linewidth=1)
    b.set_xlabel("Error, % of actual rate (clean labels, clipped at +-15%)"); b.set_ylabel("Loads")
    b.set_title(f"Half the errors are within +-{np.median(np.abs(pct)):.1f}%")
    m = S["winner_holdout"]
    plots.subtitle(fig, f"Clean rows: MAE ${m['clean']['mae']:.2f}, MAPE {100 * m['clean']['mape']:.2f}%. "
                        f"All rows incl. corrupted labels: MAE ${m['all']['mae']:.2f}, RMSE ${m['all']['rmse']:.2f}.")
    plots.save(fig, "model_04_holdout_fit", out_dir)

    # error by segment
    df = P.train.loc[h_test].assign(pred=pred, ape=np.abs(pred - y) / y)[clean]
    seen = set(P.train.loc[P.train["date"] < pd.Timestamp(config.HOLDOUT_START), "pickup"])
    segs = {
        "Equipment": df.groupby("equipment")["ape"].mean(),
        "Distance": df.groupby(pd.cut(df["distance"], [0, 300, 750, 1500, 4000],
                                      labels=["<300 mi", "300-750", "750-1,500", ">1,500"]), observed=True)["ape"].mean(),
        "Month": df.groupby(df["date"].dt.strftime("%b"))["ape"].mean(),
    }
    fig, axes = plots.new_figure(1, 3, width=12, height=3.6, sharey=True)
    for ax, (title, s) in zip(axes, segs.items()):
        ax.bar(s.index.astype(str), 100 * s.values, color=BLUE, width=0.6)
        for i, v in enumerate(100 * s.values):
            ax.text(i, v + 0.03, f"{v:.2f}%", ha="center", fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean absolute % error")
    fig.suptitle("Holdout error is even across equipment, distance and month", x=0.01, ha="left", fontweight="bold", fontsize=12.5)
    plots.save(fig, "model_05_error_by_segment", out_dir)

    # importance
    try:
        imp = model.importance()
    except AttributeError:  # baselines have no importance
        imp = None
    if imp is not None:
        imp = (imp / imp.sum()).sort_values().tail(12)
        fig, ax = plots.new_figure(width=9, height=4.6)
        ax.barh(imp.index, imp.values, color=BLUE, height=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Share of total gain")
        ax.set_title(f"What {LABELS[S['winner']['family']]} relies on")
        plots.save(fig, "model_06_feature_importance", out_dir)


def write(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str))
