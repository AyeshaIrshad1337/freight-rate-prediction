"""Model selection by backtest. Run with `python -m freight select --device cuda`.

1. Every candidate family under both ways of handling the upward drift ('feature': time is
   an input; 'linear': the drift is removed and extrapolated), on four rolling-origin folds
   (train on every month before the test month, test that month, for Jul-Oct).
2. A blend of the two best configurations from different families, on the same folds.
3. Drift evidence for the best family: the third option ('none', time ignored) and all
   three options on a two-month holdout (train Jan-Aug, test Sep-Oct), which matches the
   two-month Nov-Dec horizon.
4. A cold-city test for the three best families.
5. The winner by a written rule; figures and reports/selection.json.

Training rows exclude corrupted labels. Test metrics are reported twice: on every test
row (as Spotter's scoring will see them) and on clean rows only. Selection uses clean rows,
because no model can predict a corrupted label.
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
TRENDS = ("none", "feature", "linear")
COMPARED_TRENDS = ("feature", "linear")


def key(family: str, trend: str) -> str:
    return f"{family}[{trend}]"


def split_key(k: str) -> tuple[str, str]:
    fam, trend = k[:-1].split("[")
    return fam, trend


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


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "_pred"}


def run(P: Prepared, device: str, out_dir: Path, families=FAMILY_ORDER, log=print) -> dict:
    folds = rolling_origin_folds(P.train["date"], config.BACKTEST_TEST_MONTHS)
    results, skipped = {}, {}

    # 1. every family under both drift options
    for fam in families:
        for trend in COMPARED_TRENDS:
            try:
                r = backtest(P, fam, trend, device, folds)
            except ModelUnavailable as exc:
                skipped[fam] = str(exc)
                log(f"{fam:10s} skipped: {exc}")
                break
            results[key(fam, trend)] = r
            log(f"{key(fam, trend):20s} MAE ${r['mae_clean_mean']:.2f} +- {r['mae_clean_std']:.2f}  "
                f"bias {100 * r['bias_pct_mean']:+.2f}%  ({r['seconds']}s)")
    ranked = sorted(results, key=lambda k: results[k]["mae_clean_mean"])
    best_per_family = {}
    for k in ranked:
        best_per_family.setdefault(split_key(k)[0], k)
    family_ranking = list(best_per_family.values())

    # 2. blend of the two best configurations from different families
    top2 = family_ranking[:2]
    blend_folds = []
    for month, (_, test_idx) in zip(config.BACKTEST_TEST_MONTHS, folds):
        pred = (results[top2[0]]["_pred"].loc[test_idx] + results[top2[1]]["_pred"].loc[test_idx]) / 2
        blend_folds.append({"month": month, **_score(P, test_idx, pred.to_numpy())})
    blend = summarise(blend_folds) | {"members": top2}
    log(f"blend {top2} MAE ${blend['mae_clean_mean']:.2f}")

    # 3. drift evidence for the best family: 'none' on the folds, all three on the holdout
    lead_family = split_key(family_ranking[0])[0]
    h_train, h_test = holdout_split(P.train["date"], config.HOLDOUT_START)
    drift = {"family": lead_family, "rolling": {}, "holdout": {}}
    none = backtest(P, lead_family, "none", device, folds)
    for trend in TRENDS:
        r = none if trend == "none" else results[key(lead_family, trend)]
        drift["rolling"][trend] = strip(r)
        _, pred, _ = run_split(P, lead_family, trend, device, h_train, h_test)
        drift["holdout"][trend] = _score(P, h_test, pred.to_numpy())
        log(f"drift {lead_family}[{trend}] rolling ${r['mae_clean_mean']:.2f}  "
            f"holdout ${drift['holdout'][trend]['clean']['mae']:.2f}  bias {100 * drift['holdout'][trend]['clean']['bias_pct']:+.2f}%")

    # 4. cold cities for the three best families (each in its best drift option)
    cold = {}
    for k in family_ranking[:3]:
        fam, trend = split_key(k)
        rows = []
        for rep in range(config.COLD_CITY_REPEATS):
            tr_idx, te_idx, cities = cold_city_split(P.train, config.HOLDOUT_START, config.COLD_CITY_COUNT, config.SEED + rep)
            _, cold_pred, _ = run_split(P, fam, trend, device, tr_idx, te_idx)
            _, warm_pred, _ = run_split(P, fam, trend, device, h_train, te_idx)
            rows.append({"cities": cities, "cold": _score(P, te_idx, cold_pred.to_numpy())["clean"],
                         "warm": _score(P, te_idx, warm_pred.to_numpy())["clean"]})
        cold[k] = {"repeats": rows,
                   "cold_mae": float(np.mean([r["cold"]["mae"] for r in rows])),
                   "warm_mae": float(np.mean([r["warm"]["mae"] for r in rows]))}
        log(f"cold-city {k:20s} unseen ${cold[k]['cold_mae']:.2f}  vs seen ${cold[k]['warm_mae']:.2f}")

    # 5. the rule
    best = family_ranking[0]
    tied = [k for k in family_ranking if paired_tie(results[k], results[best])]
    tied.sort(key=lambda k: (cold.get(k, {}).get("cold_mae", np.inf), FAMILY_ORDER.index(split_key(k)[0])))
    chosen = tied[0]
    use_blend = (blend["mae_clean_mean"] < results[chosen]["mae_clean_mean"]
                 and not paired_tie(results[chosen], blend))
    fam, trend = split_key(chosen)
    winner = {
        "family": fam, "trend": trend, "config": chosen,
        "blend": [list(split_key(k)) for k in top2] if use_blend else None,
        "tied_with_best": tied,
        "rule": "lowest mean backtest MAE over family x drift option; configurations in a paired tie with the best "
                "are ranked by cold-city MAE, then simplicity; the blend is used only if reliably better (paired test)",
    }
    log(f"winner: {winner}")

    # 6. holdout diagnostics for the winner
    h_models, h_pred = winner_holdout(P, winner, device)

    summary = {
        "device": device, "skipped": skipped, "ranking": ranked, "family_ranking": family_ranking,
        "backtest": {k: strip(v) for k, v in results.items()},
        "blend": blend, "drift": drift, "cold_city": cold,
        "winner": winner, "winner_holdout": _score(P, h_test, h_pred.to_numpy()),
    }
    figures(P, summary, h_test, h_pred, h_models[0], out_dir)
    return summary


def winner_holdout(P: Prepared, winner: dict, device: str):
    """Fit the chosen model (every blend member) on Jan-Aug and predict Sep-Oct (log scale)."""
    h_train, h_test = holdout_split(P.train["date"], config.HOLDOUT_START)
    members = winner["blend"] or [[winner["family"], winner["trend"]]]
    h_models, h_preds = [], []
    for m_fam, m_trend in members:
        m, pred, _ = run_split(P, m_fam, m_trend, device, h_train, h_test)
        h_models.append(m)
        h_preds.append(pred)
    return h_models, sum(h_preds) / len(h_preds)


def redraw(P: Prepared, S: dict, device: str, out_dir: Path) -> None:
    """Redraw the selection figures from a saved selection.json, refitting only the holdout model."""
    h_models, h_pred = winner_holdout(P, S["winner"], device)
    figures(P, S, h_pred.index, h_pred, h_models[0], out_dir)


# ------------------------------------------------------------------ figures

LABELS = {"rpm_table": "Rate-per-mile table", "ridge": "Ridge regression", "lightgbm": "LightGBM",
          "xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "Neural network (MLP)"}
TREND_LABELS = {"none": "time ignored", "feature": "time as input", "linear": "drift removed + extrapolated"}


def label(k: str) -> str:
    fam, trend = split_key(k)
    return f"{LABELS[fam]}, {TREND_LABELS[trend]}"


def figures(P: Prepared, S: dict, h_test, h_pred, model, out_dir) -> None:
    BLUE, ORANGE, AQUA = config.SERIES[0], config.SERIES[1], config.SERIES[2]

    # 1. backtest comparison: one row per family, both drift options
    fams = [split_key(k)[0] for k in S["family_ranking"]][::-1]
    fig, ax = plots.new_figure(width=10.5, height=0.62 * len(fams) + 2.0)
    for i, fam in enumerate(fams):
        for trend, color, dy in (("feature", ORANGE, 0.14), ("linear", BLUE, -0.14)):
            r = S["backtest"].get(key(fam, trend))
            if r is None:
                continue
            fold_mae = [f["clean"]["mae"] for f in r["folds"]]
            ax.scatter(fold_mae, [i + dy] * len(fold_mae), s=12, color=config.CONTEXT_GRAY, zorder=2,
                       label="One test month" if (i == 0 and trend == "linear") else None)
            ax.scatter([r["mae_clean_mean"]], [i + dy], s=55, color=color, zorder=3,
                       label=f"Mean of 4 months, {TREND_LABELS[trend]}" if i == 0 else None)
            ax.text(max(fold_mae) + 1.0, i + dy, f"${r['mae_clean_mean']:.2f}", va="center", fontsize=8.5)
    b = S["blend"]
    ax.scatter([b["mae_clean_mean"]], [len(fams)], s=55, color=AQUA, zorder=3, label="Blend of the best two")
    ax.text(b["mae_clean_mean"] + 1.0, len(fams), f"${b['mae_clean_mean']:.2f}", va="center", fontsize=8.5)
    ax.set_yticks(list(range(len(fams))) + [len(fams)],
                  [LABELS[f] for f in fams] + ["Blend: " + " + ".join(LABELS[split_key(k)[0]] for k in b["members"])])
    ax.grid(axis="y", visible=False)
    plots.dollars(ax, "x")
    ax.set_xlabel("Mean absolute error per load, clean test rows")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    w = S["winner"]
    chosen = "the blend" if w["blend"] else label(w["config"])
    ax.set_title(f"Backtest Jul-Oct, one month at a time. Chosen: {chosen}")
    plots.save(fig, "model_01_backtest_comparison", out_dir)

    # 2. drift handling
    d = S["drift"]
    fig, ax = plots.new_figure(width=9.5, height=4.2)
    x = np.arange(len(TRENDS))
    roll = [d["rolling"][t]["mae_clean_mean"] for t in TRENDS]
    hold = [d["holdout"][t]["clean"]["mae"] for t in TRENDS]
    ax.bar(x - 0.19, roll, width=0.36, color=BLUE, label="Backtest, 1-month horizon (mean of 4)")
    ax.bar(x + 0.19, hold, width=0.36, color=ORANGE, label="Holdout, 2-month horizon (train Jan-Aug, test Sep-Oct)")
    for xi, v in list(zip(x - 0.19, roll)) + list(zip(x + 0.19, hold)):
        ax.text(xi, v + 0.8, f"${v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, ["Time ignored", "Time as an input\n(trees hold the last level)", "Drift removed,\nthen extrapolated"])
    plots.dollars(ax)
    ax.set_ylabel("Mean absolute error")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    best_t = min(TRENDS, key=lambda t: d["holdout"][t]["clean"]["mae"])
    ax.set_title(f"{LABELS[d['family']]}: handling the drift matters more than the model choice")
    plots.subtitle(fig, f"Best on the two-month horizon: {TREND_LABELS[best_t]}. Bias on that holdout: "
                        + ", ".join(f"{TREND_LABELS[t]} {100 * d['holdout'][t]['clean']['bias_pct']:+.1f}%" for t in TRENDS))
    plots.save(fig, "model_02_drift_handling", out_dir)

    # 3. cold cities
    cold = S["cold_city"]
    ks = list(cold)
    fig, ax = plots.new_figure(width=9.5, height=3.9)
    x = np.arange(len(ks))
    warm = [cold[k]["warm_mae"] for k in ks]
    unseen = [cold[k]["cold_mae"] for k in ks]
    ax.bar(x - 0.19, warm, width=0.36, color=BLUE, label="City seen in training")
    ax.bar(x + 0.19, unseen, width=0.36, color=ORANGE, label="City removed from training")
    for xi, v in list(zip(x - 0.19, warm)) + list(zip(x + 0.19, unseen)):
        ax.text(xi, v + 0.6, f"${v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(x, [LABELS[split_key(k)[0]] for k in ks])
    plots.dollars(ax)
    ax.set_ylabel("Mean absolute error")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(unseen + warm) * 1.3)
    ax.legend(loc="upper left", ncol=2)
    extra = float(np.mean(np.array(unseen) - np.array(warm)))
    share = float(np.mean(np.array(unseen) / np.array(warm) - 1))
    ax.set_title(f"Loads touching an unseen city cost about ${extra:.0f} more ({100 * share:.0f}%)")
    plots.subtitle(fig, f"{config.COLD_CITY_COUNT} random cities held out of Jan-Aug training, {config.COLD_CITY_REPEATS} repeats; "
                        "test = their Sep-Oct loads. 12% of validation loads touch an unseen city.")
    plots.save(fig, "model_03_cold_cities", out_dir)

    # 4. holdout fit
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
    plots.subtitle(fig, f"Clean rows: MAE ${m['clean']['mae']:.2f}, MAPE {100 * m['clean']['mape']:.2f}%, bias {100 * m['clean']['bias_pct']:+.2f}%. "
                        f"All rows incl. corrupted labels: MAE ${m['all']['mae']:.2f}, RMSE ${m['all']['rmse']:.2f}.")
    plots.save(fig, "model_04_holdout_fit", out_dir)

    # 5. error by segment
    df = P.train.loc[h_test].assign(pred=pred, ape=np.abs(pred - y) / y)[clean]
    segs = {
        "Equipment": df.groupby("equipment")["ape"].mean().reindex(list(config.EQUIPMENT_TYPES)),
        "Distance": df.groupby(pd.cut(df["distance"], [0, 300, 750, 1500, 4000],
                                      labels=["<300 mi", "300-750", "750-1,500", ">1,500"]), observed=True)["ape"].mean(),
        "Month": df.groupby(df["date"].dt.month)["ape"].mean().rename(index={9: "Sep", 10: "Oct"}),
    }
    fig, axes = plots.new_figure(1, 3, width=12, height=3.9, sharey=True)
    fig.subplots_adjust(top=0.78)
    for ax, (title, s) in zip(axes, segs.items()):
        ax.bar(s.index.astype(str), 100 * s.values, color=BLUE, width=0.6)
        for i, v in enumerate(100 * s.values):
            ax.text(i, v + 0.03, f"{v:.2f}%", ha="center", fontsize=8.5)
        ax.set_title(title, fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean absolute % error")
    fig.suptitle("Holdout error by segment, Sep-Oct", x=0.01, y=0.99, ha="left", fontweight="bold", fontsize=12.5)
    plots.save(fig, "model_05_error_by_segment", out_dir)

    # 6. importance (boosting models only)
    try:
        imp = model.importance()
    except AttributeError:
        imp = None
    if imp is not None:
        # Distance carries almost all the gain on log(rate); the chart shows how the rest splits.
        distance_cols = ["distance", "log_distance", "haversine"]
        share = imp / imp.sum()
        rest = share.drop(distance_cols, errors="ignore")
        rest = (rest / rest.sum()).sort_values().tail(14)
        fig, ax = plots.new_figure(width=9, height=5.0)
        ax.barh(rest.index, 100 * rest.values, color=BLUE, height=0.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Share of the gain left after the distance features (%)")
        ax.set_title(f"{LABELS[model.model.name] if hasattr(model, 'model') else 'Model'}: distance carries "
                     f"{100 * share.reindex(distance_cols).sum():.1f}% of the gain; the rest splits like this")
        plots.subtitle(fig, "Gain importance of the holdout model (trained Jan-Aug). Distance features: distance, log distance, "
                            "straight-line distance.")
        plots.save(fig, "model_06_feature_importance", out_dir)


def write(summary: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str))


def split_check(P: Prepared, family: str, trend: str, device: str, rolling_mae: float, log=print) -> dict:
    """Score the chosen configuration under shuffled 5-fold cross-validation, to measure how
    much a random split would overstate accuracy next to the time-ordered backtest."""
    from sklearn.model_selection import KFold
    clean_idx = P.train.index[P.clean.to_numpy()]
    maes = []
    for tr, te in KFold(5, shuffle=True, random_state=config.SEED).split(clean_idx):
        _, pred, _ = run_split(P, family, trend, device, clean_idx[tr], clean_idx[te])
        maes.append(_score(P, clean_idx[te], pred.to_numpy())["clean"]["mae"])
        log(f"random fold MAE ${maes[-1]:.2f}")
    return {"family": family, "trend": trend, "random_kfold_mae": float(np.mean(maes)),
            "random_kfold_folds": maes, "rolling_mae": rolling_mae}
