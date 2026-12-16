"""Exploratory analysis: one figure per finding, and the numbers behind every cleaning rule.

Run with `python -m freight eda`. Writes reports/figures/eda_*.png and reports/eda_summary.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from freight import config, plots
from freight.cleaning import clean_features, daily_market_index, label_log_ratio
from freight.data import load_train, load_validation
from freight.features import FEATURES, build_features, haversine_miles

BLUE, ORANGE, AQUA = config.SERIES[0], config.SERIES[1], config.SERIES[2]


def reference_residuals(df: pd.DataFrame) -> pd.Series:
    """log(rate) minus a log-linear fit with no time terms: what the inputs leave unexplained.
    quote_signal is left out because its effect flips sign by month (H9)."""
    X = np.column_stack([
        np.ones(len(df)),
        np.log(df["distance"].to_numpy(float)),
        (df["equipment"] == "Reefer").to_numpy(float),
        (df["equipment"] == "Flatbed").to_numpy(float),
        df["market_index"].to_numpy(float),
        (df["weight"].fillna(df["weight"].median()) / 1e4).to_numpy(float),
    ])
    y = np.log(df[config.TARGET].to_numpy(float))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return pd.Series(y - X @ beta, index=df.index)


# ---------------------------------------------------------------- figures


def fig_data_quality(raw_tr, tr, raw_va, va, out_dir) -> dict:
    issues = {
        "Negative weight": (raw_tr["weight"] < 0, raw_va["weight"] < 0),
        "Weight at a clip limit (5,000 / 47,500 lb)": (tr["weight_clipped"], va["weight_clipped"]),
        "Weight missing": (tr["weight_missing"], va["weight_missing"]),
        "Market index missing": (tr["market_index_missing"], va["market_index_missing"]),
        "Distance at the 70-mile minimum": (tr["distance_at_floor"], va["distance_at_floor"]),
        "Corrupted rate (labels exist only in training)": (tr["label_outlier"], None),
    }
    counts = {k: {"train": int(a.sum()), "validation": None if b is None else int(b.sum())} for k, (a, b) in issues.items()}

    fig, ax = plots.new_figure(width=10, height=4.4)
    names = list(issues)[::-1]
    y = np.arange(len(names))
    h = 0.36
    for offset, label, color, n_rows, key in ((h / 2, "Training (48,000 rows)", BLUE, len(tr), "train"),
                                              (-h / 2, "Validation (12,000 rows)", ORANGE, len(va), "validation")):
        vals = [counts[n][key] for n in names]
        pct = [np.nan if v is None else 100 * v / n_rows for v in vals]
        ax.barh(y + offset, pct, height=h - 0.04, color=color, label=label)
        for yi, v, p in zip(y + offset, vals, pct):
            if v is not None:
                ax.text(p + 0.03, yi, f"{v:,}  ({p:.1f}%)", va="center", fontsize=8.5, color=config.INK_SECONDARY)
    ax.set_yticks(y, names)
    ax.set_xlabel("Share of rows (%)")
    ax.set_xlim(0, max(3.4, ax.get_xlim()[1] * 1.15))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("The same problems appear in both files; validation has about twice the missing values")
    plots.subtitle(fig, "Validation rows cannot be dropped, so every feature rule also runs at prediction time.")
    plots.save(fig, "eda_01_data_quality", out_dir)
    return counts


def fig_label_outliers(tr, out_dir) -> dict:
    r = tr["label_log_ratio"]
    thr = config.LABEL_OUTLIER_LOG_RATIO
    high, low = r[r > thr], r[r < -thr]
    stats = {
        "threshold_multiple": float(np.exp(thr)),
        "n_high": int(len(high)), "n_low": int(len(low)),
        "high_median_multiple": float(np.exp(high.median())),
        "low_median_multiple": float(np.exp(low.median())),
        "share_flagged": float((len(high) + len(low)) / len(r)),
        "body_within_0_3": float((r.abs() <= 0.3).mean()),
        "rows_between_0_3_and_threshold": int(((r.abs() > 0.3) & (r.abs() <= thr)).sum()),
    }
    fig, ax = plots.new_figure(width=10, height=4.4)
    bins = np.arange(-2.2, 2.25, 0.05)
    counts, edges = np.histogram(r.clip(-2.19, 2.19), bins)
    centers = (edges[:-1] + edges[1:]) / 2
    flagged = np.abs(centers) > thr
    ax.bar(centers[~flagged], counts[~flagged], width=0.045, color=BLUE, label="Kept for training")
    ax.bar(centers[flagged], counts[flagged], width=0.045, color=ORANGE, label="Flagged as corrupted, dropped")
    ax.set_yscale("log")
    for x in (-thr, thr):
        ax.axvline(x, color=config.INK_SECONDARY, linewidth=1)
    ax.text(thr + 0.04, counts.max() * 0.5, f"cut at x{np.exp(thr):.1f}", color=config.INK_SECONDARY, fontsize=9)
    ax.text(np.log(stats["high_median_multiple"]), counts[flagged].max() * 2.2,
            f"{stats['n_high']} rates at ~x{stats['high_median_multiple']:.1f}", ha="center", fontsize=9)
    ax.text(np.log(stats["low_median_multiple"]), counts[flagged].max() * 2.2,
            f"{stats['n_low']} rates at ~x{stats['low_median_multiple']:.2f}", ha="center", fontsize=9)
    ax.set_xlabel("log(actual rate / rate expected from distance, equipment, market and month)")
    ax.set_ylabel("Loads (log scale)")
    ax.legend(loc="upper left")
    ax.set_title(f"{100 * stats['share_flagged']:.1f}% of training rates sit in two clusters far from the rest")
    plots.subtitle(fig, f"{100 * stats['body_within_0_3']:.1f}% of rates are within x0.74-x1.35 of expected; "
                        f"{stats['rows_between_0_3_and_threshold']} fall between that body and the cut.")
    plots.save(fig, "eda_02_label_outliers", out_dir)
    return stats


def fig_rate_vs_distance(clean, out_dir) -> dict:
    fig, (a, b) = plots.new_figure(1, 2, width=11.5, height=4.6)
    sample = clean.sample(min(8000, len(clean)), random_state=config.SEED)
    for eq in config.EQUIPMENT_TYPES:
        s = sample[sample["equipment"] == eq]
        a.scatter(s["distance"], s[config.TARGET], s=3, alpha=0.35, color=config.EQUIPMENT_COLORS[eq], label=eq, linewidths=0)
    plots.log_axis(a, "x", [100, 200, 500, 1000, 2000, 3000])
    plots.log_axis(a, "y", [200, 500, 1000, 2000, 5000], dollars=True)
    a.set_xlabel("Distance (miles, log scale)"); a.set_ylabel("Posted rate (log scale)")
    a.legend(markerscale=4, loc="upper left")
    a.set_title("Rate grows almost in proportion to distance")

    buckets = [0, 150, 300, 500, 750, 1000, 1500, 2000, 2500, 4000]
    clean = clean.assign(rpm=clean[config.TARGET] / clean["distance"],
                         bucket=pd.cut(clean["distance"], buckets))
    med = clean.groupby(["bucket", "equipment"], observed=True)["rpm"].median().unstack()
    mids = [(l.left + l.right) / 2 for l in med.index]
    for eq in config.EQUIPMENT_TYPES:
        b.plot(mids, med[eq], marker="o", markersize=4, color=config.EQUIPMENT_COLORS[eq])
        b.text(mids[-1] + 60, med[eq].iloc[-1], eq, va="center", fontsize=9, color=config.INK)
    b.set_xlabel("Distance (miles)"); b.set_ylabel("Median rate per mile")
    b.yaxis.set_major_formatter(__import__("matplotlib").ticker.StrMethodFormatter("${x:.2f}"))
    b.set_xlim(0, mids[-1] + 450)
    b.set_title("Per mile, short loads cost more; Reefer costs most")
    plots.subtitle(fig, "Clean training rows. Right panel: median rate per mile within distance bands.")
    plots.save(fig, "eda_03_rate_vs_distance", out_dir)
    eq_med = clean.groupby("equipment")["rpm"].median()
    return {
        "median_rpm_by_equipment": eq_med.round(3).to_dict(),
        "reefer_premium": float(eq_med["Reefer"] / eq_med["Dry Van"] - 1),
        "flatbed_premium": float(eq_med["Flatbed"] / eq_med["Dry Van"] - 1),
        "rpm_under_150mi": float(clean.loc[clean["distance"] <= 150, "rpm"].median()),
        "rpm_over_2000mi": float(clean.loc[clean["distance"] > 2000, "rpm"].median()),
    }


def fig_weight(raw_tr, tr, out_dir) -> dict:
    w = raw_tr["weight"].dropna()
    pos, neg = w[w > 0], -w[w < 0]
    q = np.linspace(0.02, 0.98, 49)
    stats = {
        "negative": int((w < 0).sum()),
        "abs_negative_median": float(neg.median()), "positive_median": float(pos.median()),
        "at_cap": int((w.abs() == config.WEIGHT_CAP).sum()), "above_cap": int((w.abs() > config.WEIGHT_CAP).sum()),
        "at_floor": int((w.abs() == config.WEIGHT_FLOOR).sum()), "below_floor": int(((w.abs() > 0) & (w.abs() < config.WEIGHT_FLOOR)).sum()),
        "negative_rows_median_label_log_ratio": float(tr.loc[raw_tr["weight"] < 0, "label_log_ratio"].median()),
    }
    fig, (a, b) = plots.new_figure(1, 2, width=11.5, height=4.4, gridspec_kw={"width_ratios": [1.6, 1]})
    bins = np.arange(-50_000, 50_001, 1_000)
    a.hist(w[w > 0], bins=bins, color=BLUE, label="Positive")
    a.hist(w[w < 0], bins=bins, color=ORANGE, label="Negative")
    a.annotate(f"{stats['at_cap']:,} at exactly 47,500", xy=(47_500, stats["at_cap"] * 1.08), xytext=(2_000, stats["at_cap"] * 1.45),
               fontsize=9, color=config.INK, arrowprops={"arrowstyle": "-", "color": config.INK_SECONDARY, "lw": 0.8})
    plots.thousands(a, "x")
    a.set_xlabel("Weight as recorded (lb)"); a.set_ylabel("Loads")
    a.legend(loc="upper left")
    a.set_title("Weights stop at 47,500 lb, and some are negative")
    b.scatter(pos.quantile(q), neg.quantile(q), s=14, color=ORANGE, zorder=3)
    lim = [5_000, 47_500]
    b.plot(lim, lim, color=config.INK_SECONDARY, linewidth=1)
    plots.thousands(b, "x"); plots.thousands(b, "y")
    b.set_xlabel("Positive weights, quantiles (lb)"); b.set_ylabel("|Negative weights|, quantiles (lb)")
    b.set_title("Flipped, they match the positives")
    plots.subtitle(fig, f"Rule: weight = |weight|, with a flag for the clip limits. Rates on negative-weight rows are normal "
                        f"(median log ratio {stats['negative_rows_median_label_log_ratio']:+.3f}).")
    plots.save(fig, "eda_04_weight", out_dir)
    return stats


def fig_market_and_drift(train_raw, valid_raw, clean, out_dir) -> dict:
    daily_tr = train_raw.groupby("date")["market_index"].mean()
    daily_va = valid_raw.groupby("date")["market_index"].mean()
    within = train_raw.groupby("date")["market_index"].std().mean()
    resid = reference_residuals(clean)
    weekly = resid.groupby(clean["date"].dt.to_period("W").dt.start_time).mean()
    t = (clean["date"] - clean["date"].min()).dt.days.to_numpy()
    slope, intercept = np.polyfit(t, resid.to_numpy(), 1)
    stats = {
        "within_day_std": float(within), "between_day_std": float(daily_tr.std()),
        "monthly_index": {str(k): round(float(v), 4) for k, v in
                          pd.concat([daily_tr, daily_va]).groupby(lambda d: d.strftime("%Y-%m")).mean().items()},
        "residual_slope_per_30_days": float(slope * 30),
        "residual_first_month": float(resid[clean["date"].dt.month == 1].mean()),
        "residual_last_month": float(resid[clean["date"].dt.month == 10].mean()),
    }
    fig, (a, b) = plots.new_figure(2, 1, width=11, height=6.6, sharex=True)
    a.plot(daily_tr.index, daily_tr.values, color=BLUE, linewidth=1.6, label="Training period")
    a.plot(daily_va.index, daily_va.values, color=ORANGE, linewidth=1.6, label="Validation period (to predict)")
    a.set_ylabel("Daily mean market index")
    a.legend(loc="upper right")
    a.set_title("The market index peaks in May and is back near January's level for Nov-Dec")
    b.plot(weekly.index, weekly.values, color=BLUE, marker="o", markersize=3.5, linewidth=1.4)
    dates = pd.date_range(clean["date"].min(), clean["date"].max())
    tt = (dates - clean["date"].min()).days.to_numpy()
    b.plot(dates, intercept + slope * tt, color=config.INK_SECONDARY, linewidth=1.2)
    b.axhline(0, color=config.AXIS, linewidth=1)
    b.text(dates[-1], intercept + slope * tt[-1] + 0.006, f"trend +{100 * slope * 30:.2f}% a month", ha="right", fontsize=9)
    b.set_ylabel("Weekly mean residual (log)")
    b.set_title("Rates drift up through the year in a way no input explains")
    plots.subtitle(fig, "Bottom: log(rate) minus a fit on distance, equipment, market index and weight, clean training rows. "
                        "The drift has to be handled when predicting Nov-Dec.")
    plots.save(fig, "eda_05_market_index_and_drift", out_dir)
    return stats


def fig_road_factor(train, out_dir) -> dict:
    hav = haversine_miles(train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"])
    road = train["distance"] / hav
    floor = train["distance"] <= config.DISTANCE_FLOOR
    lanes = train[road.between(1.05, 1.45)].groupby(["pickup", "delivery"])["distance"].median().rename("lane_distance")
    lane_rate = train[road.between(1.05, 1.45)].groupby(["pickup", "delivery", "equipment"])[config.TARGET].median().rename("lane_rate")
    high = train[(road > 1.45) & ~floor].join(lanes, on=["pickup", "delivery"]).join(lane_rate, on=["pickup", "delivery", "equipment"]).dropna(subset=["lane_distance", "lane_rate"])
    stats = {
        "road_factor_median": float(road.median()), "road_factor_p99": float(road.quantile(0.99)),
        "rows_above_1_45": int((road > 1.45).sum()), "of_which_at_floor": int(((road > 1.45) & floor).sum()),
        "high_rows_distance_vs_lane_median": float((high["distance"] / high["lane_distance"]).median()),
        "high_rows_rate_vs_lane_median": float((high[config.TARGET] / high["lane_rate"]).median()),
        "floor_rows_haversine_max": float(hav[floor].max()),
    }
    fig, ax = plots.new_figure(width=10, height=4.4)
    ax.scatter(hav[~floor], road[~floor], s=3, alpha=0.3, color=BLUE, linewidths=0, label="Stated distance")
    ax.scatter(hav[floor], road[floor], s=14, color=ORANGE, label="Stated distance = 70 mi (minimum)", zorder=3)
    plots.log_axis(ax, "x", [10, 30, 100, 300, 1000, 3000])
    plots.log_axis(ax, "y", [1, 1.2, 1.5, 2, 3, 5, 10], decimals=1)
    ax.set_xlabel("Straight-line distance between the cities (miles, log scale)")
    ax.set_ylabel("Stated distance / straight-line (log scale)")
    ax.legend(loc="upper right", markerscale=2)
    ax.set_title("Stated distances look wrong only on short lanes, where roads detour and 70 mi is the minimum")
    plots.subtitle(fig, f"Where the ratio passes 1.45, the stated distance is {stats['high_rows_distance_vs_lane_median']:.2f}x the lane's "
                        f"median and the rate is {stats['high_rows_rate_vs_lane_median']:.2f}x the lane's median rate: "
                        "the rate follows the stated distance, so distances are kept as given.")
    plots.save(fig, "eda_06_road_factor", out_dir)
    return stats


def fig_cities(train, valid, out_dir) -> dict:
    def table(df):
        rows = pd.concat([df[[e, f"{e}_lat", f"{e}_lon"]].set_axis(["city", "lat", "lon"], axis=1) for e in ("pickup", "delivery")])
        return rows.drop_duplicates().set_index("city")
    tc, vc = table(train), table(valid)
    new = vc.loc[sorted(set(vc.index) - set(tc.index))]
    touches = valid["pickup"].isin(new.index) | valid["delivery"].isin(new.index)
    fig, ax = plots.new_figure(width=10, height=5.4)
    ax.scatter(tc["lon"], tc["lat"], s=22, color=BLUE, label=f"In training ({len(tc)} cities)", zorder=3)
    ax.scatter(new["lon"], new["lat"], s=40, color=ORANGE, label=f"Only in validation ({len(new)} cities)", zorder=4)
    for city, r in new.iterrows():
        ax.text(r["lon"] + 0.4, r["lat"] + 0.25, city, fontsize=8.5, color=config.INK)
    lane = tc.loc[[config.DECEMBER_LANE["pickup"], config.DECEMBER_LANE["delivery"]]]
    ax.plot(lane["lon"], lane["lat"], color=config.INK, linewidth=1.4, zorder=2)
    ax.text(lane["lon"].mean() + 0.5, lane["lat"].mean(), "December chart lane", fontsize=8.5, color=config.INK)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    ax.legend(loc="lower left")
    ax.set_title(f"{100 * touches.mean():.1f}% of validation loads touch a city never seen in training")
    plots.subtitle(fig, "Positions are as given in the data (they are shifted from the real cities but consistent per city). "
                        "Geography therefore enters the model as coordinates, never as city names.")
    plots.save(fig, "eda_07_cities", out_dir)
    return {"train_cities": int(len(tc)), "validation_only_cities": new.index.tolist(),
            "validation_rows_touching_new_city": int(touches.sum()), "share": float(touches.mean())}


def fig_december_lane(clean, out_dir) -> dict:
    lane = clean[(clean["pickup"] == config.DECEMBER_LANE["pickup"]) & (clean["delivery"] == config.DECEMBER_LANE["delivery"])]
    fig, ax = plots.new_figure(width=10, height=4.2)
    for eq in config.EQUIPMENT_TYPES:
        s = lane[lane["equipment"] == eq]
        ax.scatter(s["date"], s[config.TARGET], s=34, color=config.EQUIPMENT_COLORS[eq], label=f"{eq} ({len(s)})", zorder=3)
    plots.dollars(ax)
    ax.set_ylabel("Posted rate")
    ax.legend(loc="upper left", ncol=3)
    dv = lane.loc[lane["equipment"] == "Dry Van", config.TARGET]
    ax.set_title("Lexington to Fort Wayne in training: Dry Van loads paid "
                 f"\\${dv.min():,.0f}-\\${dv.max():,.0f}")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.18 * (hi - lo))
    plots.subtitle(fig, "The December chart predicts this lane (360 mi, Dry Van, 32,000 lb) for each day of December.")
    plots.save(fig, "eda_08_december_lane_history", out_dir)
    return {"loads": int(len(lane)), "dry_van_loads": int(len(dv)), "dry_van_min": float(dv.min()),
            "dry_van_median": float(dv.median()), "dry_van_max": float(dv.max())}


def fig_shift(tr, va, daily, out_dir) -> dict:
    """Adversarial validation: can a classifier tell training rows from validation rows?"""
    import lightgbm as lgb
    from sklearn.model_selection import cross_val_predict
    from sklearn.metrics import roc_auc_score

    time_cols = ["days_since_origin", "market_index_day", "market_index_roll7", "market_index_roll28", "day_of_week"]
    cols = [c for c in FEATURES if c not in time_cols]
    X = pd.concat([build_features(tr, daily), build_features(va, daily)], ignore_index=True)[cols]
    y = np.r_[np.zeros(len(tr)), np.ones(len(va))]
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=config.SEED)
    p = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, p)
    clf.fit(X, y)
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=cols)
    imp = (imp / imp.sum()).sort_values(ascending=True).tail(8)
    no_mi = [c for c in cols if c != "market_index"]
    p2 = cross_val_predict(clf, X[no_mi], y, cv=5, method="predict_proba")[:, 1]
    auc_no_mi = roc_auc_score(y, p2)

    fig, (a, b) = plots.new_figure(1, 2, width=12.5, height=4.4)
    fig.subplots_adjust(wspace=0.55)
    bins = np.linspace(0.6, 1.5, 46)
    a.hist(tr["market_index"], bins=bins, density=True, color=BLUE, alpha=0.85, label="Training (Jan-Oct)")
    a.hist(va["market_index"], bins=bins, density=True, color=ORANGE, alpha=0.75, label="Validation (Nov-Dec)")
    a.set_xlabel("Market index"); a.set_ylabel("Density")
    a.legend(loc="upper right")
    a.set_title("Nov-Dec sits in the lower part of the range")
    b.barh(imp.index, imp.values, color=BLUE, height=0.6)
    b.set_xlabel("Share of the classifier's gain")
    b.grid(axis="y", visible=False)
    b.set_title(f"Telling the files apart: AUC {auc:.2f}")
    plots.subtitle(fig, f"A classifier separating training from validation rows on non-time inputs reaches AUC {auc:.2f}, "
                        f"most of it from the market index; without it the AUC is {auc_no_mi:.2f} (0.5 = indistinguishable).")
    plots.save(fig, "eda_09_train_vs_validation_shift", out_dir)
    return {"adversarial_auc": float(auc), "adversarial_auc_without_market_index": float(auc_no_mi),
            "top_features": imp.sort_values(ascending=False).round(3).to_dict()}


def fig_quarter_cycle(clean, out_dir) -> dict:
    """H8: after removing the yearly drift, is there a cycle inside each quarter?"""
    resid = reference_residuals(clean)
    t = (clean["date"] - clean["date"].min()).dt.days.to_numpy(float)
    slope, intercept = np.polyfit(t, resid.to_numpy(), 1)
    detrended = resid - (intercept + slope * t)
    period = clean["date"].dt.to_period("Q")
    day_q = (clean["date"] - period.dt.start_time).dt.days
    month_q = (clean["date"].dt.month - 1) % 3 + 1
    week_q = (day_q // 7).clip(upper=12)
    profile = detrended.groupby([period.astype(str), week_q]).mean().unstack(0)
    by_month = detrended.groupby([period.astype(str), month_q]).mean().unstack(0)
    full = [q for q in profile.columns if q != "2025Q4"]
    corr = profile[full].corr()
    stats = {
        "trend_per_30_days": float(slope * 30),
        "mean_by_month_of_quarter": {q: {int(m): round(float(v), 4) for m, v in by_month[q].dropna().items()}
                                     for q in by_month.columns},
        "profile_correlation_min": float(corr.where(~np.eye(len(full), dtype=bool)).min().min()),
        "variance": {"raw": float(resid.var()), "after_trend": float(detrended.var()),
                     "after_trend_and_month_of_quarter":
                         float((detrended - detrended.groupby(month_q).transform("mean")).var())},
    }
    fig, ax = plots.new_figure(width=10, height=4.8)
    colors = {"2025Q1": config.SERIES[0], "2025Q2": config.SERIES[1], "2025Q3": config.SERIES[2]}
    for q in profile.columns:
        days = profile.index * 7 + 3
        if q in colors:
            ax.plot(days, profile[q], color=colors[q], linewidth=2, marker="o", markersize=4, label=q.replace("2025", ""))
        else:
            ax.plot(days, profile[q], color=config.CONTEXT_GRAY, linewidth=2, marker="o", markersize=4,
                    label="Q4 (October only)")
    ax.axhline(0, color=config.AXIS, linewidth=1)
    ax.set_xlabel("Day of quarter (weekly means)")
    ax.set_ylabel("Residual after the drift (log)")
    ax.legend(loc="upper left")
    ax.set_title("Rates rise through the last month of every quarter, and December ends Q4")
    plots.subtitle(fig, "Clean training rows: log(rate) minus the no-time fit of eda_05 and its linear drift. "
                        f"Quarter profiles correlate at least {stats['profile_correlation_min']:.2f} with each other.")
    plots.save(fig, "eda_10_quarter_cycle", out_dir)
    return stats


def fig_quote_signal_regimes(tr, va, out_dir) -> dict:
    """H9: quote_signal tracks rate per mile almost exactly, but the sign flips by month and in
    some months there is no link at all. Its correlation with distance needs no labels, so it
    shows which regime November and December are in."""
    both = pd.concat([tr.assign(period="train"), va.assign(period="validation")], ignore_index=True)
    month = both["date"].dt.to_period("M")
    rpm = both[config.TARGET] / both["distance"]
    with_rate = {str(m): float(g["quote_signal"].corr(rpm.loc[g.index]))
                 for m, g in both[both["period"] == "train"].groupby(month)}
    with_dist = {str(m): float(np.corrcoef(g["quote_signal"], np.log(g["distance"]))[0, 1])
                 for m, g in both.groupby(month)}
    fig, (a, b) = plots.new_figure(1, 2, width=12, height=4.8, sharey=True)
    labels = [pd.Period(m).strftime("%b") for m in with_dist]
    a.bar(labels[:len(with_rate)], list(with_rate.values()), color=BLUE, width=0.7)
    a.set_title("Link to rate per mile (labelled months)")
    a.set_ylabel("Correlation with quote_signal")
    colors = [BLUE if m in with_rate else ORANGE for m in with_dist]
    b.bar(labels, list(with_dist.values()), color=colors, width=0.7)
    b.set_title("Link to log distance (needs no labels)")
    for ax in (a, b):
        ax.axhline(0, color=config.AXIS, linewidth=1)
        ax.set_ylim(-1.1, 1.45)
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    for m in ("2025-08", "2025-11", "2025-12"):
        i = list(with_dist).index(m)
        b.text(i, 0.05, f"{with_dist[m]:+.2f}", ha="center", va="bottom", rotation=90, fontsize=9, color=config.INK)
    from matplotlib.patches import Patch
    b.legend(handles=[Patch(color=BLUE, label="Training months"), Patch(color=ORANGE, label="Validation months (to predict)")],
             loc="upper left")
    fig.suptitle("quote_signal flips sign month to month, and in Aug, Nov and Dec it carries nothing",
                 y=1.02, fontsize=14, fontweight="bold")
    plots.subtitle(fig, "Clean training rows and all validation rows. Inside a month quote_signal tracks rate per mile at "
                        "|r| = 0.99, so it also tracks distance. In Nov-Dec it tracks neither: it is left out of every model.")
    plots.save(fig, "eda_11_quote_signal_regimes", out_dir)
    return {"corr_with_rate_per_mile": {k: round(v, 3) for k, v in with_rate.items()},
            "corr_with_log_distance": {k: round(v, 3) for k, v in with_dist.items()}}


def calendar_effects(clean) -> dict:
    resid = reference_residuals(clean)
    hol = {"New Year": "2025-01-01", "Memorial Day": "2025-05-26", "Independence Day": "2025-07-04", "Labor Day": "2025-09-01"}
    out = {}
    for name, d in hol.items():
        d = pd.Timestamp(d)
        near = (clean["date"] - d).abs() <= pd.Timedelta(days=3)
        same_month = clean["date"].dt.month == d.month
        out[name] = {"within_3_days": float(resid[near].mean()), "same_month": float(resid[same_month].mean())}
    out["day_of_week"] = resid.groupby(clean["date"].dt.dayofweek).mean().round(4).to_dict()
    return out


def run(data_dir=config.DATA_DIR, out_dir=config.FIGURES_DIR, summary_path=config.REPORTS_DIR / "eda_summary.json") -> dict:
    train_raw, valid_raw = load_train(data_dir), load_validation(data_dir)
    daily = daily_market_index(train_raw, valid_raw)
    tr, va = clean_features(train_raw, daily), clean_features(valid_raw, daily)
    tr["label_log_ratio"] = label_log_ratio(tr)
    tr["label_outlier"] = tr["label_log_ratio"].abs() > config.LABEL_OUTLIER_LOG_RATIO
    clean = tr[~tr["label_outlier"]]

    summary = {
        "rows": {"train": len(tr), "validation": len(va)},
        "date_range": {"train": [str(tr["date"].min().date()), str(tr["date"].max().date())],
                       "validation": [str(va["date"].min().date()), str(va["date"].max().date())]},
        "data_quality": fig_data_quality(train_raw, tr, valid_raw, va, out_dir),
        "H5_label_outliers": fig_label_outliers(tr, out_dir),
        "rate_structure": fig_rate_vs_distance(clean, out_dir),
        "H1_H2_weight": fig_weight(train_raw, tr, out_dir),
        "H3_H6_market_index_and_drift": fig_market_and_drift(train_raw, valid_raw, clean, out_dir),
        "H4_distance": fig_road_factor(train_raw, out_dir),
        "cold_start_cities": fig_cities(train_raw, valid_raw, out_dir),
        "december_lane": fig_december_lane(clean, out_dir),
        "train_vs_validation_shift": fig_shift(tr, va, daily, out_dir),
        "H7_calendar": calendar_effects(clean),
        "H8_quarter_cycle": fig_quarter_cycle(clean, out_dir),
        "H9_quote_signal": fig_quote_signal_regimes(clean, va, out_dir),
    }
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(summary, indent=2, default=str))
    return summary
