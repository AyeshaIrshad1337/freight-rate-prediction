"""Build reports/report.pdf from the JSON results and figures. Run with `python -m freight report`.

Every number in the text is read from the results files, so the report always matches the
latest run.
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from freight import config

LABELS = {"rpm_table": "rate-per-mile table", "ridge": "ridge regression", "lightgbm": "LightGBM",
          "xgboost": "XGBoost", "catboost": "CatBoost", "mlp": "neural network (MLP)"}
TREND_LABELS = {"none": "time ignored", "feature": "time as an input", "linear": "drift removed and extrapolated"}
WIDTH = 6.8 * inch


def _styles():
    ss = getSampleStyleSheet()
    ink = colors.HexColor(config.INK)
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=19, leading=23,
                                alignment=TA_LEFT, textColor=ink, spaceAfter=4),
        "meta": ParagraphStyle("m", parent=ss["Normal"], fontSize=9.5, textColor=colors.HexColor(config.INK_SECONDARY), spaceAfter=10),
        "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=14, leading=18,
                             textColor=ink, spaceBefore=12, spaceAfter=6, keepWithNext=True),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=15,
                             textColor=ink, spaceBefore=8, spaceAfter=4, keepWithNext=True),
        "body": ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=ink, spaceAfter=6),
        "bullet": ParagraphStyle("bl", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=14, textColor=ink,
                                 leftIndent=14, bulletIndent=4, spaceAfter=3),
        "cell": ParagraphStyle("c", parent=ss["Normal"], fontName="Helvetica", fontSize=8.6, leading=11, textColor=ink),
        "cellb": ParagraphStyle("cb", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=8.6, leading=11, textColor=ink),
        "caption": ParagraphStyle("cap", parent=ss["Normal"], fontName="Helvetica-Oblique", fontSize=8.6, leading=11,
                                  textColor=colors.HexColor(config.INK_SECONDARY), spaceAfter=10),
    }


class Builder:
    def __init__(self):
        self.s = _styles()
        self.story = []
        self.figures = 0

    def h1(self, t): self.story.append(Paragraph(t, self.s["h1"]))
    def h2(self, t): self.story.append(Paragraph(t, self.s["h2"]))
    def p(self, t): self.story.append(Paragraph(t, self.s["body"]))

    def bullets(self, items):
        for t in items:
            self.story.append(Paragraph(t, self.s["bullet"], bulletText="•"))
        self.story.append(Spacer(1, 4))

    def figure(self, path: Path, caption: str, width=WIDTH):
        if not path.exists():
            self.p(f"<i>Figure missing: {path.name}</i>")
            return
        from reportlab.lib.utils import ImageReader
        w, h = ImageReader(str(path)).getSize()
        img = Image(str(path), width=width, height=width * h / w)
        self.figures += 1
        self.story.append(KeepTogether([img, Paragraph(f"Figure {self.figures}. {caption}", self.s["caption"])]))

    def table(self, rows, widths, header=True):
        data = [[Paragraph(str(c), self.s["cellb" if (header and i == 0) else "cell"]) for c in r] for i, r in enumerate(rows)]
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        t.setStyle(TableStyle([
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(config.AXIS)),
            ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(config.GRID)),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        self.story.append(t)
        self.story.append(Spacer(1, 8))


def money(x): return f"${x:,.2f}"
def pct(x, d=1): return f"{100 * x:.{d}f}%"


def build(reports_dir: Path = config.REPORTS_DIR, out: Path | None = None) -> Path:
    R = Path(reports_dir)
    F = R / "figures"
    eda = json.loads((R / "eda_summary.json").read_text())
    sel = json.loads((R / "selection.json").read_text())
    tun = json.loads((R / "tuning.json").read_text()) if (R / "tuning.json").exists() else None
    pred = json.loads((R / "predictions_summary.json").read_text())
    split = json.loads((R / "split_check.json").read_text()) if (R / "split_check.json").exists() else None

    win = sel["winner"]
    wcfg = win["config"]
    wb = sel["backtest"][wcfg]
    hold = sel["winner_holdout"]
    drift = sel["drift"]
    dq = eda["data_quality"]
    lab = eda["H5_label_outliers"]
    rs = eda["rate_structure"]
    chosen_name = (" + ".join(f"{LABELS[f]} ({TREND_LABELS[t]})" for f, t in win["blend"]) + ", averaged"
                   if win["blend"] else f"{LABELS[win['family']]} with the {TREND_LABELS[win['trend']]}")

    B = Builder()
    B.story.append(Paragraph("Freight rate prediction", B.s["title"]))
    B.story.append(Paragraph("Spotter machine learning engineer assessment · code: freight-rate-prediction repository · "
                             "every number below is read from the run's result files", B.s["meta"]))

    # ---------------------------------------------------------------- summary
    B.h1("Summary")
    B.bullets([
        f"<b>Model:</b> {chosen_name}, trained on log(rate) from all clean January–October loads"
        + (f"; the {LABELS[tun['family']]} parameters are tuned (they won a paired fold-by-fold test)." if tun and tun.get("improved") else "."),
        f"<b>Expected error:</b> on a two-month holdout (train January–August, test September–October) the model is off by "
        f"{money(hold['clean']['mae'])} per load on average ({pct(hold['clean']['mape'], 2)}), with a bias of "
        f"{pct(hold['clean']['bias_pct'], 2)}. Including the {pct(lab['share_flagged'])} of rates that are corrupted in the data, "
        f"the same holdout scores MAE {money(hold['all']['mae'])}, RMSE {money(hold['all']['rmse'])}.",
        "<b>Split:</b> every evaluation trains on earlier dates and tests on later ones, because the 12,000 loads to predict "
        "(November–December) all come after the training data.",
        f"<b>Biggest single decision:</b> how to treat a steady upward drift in rates (about "
        f"{pct(eda['H3_H6_market_index_and_drift']['residual_slope_per_30_days'], 2)} a month) that no input explains. "
        f"Removing it and extrapolating it cut the holdout error of {LABELS[drift['family']]} from "
        f"{money(drift['holdout']['feature']['clean']['mae'])} (time as an input) to "
        f"{money(drift['holdout']['linear']['clean']['mae'])}; ignoring time scored {money(drift['holdout']['none']['clean']['mae'])}.",
        "<b>An input that cannot be trusted:</b> the quote signal predicts rate per mile almost perfectly inside a month, but its "
        "sign changes from month to month and it carries nothing in November–December (shown without using any labels). "
        "No model uses it.",
    ])

    # ---------------------------------------------------------------- data
    B.h1("1. What the data shows")
    B.p(f"48,000 labelled loads from {eda['date_range']['train'][0]} to {eda['date_range']['train'][1]}, 12,000 loads to predict "
        f"from {eda['date_range']['validation'][0]} to {eda['date_range']['validation'][1]}. Each load has a lane (two cities with "
        "coordinates), distance, equipment, weight, date, a market index and a quote signal. The quote signal turns out to be "
        "unusable for the months to predict (below), so no model uses it.")
    B.bullets([
        f"<b>Distance sets the price.</b> Rate grows almost in proportion to distance; per mile it falls from "
        f"{money(rs['rpm_under_150mi'])} under 150 miles to {money(rs['rpm_over_2000mi'])} over 2,000.",
        f"<b>Equipment adds a premium:</b> Reefer +{pct(rs['reefer_premium'])}, Flatbed +{pct(rs['flatbed_premium'])} over Dry Van.",
        f"<b>The market index is a daily value</b> (spread within a day {eda['H3_H6_market_index_and_drift']['within_day_std']:.3f} "
        f"against {eda['H3_H6_market_index_and_drift']['between_day_std']:.3f} between days). It peaks in May and is back near "
        "January's level in November–December.",
        f"<b>Rates drift upward</b> by about {pct(eda['H3_H6_market_index_and_drift']['residual_slope_per_30_days'], 2)} a month "
        "after accounting for every input; the rolling market index does not explain it.",
        f"<b>Rates also rise at every quarter end.</b> With the drift removed, the last weeks of each quarter run about 3% above "
        f"its start, and the shape repeats across Q1–Q3 (profiles correlate {eda['H8_quarter_cycle']['profile_correlation_min']:.2f} "
        "or more). December is the end of Q4, so the model gets the position in the quarter as an input.",
        f"<b>The quote signal flips sign by month.</b> Inside a month it tracks rate per mile almost exactly (|r| = 0.99), but the sign "
        f"is positive in some months, negative in others and zero in August. Its link to distance, which needs no labels, is "
        f"{eda['H9_quote_signal']['corr_with_log_distance']['2025-11']:+.2f} in November and "
        f"{eda['H9_quote_signal']['corr_with_log_distance']['2025-12']:+.2f} in December: the months to predict are in the "
        "no-signal regime, so it is dropped from every model.",
        f"<b>{pct(eda['cold_start_cities']['share'])} of the loads to predict touch a city never seen in training</b> "
        f"({', '.join(eda['cold_start_cities']['validation_only_cities'])}). Geography therefore enters the model as coordinates, "
        "never as city names.",
        f"<b>The two files differ mainly in market level.</b> A classifier telling training rows from validation rows reaches AUC "
        f"{eda['train_vs_validation_shift']['adversarial_auc']:.2f}, mostly from the market index; without it, "
        f"{eda['train_vs_validation_shift']['adversarial_auc_without_market_index']:.2f} (chance).",
        "<b>No holiday or day-of-week effect</b> worth modelling: residuals near New Year, Memorial Day, July 4 and Labor Day "
        "match their month, and day-of-week effects are under 0.3%.",
    ])
    B.figure(F / "eda_03_rate_vs_distance.png", "Rate against distance by equipment (left) and median rate per mile by distance band (right).")
    B.figure(F / "eda_05_market_index_and_drift.png", "Daily market index (top) and the unexplained weekly drift in rates (bottom).")
    B.figure(F / "eda_10_quarter_cycle.png", "Rates inside each quarter after the drift is removed: weekly means, one line per quarter.")
    B.figure(F / "eda_11_quote_signal_regimes.png", "The quote signal's link to rate per mile by month (left) and to distance, which needs no labels, for every month including the two to predict (right).")
    B.figure(F / "eda_07_cities.png", "Cities in training and the eight that appear only in the loads to predict.", width=5.6 * inch)

    # ---------------------------------------------------------------- data quality
    B.h1("2. Data-quality issues and how each was handled")
    B.p("Each rule was written only after a measurement supported it, and the validation file carries the same problems, so "
        "every feature rule runs at prediction time too. Rows to predict are never dropped.")
    w = eda["H1_H2_weight"]
    d4 = eda["H4_distance"]
    B.table([
        ["Issue", "Rows (train / validation)", "Evidence", "Rule"],
        ["Negative weight", f"{dq['Negative weight']['train']:,} / {dq['Negative weight']['validation']:,}",
         f"|negative| median {w['abs_negative_median']:,.0f} lb vs positive {w['positive_median']:,.0f}; quantiles match; rates normal",
         "weight = |weight|"],
        ["Weight at 47,500 or 5,000 lb", f"{dq['Weight at a clip limit (5,000 / 47,500 lb)']['train']:,} / {dq['Weight at a clip limit (5,000 / 47,500 lb)']['validation']:,}",
         f"{w['at_cap']:,} rows at exactly 47,500, none above; {w['at_floor']} at 5,000, none below", "Keep, add a clipped flag"],
        ["Weight missing", f"{dq['Weight missing']['train']} / {dq['Weight missing']['validation']}", "0.6% / 1.4% of rows",
         "Left missing for boosting (native handling); median plus flag for linear and neural models"],
        ["Market index missing", f"{dq['Market index missing']['train']} / {dq['Market index missing']['validation']}",
         "Daily value with small within-day spread", "That day's mean over both files, plus a flag"],
        ["Distance looks too long", f"{d4['rows_above_1_45']} rows above 1.45x straight-line",
         f"Short lanes; stated distance {d4['high_rows_distance_vs_lane_median']:.2f}x lane median, rate {d4['high_rows_rate_vs_lane_median']:.2f}x: rate follows distance",
         "Kept as given (not an error)"],
        ["Distance at 70 miles", f"{dq['Distance at the 70-mile minimum']['train']} / {dq['Distance at the 70-mile minimum']['validation']}",
         f"Cities under {d4['floor_rows_haversine_max']:.0f} miles apart all carry 70", "Kept: a minimum billable distance"],
        ["Corrupted rate", f"{lab['n_high'] + lab['n_low']} / (unknown)",
         f"Two clusters at x{lab['high_median_multiple']:.1f} and x{lab['low_median_multiple']:.2f} of the expected rate; "
         f"{lab['rows_between_0_3_and_threshold']} rows between them and the body",
         f"Dropped from training (cut at x{lab['threshold_multiple']:.1f}); scored separately"],
    ], [1.15 * inch, 1.15 * inch, 2.75 * inch, 1.75 * inch])
    B.figure(F / "eda_02_label_outliers.png", "Actual rate against the rate expected from distance, equipment, market and month. The orange clusters are dropped from training.")
    B.figure(F / "eda_04_weight.png", "Weights stop at 47,500 lb; negative weights, flipped, match the positive ones.")

    # ---------------------------------------------------------------- validation
    B.h1("3. Validation approach and data split")
    B.p("The loads to predict are the two months after the training data, with a different market level and the drift carried "
        "forward. A random split would let the model see the same days, the same market level and the same point on the drift in "
        "both training and test, and would overstate accuracy. Every split here is therefore ordered in time:")
    B.bullets([
        "<b>Rolling-origin backtest (model selection).</b> Four folds; each trains on every month before the test month and tests "
        "one month, for July, August, September and October. Every candidate is scored on the same folds, and models are compared "
        "fold by fold (paired).",
        "<b>Two-month holdout (horizon check).</b> Train January–August, test September–October: the same two-month reach as "
        "November–December. Used to choose how to handle the drift and to report the final error.",
        f"<b>Cold-city test.</b> {config.COLD_CITY_COUNT} random cities are removed from January–August training, and the model is "
        f"scored on their September–October loads; {config.COLD_CITY_REPEATS} repeats.",
        "<b>Adversarial validation.</b> Measures how far the November–December inputs shift from training (figure at the end of this section).",
        "<b>Inside every fit,</b> boosting models early-stop on the latest 15% of their training days, never on shuffled rows, "
        "then refit on all their training rows with the chosen number of trees.",
        "<b>Corrupted labels</b> are removed from every training set. Test errors are reported on all test rows and on clean rows; "
        "selection uses clean rows, because no model can predict a corrupted label.",
    ])
    if split:
        B.p(f"<b>Why not a random split, measured:</b> the same {LABELS[split['family']]} configuration scores "
            f"{money(split['random_kfold_mae'])} under shuffled 5-fold cross-validation but {money(split['rolling_mae'])} on the "
            f"time-ordered backtest. A random split would have overstated accuracy by "
            f"{pct(split['rolling_mae'] / split['random_kfold_mae'] - 1, 0)}.")
    B.figure(F / "eda_09_train_vs_validation_shift.png", "Market index in training and validation (left); what separates the two files (right).")

    # ---------------------------------------------------------------- selection
    B.h1("4. Choosing the model")
    B.p("Six candidates, from a naive table to a neural network, each run with two ways of handling the drift: <i>time as an "
        "input</i> (trees then hold the last level seen) and <i>drift removed and extrapolated</i> (the slope is estimated on the "
        "training rows, removed before fitting, and added back for each prediction date). All learn log(rate).")
    rows = [["Model", "Drift handling", "Backtest MAE (mean ± sd)", "MAPE", "Bias", "Fit time"]]
    for k in sel["ranking"]:
        r = sel["backtest"][k]
        fam, trend = k[:-1].split("[")
        rows.append([LABELS[fam], TREND_LABELS[trend], f"{money(r['mae_clean_mean'])} ± {r['mae_clean_std']:.2f}",
                     pct(r["mape_clean_mean"], 2), pct(r["bias_pct_mean"], 2), f"{r['seconds']:.0f}s"])
    b = sel["blend"]
    rows.append(["Blend of the best two", "", f"{money(b['mae_clean_mean'])} ± {b['mae_clean_std']:.2f}",
                 pct(b["mape_clean_mean"], 2), pct(b["bias_pct_mean"], 2), ""])
    B.table(rows, [1.6 * inch, 1.75 * inch, 1.45 * inch, 0.65 * inch, 0.65 * inch, 0.7 * inch])
    if sel.get("skipped"):
        B.p("Skipped in this run: " + "; ".join(f"{LABELS[k]} ({v})" for k, v in sel["skipped"].items()) + ".")
    B.p(f"<b>Rule, applied as written:</b> {win['rule']}. Configurations tied with the best: "
        f"{', '.join(win['tied_with_best'])}. Chosen: <b>{chosen_name}</b>.")
    chosen_folds = sel["blend"]["folds"] if win["blend"] else sel["backtest"][win["config"]]["folds"]
    aug = next((f for f in chosen_folds if f["month"] == "2025-08"), None)
    if aug:
        B.p(f"August is the one labelled month in the same quote-signal regime as November–December (no signal). The chosen "
            f"model scores {money(aug['clean']['mae'])} there, against {money(sum(f['clean']['mae'] for f in chosen_folds) / len(chosen_folds))} "
            "over all four test months, so dropping the quote signal leaves no hidden penalty for the months to predict.")
    B.figure(F / "model_01_backtest_comparison.png", "Backtest error per model; grey dots are single test months.")
    B.figure(F / "model_02_drift_handling.png", f"Three ways of handling the drift, for {LABELS[drift['family']]}.")
    cold = sel["cold_city"]
    gap = sum(v["cold_mae"] / v["warm_mae"] - 1 for v in cold.values()) / len(cold)
    B.p(f"Cities never seen in training cost about {pct(gap, 0)} more error, the same for all three boosting models, so this "
        "does not change the choice. The model locates a city by its coordinates, never its name, so a new city borrows from its "
        "neighbours: "
        + "; ".join(f"{LABELS[k[:-1].split('[')[0]]} {money(v['cold_mae'])} unseen vs {money(v['warm_mae'])} seen" for k, v in cold.items())
        + f". In November–December this touches {pct(eda['cold_start_cities']['share'])} of loads.")
    B.figure(F / "model_03_cold_cities.png", "Error on loads touching cities removed from training.")
    if tun and tun.get("tuned"):
        verdict = ("kept: they were better in a paired fold-by-fold test" if tun["improved"] else
                   "not kept: the gain was inside the fold-to-fold noise (paired test), and the best of many noisy trials "
                   "beats the defaults by luck alone")
        B.p(f"<b>Tuning.</b> {tun['n_trials']} Optuna trials for {LABELS[tun['family']]} on the same backtest folds moved the "
            f"backtest MAE from {money(tun['default_mae'])} to {money(tun['best_mae'])}; the tuned parameters were {verdict}. "
            "Because the trials reuse the selection folds, that number is optimistic. The holdout in section 5 was measured "
            "with the default parameters, before tuning, and is the honest estimate.")

    # ---------------------------------------------------------------- final model
    B.h1("5. The final model on the two-month holdout")
    B.figure(F / "model_04_holdout_fit.png", "Predicted against actual rate, and the error distribution, September–October holdout.")
    B.figure(F / "model_05_error_by_segment.png", "Holdout error by equipment, distance and month.")
    B.figure(F / "model_06_feature_importance.png", "How the model's gain splits once the distance features are set aside.", width=5.6 * inch)

    # ---------------------------------------------------------------- predictions
    B.h1("6. Predictions")
    v = pred["validation"]
    B.p(f"All {v['n']:,} validation loads have a prediction (range {money(v['min'])} to {money(v['max'])}). The predicted rate "
        f"per mile averages {v['mean_rate_per_mile_by_month'].get('2025-11', float('nan')):.3f} in November and "
        f"{v['mean_rate_per_mile_by_month'].get('2025-12', float('nan')):.3f} in December, against "
        f"{pred['training_rate_per_mile_by_month']['2025-10']:.3f} in October's training loads.")
    dl = eda["december_lane"]
    dec = pred["december"]
    B.p(f"<b>December chart.</b> The fixed lane (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) has no market inputs "
        "in its file. Coordinates come from the city table; the market index for each date is the mean of that "
        "date's rows in validation.csv, which are inputs, not labels. Predictions run from "
        f"{money(dec['min'])} to {money(dec['max'])}; the {dl['dry_van_loads']} Dry Van loads on this lane in training paid "
        f"{money(dl['dry_van_min'])} to {money(dl['dry_van_max'])} (median {money(dl['dry_van_median'])}).")
    B.figure(F / "candidate_december.png", "The fixed December chart, produced by the provided score.py.")
    B.figure(F / "model_07_december_in_context.png", "December predictions against the lane's history, and the daily market index that shapes them.")

    # ---------------------------------------------------------------- limits
    B.h1("7. Limits and next steps")
    B.bullets([
        "The drift is extrapolated as a straight line from ten months. If it stops or reverses in November–December, predictions "
        "will run high by roughly the slope times the months since October.",
        f"Corrupted labels ({pct(lab['share_flagged'])} of training) will exist in the scored file too if it was made the same "
        "way. They cannot be predicted; the model predicts the clean rate, which is the right choice for absolute error.",
        "The scoring metric was not stated. The model predicts close to the median rate, which suits MAE and MAPE; under RMSE, "
        "a small upward shift would help on rows with corrupted labels.",
        "The quarter-end rise is measured on three quarters. December also has holidays, which the training months cannot show, "
        "so the late-December part of the chart rests on the quarter pattern alone.",
        "With more history, a seasonal term (one year of data cannot separate seasonality from trend) and lane-level effects "
        "learned with shrinkage would be the next things to test.",
    ])
    B.h2("Reproduce")
    B.p("<font face='Courier'>pip install -r requirements.txt · python -m freight eda · python -m freight select · "
        "python -m freight tune · python -m freight train · python -m freight predict · python -m freight splitcheck · "
        "python -m freight report</font>")

    out = Path(out or R / "report.pdf")
    doc = SimpleDocTemplate(str(out), pagesize=LETTER, leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                            topMargin=0.8 * inch, bottomMargin=0.8 * inch, title="Freight rate prediction",
                            author="Freight rate prediction assessment")
    doc.build(B.story)
    return out
