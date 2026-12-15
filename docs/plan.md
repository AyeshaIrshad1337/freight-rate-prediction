# Freight rate prediction: plan

Date: 2026-12-16

## 1. Goal

Predict `posted_rate` (dollars) for 12,000 loads dated November–December 2025, using 48,000 labelled loads from January–October 2025. Spotter scores the predictions after submission. The assessment does not name the metric, so we optimise mean absolute error (MAE, in dollars) and also report RMSE and MAPE.

Deliverables:

1. `validation_predictions.csv`: `load_id,predicted_rate`, 12,000 rows.
2. `data/december_chart_inputs.csv` with `predicted_rate` filled for the fixed lane (Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb), one row per day of December 2025. `score.py` draws the chart from it.
3. A GitHub repository with the code, dependencies and run instructions.
4. A report (DOCX/PDF): data findings, data-quality fixes, split and validation approach, model selection evidence, the December chart.
5. A 2–3 minute Loom, which the candidate records.

## 2. Facts measured so far (profiling on 2026-12-16)

- 48,000 training rows, 64 cities, 4,014 lanes, three equipment types.
- A log-linear fit on clean rows explains 99.5% of variance in log rate (MAPE 3.2%). The rate is mostly distance × equipment × market level.
- A first LightGBM on a Sep–Oct time holdout scored MAE $61, MAPE 2.4%.
- Residuals of the log-linear fit drift upward about 6% from January to October.
- Eight cities in `validation.csv` never appear in training; they touch 12.1% of validation rows.
- `market_index` is mostly a daily value: within-day std 0.025, between-day std 0.167.
- Data issues present in both files: negative weights, weights clipped at 47,500 and 5,000, missing weight and `market_index`, distances far longer than the coordinates allow, distances stuck at 70 miles. The training labels also hold about 1.3% of rates near 3.6× or 0.27× the normal rate per mile.

## 3. Hypotheses the EDA must settle before any cleaning rule is written

Each rule below is applied only if the evidence supports it. The EDA step writes the evidence to `reports/eda_summary.json` and a figure per claim.

| # | Hypothesis | Evidence that decides it | Rule if confirmed |
|---|---|---|---|
| H1 | Negative weights are sign flips | The distribution of `abs(weight)` for negative rows matches the positive rows; their rate residuals look normal | `weight = abs(weight)` |
| H2 | 47,500 and 5,000 are clipping limits | Spikes at exactly those values | Keep the value, add a `weight_clipped` flag |
| H3 | Missing `market_index` can be recovered from the same day | Within-day spread is small next to between-day spread | Fill with that day's mean, add a flag |
| H4 | Bad distances are wrong distances, not wrong rates | On rows where distance is more than 1.6× the haversine distance, the rate matches the lane's typical distance and not the stated one | Replace with the lane's median distance (else haversine × median road factor), add a flag |
| H5 | The 3.6× / 0.27× rates are corrupted labels | Two clean clusters in the log ratio of the actual rate to the expected rate, far from the main body | Drop from training. Holdout metrics are reported on all rows and on clean rows |
| H6 | The upward drift is a trend the features miss | Residual by week rises steadily; no input explains it | Compare the flat (tree default) and trend-aware options in the backtest and keep whichever scores better |
| H7 | Holidays move rates | Residuals around July 4, Memorial Day and Labor Day | If they do, add a days-to-holiday feature, which matters for the December chart |

## 4. Validation design

The validation file is the two months after the training data, so every split must test on later dates than it trains on.

1. **Rolling-origin backtest (model selection).** Four folds with an expanding training window: train on January to June and test on July, then up to July and test on August, up to August for September, up to September for October. Every candidate model is scored on all four folds; we compare mean MAE and its spread.
2. **Two-month holdout (horizon check).** Train January–August, test September–October. This matches the two-month gap between the end of training and the end of December.
3. **Cold-city test.** Remove all loads touching 8 randomly chosen cities from training, then score only the test loads that touch them. This mimics the 12% of validation loads on unseen cities. Repeated with 3 random city sets.
4. **Adversarial validation.** A classifier tries to tell training rows from `validation.csv` rows. Its AUC and feature importance show which inputs shift between the two periods.
5. **Final fit.** Retrain the chosen configuration on all of January–October and predict November–December.

## 5. Features

- Distance (cleaned) and log distance.
- Equipment, as a category.
- Weight (cleaned), plus missing and clipped flags.
- `market_index` (row value, filled), the day's mean index, and 7- and 28-day rolling means of the daily index. The daily series is built from the inputs of both files, so November and December have it too. No labels are used.
- `quote_signal`.
- Coordinates of both ends, their differences, the bearing, and the haversine distance. These carry geography for cities never seen in training.
- Day of week. Days to the nearest US holiday, only if H7 holds.
- No month or day-of-year feature. November and December never appear in training, so such a feature cannot be learned for them.

## 6. Candidate models

Each candidate is trained on log(rate) and scored in dollars.

| Candidate | Why it is in the comparison |
|---|---|
| Naive: lane-and-equipment median rate per mile × distance | The floor any model must beat |
| Ridge regression on the features | Checks how far a linear model gets, since the profiling showed a near-linear log structure |
| LightGBM | Strong default for tabular data |
| XGBoost (GPU on Colab) | Second gradient-boosting implementation |
| CatBoost (GPU on Colab) | Handles categories natively and often generalises better on small data |
| Multi-layer perceptron (PyTorch, GPU) | Tests whether a neural network beats boosting here; skipped where PyTorch is absent |
| Blend of the best two | Kept only if it beats the best single model on the backtest |

Selection rule: lowest mean MAE on the rolling-origin backtest. When two candidates are within one standard deviation, prefer the one with the lower cold-city MAE, then the simpler one. The winner gets a bounded hyperparameter search (Optuna, 40 trials) on the same folds.

## 7. December chart

The fixed lane has no `market_index`, `quote_signal` or coordinates. Coordinates come from the city table built from the training data. `market_index` and `quote_signal` for each December day are the means of that day's rows in `validation.csv`; they are inputs, not labels. The training data has 32 loads on this exact lane, Dry Van at $758–$935, which serve as a sanity check.

## 8. Code layout

```
README.md                 run instructions
requirements.txt          scorer requirements plus modelling libraries
score.py                  provided, unchanged
data/                     the four provided CSVs (not committed)
freight/
  config.py               paths, constants, seeds, palette
  data.py                 loading and schema checks
  cleaning.py             cleaning rules and label-outlier detection
  features.py             feature building, city table, daily market series
  splits.py               rolling-origin folds, holdout, cold-city splits
  models.py               candidate models behind one fit/predict interface, drift handling
  evaluate.py             metrics
  pipeline.py             data preparation shared by every command
  eda.py                  EDA figures and evidence summary
  select.py               backtest, selection rule, model figures
  tune.py                 hyperparameter search
  train.py                final fit and the prediction files
  cli.py                  commands: eda, select, tune, train, predict, all
tests/                    pytest suite
reports/                  figures, result tables, report
docs/plan.md              this plan
```

Commands, all with `--device cpu|cuda`:

```
python -m freight eda       # figures + eda_summary.json
python -m freight select    # backtest every candidate, write comparison table and figures
python -m freight tune      # hyperparameter search on the winner
python -m freight train     # fit the final model on January–October
python -m freight predict   # validation_predictions.csv + December file
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## 9. EDA results (2026-12-16)

| # | Verdict | Evidence |
|---|---|---|
| H1 | Confirmed | Quantiles of abs(negative weight) track the positives on the identity line; median label log ratio on those rows +0.004 |
| H2 | Confirmed | 1,204 rows at exactly 47,500 and 32 at 5,000; none beyond either |
| H3 | Confirmed | Within-day std 0.025 against between-day 0.167; the within-day deviation is unrelated to geography or equipment |
| H4 | Rejected | High stated/straight-line ratios are short lanes; there the stated distance is 1.12x the lane median and so is the rate. Distances are kept as given |
| H5 | Confirmed | 677 rows (1.4%) at about x3.4 and x0.28; none between the body (inside +-0.3) and the cut at x1.8 |
| H6 | Confirmed | Residual rises about 0.63% a month, January -3.3% to October +2.7%; rolling market index does not explain it |
| H7 | Rejected | Residuals within 3 days of holidays match their month; day-of-week effect under 0.3% |

## 10. Where things run

- Code is written and tested on the laptop (CPU). The test suite covers cleaning rules, features, splits, metrics and output formats.
- Selection, tuning and final training run on Colab with a T4 GPU, through the Colab MCP connection. The package and the CSVs go to Colab as one uploaded zip (`colab_bundle.zip`, not committed).
- Results come back as a zip the candidate downloads from Colab. `score.py` and the tests then run locally on those outputs.
- The whole pipeline also runs on CPU, so a reviewer can reproduce it without a GPU.

## 11. Order of work

1. Scaffold the package, `data/` copies, requirements and test setup.
2. Loading, cleaning and features, test first.
3. EDA figures and summary; settle H1–H7; fix the cleaning rules from the evidence.
4. Splits, metrics and the backtest runner, test first.
5. Candidate models; run `select` on Colab; compare.
6. Tune the winner; final train; predict; run `score.py`.
7. Report and README.
