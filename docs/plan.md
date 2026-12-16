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
| H6 | Confirmed | Residual rises about 0.62% a month, January -3.3% to October +2.5%; rolling market index does not explain it |
| H7 | Rejected | Residuals within 3 days of holidays match their month; day-of-week effect under 0.3% |
| H8 | Confirmed (found after H6) | After removing the drift, rates climb about 3% over the last 25 days of every quarter and fall back at the start of the next (eda_10). Q1–Q3 profiles correlate 0.86 or more. Mean residual by month of quarter: first -0.5%, last +0.8% to +1.9%. It also biases the drift slope by where a training window ends: fitted to the end of June the slope is +1.19% a month, to the end of August +0.53% |
| H9 | Confirmed (found while debugging the August fold) | quote_signal tracks rate per mile at r = +0.99 in Jan, Feb, Mar, Jun and Sep, at r = -0.99 in Apr, May, Jul and Oct, and not at all in August (eda_11). Its correlation with log distance needs no labels and follows the same pattern: -0.8 / +0.8 / +0.02 in August, and +0.01 in both November and December, where its mean is also equal across equipment. In the months we must predict it carries nothing |

**H8, response.** Day of month, day of quarter and days to quarter end are features; ridge gets a spline on days to quarter end (the rise is curved); the drift-slope regression gets first- and last-month-of-quarter terms so the slope is not pulled by where the window stops. December is the last month of Q4, so the chart carries the rise.

**H9, response.** quote_signal is dropped from every model, from the drift-slope regression and from the EDA reference fit. A model that learns either sign is wrong in Nov–Dec, and the trees were using the new calendar features to guess the month's sign. The August fold is the only labelled month in the Nov–Dec regime, so it is the fold to watch. quote_signal was also most of the train/validation shift: with it gone the adversarial AUC falls from 0.84 to 0.66, and to 0.47 (chance) once market_index is left out too.

**Effect on the backtest** (clean-row MAE, rolling folds Jul–Oct, and the Sep–Oct holdout trained to August; CPU, default parameters):

| Model | Before H8/H9 | After | August fold before / after | Holdout before / after |
|---|---|---|---|---|
| ridge, linear drift | $57.56 ± 12.14 | $45.56 ± 3.56 | $49.0 / $41.0 | $54.28 / $46.73 |
| LightGBM, linear drift | $60.93 ± 16.82 | $37.47 ± 4.68 | $83.8 / $37.5 | $44.55 / $34.90 |

Hindsight check: H8 was found in residuals over the training months, not in fold scores. The ridge spline came second: plain linear calendar terms made ridge's holdout worse ($57.68), because the rise is curved; the spline (6 knots, set once) replaced them and was not tuned further. H9 was found because the August fold was an outlier; the decision to drop quote_signal rests on the label-free test on Nov–Dec, not on the fold score.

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
