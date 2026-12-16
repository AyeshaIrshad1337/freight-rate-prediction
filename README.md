# Freight rate prediction

Predicts the posted rate of a truckload from its lane, distance, equipment, weight, date and
market signals. Trained on 48,000 loads from January to October 2025; predicts 12,000 loads
from November and December 2025, plus one fixed lane for each day of December.

The brief from Spotter is in [docs/challenge_readme.md](docs/challenge_readme.md). The plan,
the hypotheses tested and their verdicts are in [docs/plan.md](docs/plan.md).

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

Place the four provided CSVs in `data/`. Either naming works:

```
data/train_test.csv                       (or train-test.csv)
data/validation.csv
data/validation_predictions_template.csv  (or validation-predictions-template.csv)
data/december_chart_inputs.csv            (or december-chart-inputs.csv)
```

The neural-network candidate needs PyTorch (`pip install torch`); without it, model
selection skips that candidate and says so.

## Run

Every command takes `--device cpu`, `--device cuda` or `--device auto` (the default: cuda
when an NVIDIA GPU is visible). XGBoost, CatBoost and the neural network use the GPU;
LightGBM always runs on CPU.

```bash
python -m freight eda        # figures + reports/eda_summary.json
python -m freight select     # backtest all candidates, pick one: reports/selection.json
python -m freight tune       # hyperparameter search on the winner: reports/tuning.json
python -m freight train      # fit the winner on all clean Jan-Oct rows: models/final.pkl
python -m freight predict    # validation_predictions.csv + fills data/december_chart_inputs.csv
python -m freight splitcheck # same model under a shuffled 5-fold split: reports/split_check.json
python -m freight figures    # redraw the selection figures from reports/selection.json
python -m freight report     # reports/report.pdf from the JSON results and figures

python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv
```

`python -m freight all` runs select, tune, train and predict in one go.

Tests:

```bash
python -m pytest
```

## Approach in brief

**Data checks.** Every cleaning rule was written only after a measurement supported it
(figures in `reports/figures/eda_*.png`):

- Negative weights are sign flips: their absolute values have the same distribution as the
  positive weights. Rule: take the absolute value.
- Weights stop at exactly 47,500 and 5,000 lb: clipping limits. Kept, with a flag.
- Missing `market_index` is filled with that day's mean: the index is a daily value
  (within-day spread 0.025 against 0.167 between days).
- 1.4% of training rates are corrupted (two clusters at about x3.4 and x0.28 of the
  expected rate, with nothing in between). They are dropped from training only.
- Distances that look too long are real: they are short lanes, and their rates follow the
  stated distance. Kept as given.
- Validation rows carry the same issues, so every feature rule also runs at prediction time.

**What drives the rate.** Distance (rate per mile falls from about $2.87 under 150 miles to
$1.91 over 2,000), equipment (Reefer +13%, Flatbed +8% over Dry Van) and the market index.
On top of that, rates drift up about 0.6% a month in a way no input explains, which matters
when predicting the two months after the training data, and they rise about 3% over the
last weeks of every quarter. December is a quarter end, so the model is given the day of
month, day of quarter and days to quarter end.

**An input that is not used.** `quote_signal` tracks rate per mile almost perfectly inside a
month (|r| = 0.99), but the sign of that link flips from month to month, and in August it
carries nothing. Its correlation with distance, which needs no labels, shows November and
December are in the no-signal regime too (`reports/figures/eda_11_quote_signal_regimes.png`).
A model that learns either sign would be wrong there, so no model uses it. Dropping it and
modelling the quarter-end rise cut LightGBM's backtest error from $61 to $37.

**Validation.** The loads to predict come after all the training data, so every split tests
on later dates than it trains on:

1. Rolling-origin backtest for model selection: four folds, each training on every month
   before the test month (test months July to October).
2. Two-month holdout (train January-August, test September-October), matching the
   November-December horizon.
3. Cold-city test: 8 random cities removed from training, scored on their later loads,
   because 12% of validation loads touch a city never seen in training.
4. Adversarial validation to measure how far November-December inputs shift from training.

**Model selection.** Six candidates (rate-per-mile table, ridge, LightGBM, XGBoost,
CatBoost, a PyTorch MLP), each under two ways of handling the drift, plus a blend of the
best two. The winner is chosen by a written rule in `freight/select.py`.

## Results

The full write-up, with every figure, is [reports/report.pdf](reports/report.pdf).

| | Value |
|---|---|
| Chosen model | LightGBM + XGBoost, averaged, both with the drift removed and extrapolated; LightGBM parameters tuned (20 Optuna trials, kept because they won a paired fold-by-fold test) |
| Backtest, Jul-Oct one month at a time (clean rows) | MAE $37.26 ± 4.75, MAPE 1.64% |
| Two-month holdout, train Jan-Aug, test Sep-Oct (clean rows) | MAE $34.88, MAPE 1.51%, bias -0.39% |
| Same holdout, all rows incl. corrupted labels | MAE $90.97, RMSE $629.47 |
| Same model under a shuffled 5-fold split | MAE $32.04: a random split would overstate accuracy by 17% |

Outputs:

- [validation_predictions.csv](validation_predictions.csv): 12,000 rows, `load_id,predicted_rate`.
- [data/december_chart_inputs.csv](data/december_chart_inputs.csv): the fixed December lane, filled in.
- [reports/figures/candidate_december.png](reports/figures/candidate_december.png): the chart from `score.py`.

Selection, tuning and the final fit ran on a Colab T4 GPU (`--device cuda`); the same commands
run on CPU.

## Layout

```
freight/          the package (see docs/plan.md for what each module does)
tests/            pytest suite
reports/          figures, JSON results, the report
docs/             the brief and the plan
score.py          Spotter's scorer, unchanged
```
