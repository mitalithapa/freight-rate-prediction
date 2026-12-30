# Freight rate prediction

Given a shipment’s route, equipment, weight, distance, pickup date and market data, what **total price in US dollars** would be posted for the load?

I used 48,000 shipments from January–October 2025 to estimate prices for 12,000 November–December loads. The final model, [TrendRate](src/revised.py), learns dollars per mile and converts the estimate back to a shipment total.

My first CatBoost–Huber blend priced **97% of September–October loads too low**. That prompted me to try a regression that models the calendar trend separately from the market index. It reduced underpricing to 68.2% in those months. Across three historical tests, mean absolute error fell **20.1%**, from **$128.31** to **$102.55 per load**.

[Pipeline](#pipeline) · [Model selection](#model-selection) · [How the model works](#how-the-model-works) · [Run locally](#run-locally) · [Reproduce the experiments](#reproduce-the-experiments)

## Pipeline

```mermaid
flowchart TD
    A["48,000 labeled shipments"] --> B["Check IDs, dates and missing values"]
    B --> C["Train on earlier months and test the next two"]
    C --> D["Fit preprocessing on each training window"]
    D --> E["Compare errors by period, city and trip length"]
    E --> F["Refit both estimators on all 48,000 loads"]
    F --> G["TrendRate with market and calendar features"]
    F --> H["Six-input blend for the fixed route"]
    G --> I["Match 12,000 prices to template IDs"]
    H --> J["Predict 31 December dates"]
    I --> K["Run the supplied scorer"]
    J --> K
```

| Step | What to look for | Code |
| --- | --- | --- |
| Check the inputs | Confirm unique IDs, matching template coverage, nonoverlapping dates and all 31 December dates. | [audit.py](src/audit.py) |
| Prepare each fit | Learn medians, scales and categories from earlier rows only. Keep the load ID for joining predictions. | [features.py](src/features.py) · [revised.py](src/revised.py) |
| Compare models | Test both prediction targets, tune blends, then replay the alternatives on the same loads. | [benchmark.py](src/benchmark.py) · [tune.py](src/tune.py) · [reassess.py](src/reassess.py) |
| Train and export | Repeat the last historical check, refit both models, map prices by ID and check the two output files. | [train.py](src/train.py) · [predict.py](src/predict.py) · [diagnostics.py](src/diagnostics.py) |

<details>
<summary><strong>What happened to incomplete or unstable inputs?</strong></summary>

- **Weight.** I flagged 300 missing and 292 negative weights. I filled them with the training median for that equipment type, falling back to the overall median of positive training weights.
- **Market index.** I flagged 374 missing values and filled them with the training median.
- **Quote signal.** Its rank correlation with dollars per mile went from +0.97 in March to −0.96 in April. Adding it raised CatBoost’s May–August MAE from $109.30 to $115.77. I left it out.
- **Unfamiliar cities.** Eight cities were new in the prediction file, affecting 1,447 loads. Pickup and delivery have separate indicator columns. If one endpoint is unfamiliar, its indicators stay zero and the other endpoint can still contribute.

</details>

## Model selection

A random split could let the model learn October prices while predicting a May shipment. Instead, I moved the training cutoff forward and forecast the next two months each time.

**Mean absolute error (MAE)** is the average gap in dollars between the estimate and the posted price, regardless of direction. Lower is better. Each shipment contributes once to the pooled result.

| Trained through | Forecast | Loads | Equipment median | First blend | Six inputs | TrendRate |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| April | May–Jun | 9,696 | $206.18 | $110.57 | $196.45 | **$97.13** |
| June | Jul–Aug | 9,671 | $222.73 | **$105.03** | $107.59 | $110.65 |
| August | Sep–Oct | 9,523 | $229.10 | $170.02 | $100.54 | **$99.83** |
| **Combined** | **May–Oct** | **28,890** | **$219.28** | **$128.31** | **$135.09** | **$102.55** |

The baseline multiplies miles by the median training rate per mile for the equipment type. The first blend used 75% CatBoost and 25% Huber. The six-input blend used the opposite weights and only the fields available for the December chart.

**Why I changed the first blend.** From August to September, the median market index fell from 0.982 to 0.888 while the median posted rate rose from $2.12 to $2.16 per mile. I kept the shipment features and market index fixed across three regression designs to see what the calendar added.

| Additional time features | Pooled MAE per load |
| --- | ---: |
| Neither elapsed days nor quarter-end adjustment | $127.55 |
| Elapsed days since the first training date | $134.02 |
| Elapsed days plus an adjustment that grows over the final 21 days of a quarter | **$102.55** |

**Why I kept the smaller model for the chart.** Its $100.54 September–October result was close to TrendRate, but its May–June error reached $196.45. The fixed December route lacks the market index, so the six-input model still serves a specific purpose.

<details>
<summary><strong>How seven model families became two finalists</strong></summary>

First I compared total-price and per-mile targets on the same 19,367 May–August loads. All seven families improved when trained on a rate per mile. The table shows shipment-level dollar MAE after converting predictions back to totals.

| Family | Total-price target | Per-mile target |
| --- | ---: | ---: |
| Huber | $130.82 | **$108.61** |
| CatBoost | $113.65 | $109.30 |
| Ridge | $134.51 | $110.97 |
| Histogram gradient boosting | $116.25 | $112.00 |
| LightGBM | $115.71 | $112.31 |
| XGBoost | $121.16 | $113.17 |
| Random forest | $130.45 | $123.15 |

CatBoost finished within 1% of Huber and did better on the first withheld-city test. I tried 37 CatBoost and Huber configurations. The chosen blend had May–August MAE of $107.80 and used 300 trees of depth 4 at a learning rate of 0.10. Its later underpricing prompted the regression experiments.

The [model definitions](src/models.py) and [tuning grid](src/tune.py) specify the candidates. The earlier May–August scores cover two windows. The final table above includes a third.

</details>

<details>
<summary><strong>Why the selected model omits coordinates even though they slightly improved pooled MAE</strong></summary>

I kept models within 1% of the lowest pooled MAE, then favored the lowest average error on four separate withheld-city tests. Each test removed one group of four cities from January–June training and measured July–August loads touching those cities.

| Candidate | Pooled MAE | Mean city MAE |
| --- | ---: | ---: |
| Regression with coordinates | $102.53 | $127.66 |
| **Regression without coordinates** | **$102.55** | **$123.75** |
| First blend | $128.31 | $114.62 |

Omitting coordinates cost about two cents overall and reduced average city error by $3.91. The first blend performed better on the city tests but missed the pooled cutoff. City tests and overlapping June–July and August–September forecasts stay separate from the pooled score.

See [city_checks.py](src/city_checks.py), [replay.py](src/replay.py) and [the selection rule](src/reassess.py).

</details>

> **What remains uncertain**
>
> September–October informed the revision, so these are retrospective comparisons. The revised model underpriced 18.7% of July–August loads and 68.2% of September–October loads. The pooled 49.8% hides that reversal. I would monitor weekly signed errors, especially on trips over 1,500 miles. Actual November–December prices are withheld.

## How the model works

A ten-cent error per mile costs **$30** over 300 miles and **$200** over 2,000 miles. That difference explains why the fitted model gives longer trips more weight even though the report scores each shipment equally.

1. **Represent the trip.** [TrendRate.design](src/revised.py#L25-L43) encodes the two cities, equipment and weekday separately. It scales mileage, inverse and log mileage, weight, market index, missing-value flags and calendar terms. The quarter-end feature rises from zero to one over the final 21 days of each quarter.
2. **Learn a rate.** [TrendRate.fit](src/revised.py#L45-L58) divides the posted total by miles. It fits a weighted ridge regression ten times, recalculating how much each shipment influences the next fit. This approximates Huber loss and keeps all training rows.
3. **Recover the price.** [TrendRate.predict](src/revised.py#L60-L61) multiplies the predicted rate by miles and applies a one-cent minimum. [The export step](src/predict.py#L17-L26) matches by load ID, preserves template order and rounds to cents only when writing the CSV.

<details>
<summary><strong>Work through a weight update and a price calculation</strong></summary>

```text
target rate       = posted dollars / miles
initial weight    = miles / 1,000
absolute residual = |observed rate − fitted rate|
next weight       = initial weight / max(1, absolute residual / 0.035)
predicted dollars = max(0.01, fitted rate × miles)
```

A 1,000-mile shipment starts with weight 1. A residual of 14 cents per mile is four times the 3.5-cent cutoff, so the next fit uses weight 0.25. If the residual falls below the cutoff, the full mileage weight returns. Ridge regularization uses a penalty of 2 to discourage large coefficients.

For the first submission price, the fitted rate was approximately 2.56259328 dollars per mile. Multiplying by 331.4 miles gives **$849.24**. Rounding the rate to cents first would give $848.38.

</details>

## Run locally

Use **Python 3.11** and PowerShell from the repository root. The original assessment files are supplied separately. The code, pinned [dependencies](requirements.txt) and [blend settings](selection.json) are in this repository.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path data,docs | Out-Null
```

Place the supplied files at these exact paths. Rename the downloaded CSVs where needed.

| Supplied file | Local path |
| --- | --- |
| train-test.csv | `data/train_test.csv` |
| validation.csv | `data/validation.csv` |
| validation-predictions-template.csv | `data/validation_predictions_template.csv` |
| december-chart-inputs.csv | `data/december_chart_inputs.csv` |
| score.py | `score.py` |

Run the following in the same PowerShell window. The selected settings are already available, so the experimental search is optional.

```powershell
& $py -m src.audit
& $py -m src.train
& $py -m src.predict
& $py score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_predictions.csv
& $py -m src.diagnostics
```

| Local artifact | What to check |
| --- | --- |
| `outputs/validation_predictions.csv` | 12,000 unique IDs in template order, with exactly `load_id,predicted_rate` and positive dollar amounts. |
| `outputs/december_predictions.csv` | All 31 dates and the original six input fields for the fixed dry van shipment. |
| `scorer_results/candidate_december.png` | The chart produced by the supplied scorer for inclusion in the report. |
| `outputs/metrics.json` and `outputs/holdout.csv` | September–October replay. Look for `revised` to inspect the selected model. |
| `models/submission.joblib` and `models/chart.joblib` | Locally fitted estimators. Train before predicting and load only trusted bundles. |

The scorer checks file structure and draws the December chart. Final accuracy requires the withheld prices.

## Reproduce the experiments

<details>
<summary><strong>Run the full comparison and rebuild the selection tables</strong></summary>

Use the same setup and supplied files as above. Run in order. Tuning rewrites `selection.json` with the chosen comparator and chart settings. The shipment model uses [TrendRate defaults](src/revised.py#L19-L23).

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.benchmark
& $py -m src.benchmark --families Huber CatBoost LightGBM --targets rpm --variants quote no_market chart
& $py -m src.city_checks Huber Ridge HistGB CatBoost LightGBM
& $py -m src.compare
& $py -m src.tune
& $py -m src.replay
& $py -m src.challengers
& $py -m src.reassess
```

Read `docs/benchmark.md` for the initial comparison and `docs/rolling_results.md` for the final backtests. In `outputs/ranking.csv`, `robust` is the selected regression, `standard` is the first blend and `chart` is the six-input blend. Run the training and prediction steps again if you change the settings.

</details>

Raw data, model files and generated outputs stay local. The prediction CSV, report and Loom recording are separate assessment deliverables.
