# Forecasting migration spikes

A small, runnable example of rare-event forecasting on longitudinal data. It
predicts whether monthly flow on an origin-destination corridor will be **Spike,
High, Normal, or Below** 1, 3, and 6 months ahead, then tests how much the results
depend on three choices: the spike definition, the changepoint cutoff, and the
alert threshold.

**All data are simulated.** This is a simplified sample based on the approach of a
larger project. That project's code and data are not included.

## Run it

```bash
pip install -r requirements.txt
pytest -q
python pipeline.py       # finding 1
python experiments.py    # findings 2 and 3
```

| File | Contents |
|---|---|
| `pipeline.py` | Simulation, features, labels, model, and evaluation |
| `experiments.py` | Changepoint sensitivity and alert threshold selection |
| `test_pipeline.py` | Checks for look-ahead leakage, changepoints, data splits, and metrics |
| `results_*.csv` | Output of the two scripts |

## Method

1. **Features.** Conflict and disaster shocks, flow lags, 12-month rolling
   statistics, momentum, seasonality, and principal components of structural
   indicators. Rolling statistics exclude the current month, and PCA is fit on
   training data only.
2. **Changepoints.** A month is flagged when flow is at least `CP_Z` = 3 SD above
   the past year's mean and also jumps on the previous month.
3. **Labels.** "High" means the target month's z-score reaches the corridor's own
   rolling 75th percentile. "Spike" means High plus a changepoint.
4. **Model.** Class-weighted gradient boosting, trained through 2021 and tested on
   later months. Finding 3 trains through 2020 so that 2021 can be used to choose
   the threshold.

## Findings

### 1. The spike definition matters most

The changepoint can be taken from month *t*, when the forecast is made, or from
month *t+h*, the month being forecast.

| Horizon | Changepoint used | Test spikes | AUROC | Average precision |
|---|---|---|---|---|
| 1 month | month *t* | 91 | 1.00 | 0.99 |
| 1 month | month *t+h* | 90 | 0.94 | 0.65 |
| 3 months | month *t* | 26 | 1.00 | 0.54 |
| 3 months | month *t+h* | 86 | 0.60 | 0.03 |
| 6 months | month *t* | 5 | 0.80 | 0.10 |
| 6 months | month *t+h* | 69 | 0.54 | 0.02 |

With the first definition, every spike already carries a flag that is also a model
input, so the task is close to repeating that flag. It asks whether a surge already
under way will stay high. The second definition asks whether a new surge will
begin, which is much harder. The remaining findings use the second definition.

### 2. A looser changepoint cutoff finds more spikes, but not easier ones

| `CP_Z` | Test spikes, 1 month | AUROC, 1 month | AUROC, 3 months | AUROC, 6 months |
|---|---|---|---|---|
| 2.0 | 154 | 0.88 | 0.62 | 0.57 |
| 2.5 | 117 | 0.91 | 0.62 | 0.58 |
| 3.0 | 90 | 0.94 | 0.60 | 0.54 |
| 3.5 | 71 | 0.95 | 0.62 | 0.55 |

Lowering the cutoff from 3.0 to 2.5 adds 30% more spikes at one month and lowers
AUROC slightly, because milder spikes are harder to separate from normal variation.
At three and six months, no cutoff gives useful skill, so the weak long-range
results are not caused by this setting.

### 3. A threshold chosen on one year of data did not hold up

The threshold was chosen on 2021 to catch as many new spikes as possible while
keeping at least half of alerts correct. It was then tested on 2022 onward, one
month ahead.

| Rule | Threshold | Precision, 2021 | Precision, test | Recall, test |
|---|---|---|---|---|
| Fixed | 0.90 | 98% | 75% | 42% |
| Chosen on 2021 | 0.19 | 50% | 21% | 81% |

The chosen threshold catches about twice as many spikes, but only one alert in five
is correct, well short of the 50% target. Across five more simulated datasets, its
test precision ranged from 33% to 69%, against 79% to 95% for the fixed rule. One
validation year has too few spikes to set a threshold reliably. Rolling validation
over several years would be a better next step.

## Limitations

- Simulated results say nothing about real migration.
- Class weights distort predicted probabilities, so they are scores, not calibrated
  risks.
- Lags count rows, so every corridor needs a record for every month.
- Findings 1 and 2 come from one simulated dataset.
