# LAB 6: Data Drift Monitoring with Automatic Retraining

[![tests](https://github.com/Aakash-2904/LAB6_Data_Monitoring/actions/workflows/tests.yml/badge.svg)](https://github.com/Aakash-2904/LAB6_Data_Monitoring/actions/workflows/tests.yml)

IE7275 MLOps. Based on the course lab `Labs/Data_Labs/Data_Monitoring/Evidently_AI`, extended from a single drift
report into a working **monitoring loop**: a model is checked every month with Evidently, retrained only when drift
or a performance drop is detected, and every check, retrain and model version is tracked in MLflow.

**Question this lab answers:** can a drift-triggered retraining policy keep most of the accuracy of retraining every
month, while retraining far less often?

**Answer (18 monitored months):** yes. It recovers about 84% of the accuracy gain of monthly retraining with 8
retrains instead of 17.

| Policy | Retrains | Mean monthly RMSE |
|---|---:|---:|
| Never retrain | 0 | 109.26 |
| **Drift-triggered (this lab)** | **8** | **73.98** |
| Retrain every month | 17 | 67.49 |

![RMSE over time](results/v3_forward_baseline/rmse_over_time.png)

## Architecture

```mermaid
flowchart LR
    A[UCI Bike Sharing<br/>hour.csv] --> V[Validate<br/>schema + value ranges]
    V --> B[Split by month]
    B --> C[Train window<br/>last 6 months]
    C --> D[RandomForest<br/>trainer]
    D -->|model + baseline RMSE| E[Current model]
    D -->|log run + register version| M[(MLflow<br/>tracking + registry)]
    B -->|next month| F[Predict month]
    E --> F
    F --> G[Evidently Report<br/>DataDriftPreset + RegressionPreset]
    C -->|reference data| G
    G -->|HTML| R[reports/YYYY-MM_drift_report.html]
    G --> H{drift share >= 0.5<br/>or RMSE > baseline x 1.2 ?}
    H -->|yes: slide window, retrain| C
    H -->|no: keep model| F
    G -->|metrics + report artifact| M
    H --> P[Policy comparison<br/>never / triggered / monthly]
    P --> S[summary.json<br/>rmse_over_time.png]
```

## Dataset

[UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), hourly counts of Capital Bikeshare
rentals in Washington D.C., 2011-2012 (17,379 rows). Target: `cnt` (rentals per hour).

It is a good drift dataset because it has **two real kinds of drift**, nothing is simulated:

- **Data drift**: weather changes with the seasons (temperature, humidity, wind, weather type).
- **Concept drift**: ridership grew a lot in 2012, so the same weather and hour produce more rentals than in 2011.
  The input distribution barely changes, but the model gets worse. Only the performance trigger can see this.

Features used: `temp, atemp, hum, windspeed, hr, holiday, weekday, workingday, weathersit`.

Left out on purpose:
- `casual`, `registered`: they add up to `cnt` (target leakage).
- `mnth`, `season`, `yr`: calendar ids. A month never seen in training would be flagged as "drifted" every single
  time, which carries no information.

## How the loop works

1. Validate the data (schema, nulls, value ranges), then train the first model on 2011-01 to 2011-06.
2. For each month from 2011-07 to 2012-12:
   1. Predict the month with the current model.
   2. Run an Evidently report against the model's training window (reference data): data drift for all 9 features
      plus regression quality. Save it as `reports/<month>_drift_report.html`.
   3. Fire a retrain if **either** rule is true:
      - **data drift**: 50% or more of the monitored columns are drifted (Evidently `DriftedColumnsCount`)
      - **performance**: monthly RMSE is more than 20% above the model's baseline RMSE. The baseline is a forward
        holdout: a model trained on the first 5 months of the window, scored on the 6th (an unseen month, like
        the monitor's real task)
   4. On retrain, train on the latest 6 months (sliding window), register a new model version in MLflow.
3. Replay the same months with "never retrain" and "retrain every month" and compare.

Thresholds can be changed from the command line: `--drift-threshold 0.6 --rmse-degradation 0.3`.

## Results (v3, final)

Full per-month table: [`results/v3_forward_baseline/monitoring_history.csv`](results/v3_forward_baseline/monitoring_history.csv).

```
[train] v1 on 2011-01..2011-06  baseline_rmse=47.8
[check] 2011-07  v1  rmse=  45.1  x0.94  drift=0.56  -> RETRAIN (data_drift)
[check] 2011-08  v2  rmse=  56.1  x1.24  drift=0.44  -> RETRAIN (performance)
[check] 2011-09  v3  rmse=  53.1  x0.94  drift=0.56  -> RETRAIN (data_drift)
[check] 2011-10  v4  rmse=  49.0  x0.98  drift=0.44  -> ok
[check] 2011-11  v4  rmse=  55.7  x1.11  drift=0.33  -> ok
[check] 2011-12  v4  rmse=  58.4  x1.16  drift=0.44  -> ok
[check] 2012-01  v4  rmse=  59.2  x1.18  drift=0.44  -> ok
[check] 2012-02  v4  rmse=  74.3  x1.48  drift=0.44  -> RETRAIN (performance)
[check] 2012-03  v5  rmse=  95.6  x1.97  drift=0.56  -> RETRAIN (data_drift+performance)
[check] 2012-04  v6  rmse=  89.8  x0.91  drift=0.44  -> ok
[check] 2012-05  v6  rmse=  88.4  x0.89  drift=0.44  -> ok
[check] 2012-06  v6  rmse= 100.8  x1.02  drift=0.67  -> RETRAIN (data_drift)
[check] 2012-07  v7  rmse=  62.3  x1.01  drift=0.44  -> ok
[check] 2012-08  v7  rmse=  72.2  x1.17  drift=0.44  -> ok
[check] 2012-09  v7  rmse=  70.0  x1.14  drift=0.44  -> ok
[check] 2012-10  v7  rmse=  92.4  x1.50  drift=0.44  -> RETRAIN (performance)
[check] 2012-11  v8  rmse= 121.3  x1.68  drift=0.44  -> RETRAIN (performance)
[check] 2012-12  v9  rmse=  87.8  x0.73  drift=0.56  -> RETRAIN (data_drift)
```

What the run shows:

- **Both triggers matter.** The trigger fired 9 times: 4 for data drift alone, 4 for performance alone, 1 for both
  (the 2012-12 trigger is the last month, so it does not lead to a retrain: 8 retrains in total). In
  2012-02 the inputs looked normal (drift 0.44) but RMSE was 48% above baseline: that is the 2012 ridership growth
  (concept drift), which a drift-only monitor would have missed.
- **Drift comes from the weather.** Months flagged per column: `temp`, `atemp`, `windspeed` 18/18, `hum` 17/18,
  `weathersit` 4/18, `holiday` 2/18 (months with a public holiday). `hr`, `weekday` and `workingday` never drift,
  which is what you would expect from calendar columns and a good sanity check on the monitor.
- **Never retraining fails badly**: RMSE climbs from 45 to 184 as 2012 demand grows.
- **The cost of the triggered policy** shows in 2012-01/02 and 2012-05/06, where the model was kept a little too long.
  Monthly retraining is the accuracy ceiling but costs twice the training runs.

## Limitations

- **The baseline comes from one month.** After a retrain, the baseline is the RMSE on the window's last month,
  which is the month that just triggered the retrain. A bad month gives a high baseline: after 2012-03 it was 98.8,
  so the performance rule stayed quiet for three months (2012-04 to 2012-06). Averaging the last 2-3 months, or
  using a normalised error such as RMSE divided by mean demand, would make the trigger steadier.
- **RMSE grows with demand.** Summer and 2012 months have more rentals, so their absolute errors are larger even when
  the model is equally good. A relative metric (MAPE, normalised RMSE) would separate "busier" from "worse".
- **The drift test is very sensitive.** With about 700 rows per month, Evidently flags `temp` / `atemp` /
  `windspeed` every month, so the drift share mostly moves with `hum` and `weathersit`. Per-column weights, or a
  stricter distance threshold for the always-drifting columns, would make the data drift rule more selective.
- **One dataset, one seed, offline replay.** The results are a replay of history, not a live deployment.

## Screenshots (MLflow UI)

**Experiment runs**: one parent `monitoring_loop` run with 18 monthly `check_*` runs and 9 `train_*` runs; each
training run is linked to the model version it registered.

![MLflow runs](screenshots/mlflow_experiment_runs.png)

**Parent run metrics**: mean RMSE per policy, and drift share / RMSE for every monitored month (step 0 = 2011-07).

![MLflow metrics](screenshots/mlflow_parent_run_metrics.png)

**Model registry**: `bike-demand-model`, versions 1-9, one per (re)train.

![MLflow registry](screenshots/mlflow_model_registry.png)

## Iterations (what went wrong and how it was fixed)

| Version | Change | Outcome |
|---|---|---|
| v1 | first run | crashed: MLflow 3.18 saves sklearn models with skops, which refuses tree types unless trusted. Fixed by trusting exactly `sklearn.tree._tree.Tree` (we trained the model ourselves). |
| v2 | baseline RMSE = shuffled 5-fold CV on the training window | trigger fired 15 of 17 months, almost the same as retraining every month. Shuffled CV mixes days from every month, so it is always optimistic compared to predicting an unseen month. Results kept in [`results/v2_cv_baseline`](results/v2_cv_baseline). |
| v3 | baseline RMSE = **forward holdout**: fit on the first 5 months of the window, score on the 6th | trigger now fires 8 of 17 months, and only when something changed. Final results in [`results/v3_forward_baseline`](results/v3_forward_baseline). |

Environment notes:
- Evidently 0.7.23 does not import with pandas 3.x (`infer_dtype_from_object` was removed), so pandas is pinned to 2.3.3.
- It also fails on Python 3.11.0 (a `typing` generic-alias bug fixed in later 3.11 releases). Tested on 3.11.16.

## Project structure

```
LAB6_DATA_MONITORING/
├── data/
│   ├── hour.csv                 # UCI Bike Sharing, hourly
│   └── Readme.txt               # dataset description from UCI
├── src/
│   ├── config.py                # features, thresholds, paths
│   ├── drift.py                 # Evidently report + drift numbers for the trigger
│   ├── monitor.py               # monitoring loop, retraining trigger, MLflow, policy comparison
│   └── validation.py            # schema, value ranges and threshold checks
├── .github/workflows/tests.yml  # CI: validate data + run pytest on every push
├── tests/                       # pytest suite (validation, trigger, training, drift)
├── pytest.ini
├── reports/                     # output of the latest run
│   ├── 2011-07_drift_report.html ... 2012-12_drift_report.html
│   ├── monitoring_history.csv
│   ├── rmse_over_time.png
│   └── summary.json
├── screenshots/                 # MLflow UI: runs, metrics, model registry
├── results/
│   ├── v2_cv_baseline/          # earlier run, kept for comparison
│   └── v3_forward_baseline/     # final run
├── requirements.txt
└── README.md
```

## How to run

```bash
python -m venv .venv            # a recent Python 3.11 (tested on 3.11.16; 3.11.0 does not work)
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

cd src
python monitor.py               # about 8 min on a laptop, single CPU core
cd ..
python -m pytest                # 27 tests, under 1 min
```

Look at the results:

```bash
# Evidently: open any reports/<month>_drift_report.html in a browser
#   (GitHub shows HTML as source code: download the file, or clone the repo and open it locally)

# MLflow UI (from the project root)
mlflow ui --backend-store-uri sqlite:///mlflow.db
# http://127.0.0.1:5000
#   experiment "bike-demand-drift-monitoring": 1 parent run, 18 monthly checks, 9 training runs
#   Models -> "bike-demand-model": versions 1-9, one per (re)train
```

## Validation and tests

**Input validation** (`src/validation.py`) runs before anything is trained. It checks:
- every required column is present, numeric and has no nulls
- every value is in range: `temp/atemp/hum/windspeed` in 0..1 (normalised in the source data), `hr` 0..23,
  `weekday` 0..6, `weathersit` 1..4, `holiday/workingday` 0/1, `cnt` >= 0
- the command-line thresholds: drift threshold in (0, 1], RMSE degradation in (0, 5]

Bad input stops the run with a message such as `temp: 10 values outside [0.0, 1.0]`, instead of a model quietly
trained on broken data.

**Tests** (`tests/`, run with `python -m pytest`). GitHub Actions (`.github/workflows/tests.yml`) validates the
dataset and runs the full suite on every push and pull request; the badge at the top shows the latest result.

| File | What it checks |
|---|---|
| `test_validation.py` | the real dataset passes; missing columns, out-of-range values, negative target, nulls and bad thresholds are rejected |
| `test_trigger.py` | each retrain reason (none / data drift / performance / both), threshold edges (drift is `>=`, RMSE is strictly `>` 20%) |
| `test_training.py` | no leakage columns in the features; the 6-month window never contains future months; the baseline really is the forward holdout on the last month; reference predictions are out-of-fold; training is deterministic |
| `test_drift.py` | Evidently finds zero drift on identical data, and catches a shift injected on purpose into the weather columns while leaving `hr` alone |

## Feedback from earlier labs, addressed here

| Feedback | Where it is handled |
|---|---|
| "Add a couple of quick tests so it's not only checked by eye" (Lab 4) / "try adding a few tests" (Lab 3) | `tests/`, 27 pytest tests, see above |
| "Add input validation (like value ranges)" (Lab 3) | `src/validation.py`: schema, null, range and threshold checks |
| "Load the model once at startup instead of on every request" (Lab 3) | no API in this lab, but the same idea applies: each model is trained once, kept in memory and reused for every month until the trigger fires; nothing is reloaded or refit per prediction |

## Dataset citation

Fanaee-T, Hadi, and Gama, Joao, "Event labeling combining ensemble detectors and background knowledge",
*Progress in Artificial Intelligence* (2013), pp. 1-15, Springer Berlin Heidelberg,
doi:[10.1007/s13748-013-0040-3](https://doi.org/10.1007/s13748-013-0040-3). Data from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (CC BY 4.0).

## Tools

Evidently 0.7.23, MLflow 3.18 (tracking + model registry, SQLite backend), scikit-learn 1.9.1, pandas 2.3.3,
matplotlib 3.11.2, pytest 9.2.
