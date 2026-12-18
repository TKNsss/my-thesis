# Project Report and Tracing Guide

**Thesis:** ỨNG DỤNG THUẬT TOÁN XGBOOST VÀ CNN-LSTM ĐỂ PHÂN TÍCH DỮ LIỆU GIAO THÔNG VÀ DỰ BÁO NHU CẦU TAXI THEO KHÔNG GIAN - THỜI GIAN

**State described:** branches `nguyen` and `main`, Phase 8 (commit `153424d`, taxi fleet simulator), 2026-12-18.

This report explains everything that was built, why each decision was made, and how to trace it yourself in the code.

- **Part A (sections 1–13):** what was done, phase by phase. Read it once, top to bottom.
- **Part B (sections 14–19):** how to trace it yourself: a reading order, one result followed from the README back to the raw CSV, Python snippets to try (all tested), and "where is…?" tables.
- **Part C (sections 20–23):** writing and defending the thesis: chapter mapping, limitations, likely committee questions.

Companion documents: [README.md](README.md) (setup and commands) and [RESTRUCTURE_PLAN.md](RESTRUCTURE_PLAN.md) (the original plan and the audit of the old code).

---

## Contents

- Part A — What was done
  - [1. The project in one page](#1-the-project-in-one-page)
  - [2. Pipeline overview](#2-pipeline-overview)
  - [3. Phase by phase (git history)](#3-phase-by-phase-git-history)
  - [4. Problems in the old code and how they were fixed](#4-problems-in-the-old-code-and-how-they-were-fixed)
  - [5. Data](#5-data)
  - [6. Data analysis](#6-data-analysis)
  - [7. Forecasting setup: the core concept](#7-forecasting-setup-the-core-concept)
  - [8. Models](#8-models)
  - [9. Training settings and tuning trials](#9-training-settings-and-tuning-trials)
  - [10. Results](#10-results)
  - [11. Web application](#11-web-application)
  - [12. Taxi fleet simulator](#12-taxi-fleet-simulator)
  - [13. Tests and reproducibility](#13-tests-and-reproducibility)
- Part B — Tracing guide
  - [14. Recommended reading order](#14-recommended-reading-order)
  - [15. Follow one number end to end](#15-follow-one-number-end-to-end)
  - [16. Hands-on: inspect the project in Python](#16-hands-on-inspect-the-project-in-python)
  - [17. Where is…?](#17-where-is)
  - [18. Artifact map](#18-artifact-map)
  - [19. Command cheat sheet](#19-command-cheat-sheet)
- Part C — Writing and defending the thesis
  - [20. Mapping to thesis chapters](#20-mapping-to-thesis-chapters)
  - [21. Limitations](#21-limitations)
  - [22. Likely committee questions](#22-likely-committee-questions)
  - [23. Open items](#23-open-items)
  - [Glossary](#glossary)

---

# Part A — What was done

## 1. The project in one page

| | |
|---|---|
| **Problem** | Forecast the number of taxi **pickups** in every cell of a **10×10 grid over Manhattan**, **30, 60, 90 and 120 minutes ahead** |
| **Data** | Kaggle "NYC Taxi Trip Duration" (`data/raw/NYC.csv`): 1,458,644 trips, 2016-01-01 → 2016-06-30, about 1% of all NYC taxi trips |
| **Unit of prediction** | One grid cell × one 30-minute slot. Average ≈ 4 pickups per active cell per slot |
| **Models** | 4 baselines, **XGBoost**, **CNN-LSTM**, LSTM without CNN (ablation), and 2 **CNN-LSTM + XGBoost hybrids** (H1 weighted average, H2 residual correction) |
| **Evaluation** | Same June 2016 test set for every model, in real trip counts, on the 36 active cells, 4 horizons |
| **Headline result** | **H2 is the best model**: test MAE **1.491** vs 1.558 (historical average), 1.554 (XGBoost) and 1.516 (CNN-LSTM). It is significantly better than every other model (Diebold–Mariano, p < 10⁻⁶) |
| **Software** | FastAPI backend + React frontend with 6 pages: overview, data analysis, demand map, model comparison, live forecast, **taxi fleet simulator** |
| **Simulator** | Taxis on the real Manhattan road network serve the June 2016 customers; vacant taxis are moved by forecast. Repositioning serves **+8.9 points** more customers (83.2% → 92.1% with 120 taxis), but the choice of forecast model makes no significant difference (§12) |
| **Code** | One Python package (`src/taxi_demand`), one config file, 8 CLI scripts, 3 notebooks, 25 tests |

## 2. Pipeline overview

Every step is a script that reads the outputs of the previous step. Nothing depends on notebook state.

```
data/raw/NYC.csv  (1,458,644 trips)
   │
   │  scripts/prepare_data.py        uses src/taxi_demand/data/  (load → clean → grid → aggregate → split)
   ▼
data/interim/trips_clean.parquet      (1,420,396 clean trips)
data/processed/demand.npz             (tensor 8736 × 2 × 10 × 10, timestamps, split indices, active cells)
data/processed/grid.json, cleaning_report.json
   │                                              │
   │  scripts/run_analysis.py                     │  scripts/train.py all
   │  uses analysis/                              │  uses features/ → models/ → training/
   ▼                                              ▼
artifacts/analysis/*.csv, *.json              artifacts/models/      (xgb/, cnn_lstm.pt, lstm.pt, hybrid/)
artifacts/figures/eda/*.png                   artifacts/predictions/ ({model}_{split}.npz)
                                                  │
                                                  │  scripts/evaluate.py        uses evaluation/
                                                  ▼
                                              artifacts/metrics/comparison_*.csv
                                              artifacts/figures/results/*.png
                                                  │
                                                  │  scripts/export_for_app.py
                                                  ▼
                                              artifacts/app/ (meta, eda, metrics, intervals .json + predictions_test.npz)
                                                  │
                                                  │  app/backend/main.py (FastAPI) + inference/predictor.py (live models)
                                                  ▼
                                              app/frontend (React + Leaflet + Recharts)  →  browser

OpenStreetMap roads + trips_clean.parquet + artifacts/app/predictions_test.npz
   │  scripts/build_simulation.py    uses simulation/roads.py
   ▼
artifacts/app/simulation/ (roads.npz, trips.parquet, congestion.json, staging.npz)
   │  scripts/run_simulation.py      uses simulation/  (engine, world)
   ▼
artifacts/metrics/simulation_*.csv   (also shown on the app's Mô phỏng page, §12)
```

All settings (grid, slot length, split dates, hyper-parameters) live in [configs/config.yaml](configs/config.yaml). `data/` and `artifacts/` are git-ignored: they are regenerated by the scripts.

## 3. Phase by phase (git history)

The work is 9 commits on branch `nguyen`, on top of the 2 initial commits. Since Phase 8, `main` is kept equal to `nguyen`: every change is committed on `nguyen`, pushed, then merged into `main`.

| Phase | Commit | What was done | Main outputs |
|---|---|---|---|
| 0 | `d9d7b22` | Project skeleton, config, requirements. Removed off-topic code (routing/VRP, trip-duration MLP, Tkinter tools, `train.csv`/`test.csv`). The old Colab notebook was kept in `legacy/` | `configs/config.yaml`, package layout |
| 1 | `a5e4faa` | Data pipeline: loading without time-zone conversion, cleaning rules with a per-rule report, regular grid, demand tensor, chronological split, tests | `demand.npz`, `cleaning_report.json` |
| 2 | `e0d1dd6` | Data analysis: hourly/weekday/daily patterns, holidays and blizzard, distributions, airports, KMeans hotspots | `artifacts/analysis`, notebooks 01–02 |
| 3 | `57e41f5` | Evaluation protocol (forecast origins), metrics, 4 baselines, global XGBoost with lag/spatial/calendar features | `comparison_*.csv`, XGBoost models |
| 4 | `ae29038` | CNN-LSTM and LSTM ablation trained by one PyTorch trainer (Poisson loss, early stopping) | `cnn_lstm.pt`, `lstm.pt` |
| 5 | `3c6cd63` | Hybrids H1 (weighted ensemble) and H2 (residual XGBoost on out-of-sample predictions) | `artifacts/models/hybrid/` |
| 6 | `c64e9cd` | Web app: predictor, data export, FastAPI API, React UI, Postman collection, API tests | `app/`, `artifacts/app/` |
| 7 | `57efa8d` | Diebold–Mariano significance test, notebook 03, README results, fresh-clone reproducibility check | `comparison_dm_test.csv`, notebook 03 |
| 8 | `153424d` | Taxi fleet simulator: OpenStreetMap road graph, traffic calibration, dispatching, forecast-driven repositioning, simulation API, Mô phỏng page, 14-day policy experiment, tests | `src/taxi_demand/simulation/`, `artifacts/app/simulation/`, `simulation_*.csv` |

To see exactly what changed in a phase: `git show --stat <commit>`.

## 4. Problems in the old code and how they were fixed

The old Colab notebook had problems that made its results invalid. The full audit is in [RESTRUCTURE_PLAN.md §1.1](RESTRUCTURE_PLAN.md); this is the short version. Knowing these lets you explain why the new numbers differ from any old ones.

| # | Old problem | Fix | Where to see the fix |
|---|---|---|---|
| P1 | Timestamps (already NYC local time) were treated as UTC and converted, shifting everything by 4–5 h | Timestamps are read as naive local time, never converted | [data/load.py](src/taxi_demand/data/load.py) |
| P2 | Metrics computed on scaled values (one model reported MAPE 327.9%) | All metrics in real trip counts | [evaluation/metrics.py](src/taxi_demand/evaluation/metrics.py) |
| P3 | Test targets imputed and smoothed; the imputer saw the test period | Targets are raw counts; every statistic is fit on train only | `historical_average_table`, `SeqScaler.fit`, `FeatureContext.build` |
| P4 | The "CNN" convolved a 5×5 grid of KMeans zone ids that had no spatial meaning | Regular geographic grid: neighbouring cells are neighbours on the map | [data/grid.py](src/taxi_demand/data/grid.py), test `test_grid_neighbours_are_geographic_neighbours` |
| P5 | The "CNN-LSTM" ran its LSTM only over calendar features | Real CNN-LSTM: a CNN per time step, then an LSTM over the sequence | [models/cnn_lstm.py](src/taxi_demand/models/cnn_lstm.py) |
| P6 | XGBoost used only demand at t−1, 240 boosters, no early stopping | One global XGBoost per horizon, 30 features, early stopping | [models/xgb.py](src/taxi_demand/models/xgb.py), [features/tabular.py](src/taxi_demand/features/tabular.py) |
| P7 | The hybrid's residual model was trained on in-sample predictions | Trained on out-of-sample May predictions | `train_hybrid` in [training/run.py](src/taxi_demand/training/run.py) |
| P8 | Calendar features defined 3 different ways; XGBoost never saw holidays | One calendar module used by every model | [features/calendar.py](src/taxi_demand/features/calendar.py) |
| P9 | January was dropped | All 6 months used | [config.yaml](configs/config.yaml) `split` |
| P10 | 15-min bins on a 1% sample: targets mostly noise | 30-min bins | `time.slot_minutes` |
| P11 | Hard-coded Colab paths, duplicated code | Package + config + scripts | the whole repo |

## 5. Data

### 5.1 Loading
[data/load.py](src/taxi_demand/data/load.py) reads `NYC.csv` and parses `pickup_datetime` / `dropoff_datetime` as **naive local time**. The check that they are already local: the fewest trips are at 04–05h and the peak is at 18–20h, which is the normal NYC pattern.

### 5.2 Cleaning
[data/clean.py](src/taxi_demand/data/clean.py), `clean_trips(df, rules)`. Rules come from `cleaning:` in the config and are applied in this order. Counts are from [data/processed/cleaning_report.json](data/processed/cleaning_report.json).

| Rule | Condition kept | Removed |
|---|---|---|
| zero_gps | No zero coordinates | 0 |
| nyc_bbox | Pickup and dropoff inside lat 40.5–41.0, lon −74.3 to −73.7 | 998 |
| duration_range | 30 s ≤ duration ≤ 2 h | 7,052 |
| duration_quantile | Duration ≤ 99.5th percentile | 7,249 |
| distance_min | Haversine distance ≥ 10 m | 5,470 |
| distance_quantile | Distance ≤ 99.5th percentile | 7,190 |
| passenger_count | 1–6 passengers | 20 |
| speed_range | 1–160 km/h | 3,131 |
| speed_quantile | Speed ≤ 99.5th percentile | 7,138 |
| **Total** | | **38,248 (2.62%) → 1,420,396 trips left** |

After cleaning: median trip 10.9 min, median distance 2.08 km, mean speed 14.2 km/h.

### 5.3 Spatial grid
[data/grid.py](src/taxi_demand/data/grid.py), class `Grid`.
- Box: lat 40.70–40.82, lon −74.02 to −73.93, split into **10 rows × 10 columns**. Each cell is about **1.33 km (north–south) × 0.76 km (east–west)**.
- **Cell id = row × 10 + col**: row 0 is the south edge, col 0 the west edge. Cell 44 is row 4, col 4 (Midtown).
- The box holds **93.7%** of all pickups (1,331,370). The rest are mostly outside Manhattan, including the airports, which are outside the grid.
- **Active cells:** a cell is active if its mean on train is ≥ 1 pickup per slot. **36 cells** qualify, holding **95.6%** of in-grid pickups. Only active cells are trained on (loss mask) and evaluated. The others are mostly water or near-empty.

Active cells: `0 1 10 11 12 13 21 22 23 24 31 32 33 34 35 41 42 43 44 45 46 52 53 54 55 56 57 63 64 66 67 68 74 75 77 85`.

### 5.4 Demand tensor
[data/aggregate.py](src/taxi_demand/data/aggregate.py), `build_demand_tensor`. Shape **(8736, 2, 10, 10)**:
- 8736 = 182 days × 48 half-hour slots
- channel 0 = **pickups** (the target), channel 1 = **dropoffs** (an input feature: cars arriving in a cell)

It is saved with the timestamps, split indices and active mask in `data/processed/demand.npz` by [data/processed.py](src/taxi_demand/data/processed.py) (the `DemandData` class).

### 5.5 Chronological split
[data/split.py](src/taxi_demand/data/split.py). No shuffling: the future is never used to predict the past.

| Split | Period | Slots | Used for |
|---|---|---|---|
| train | Jan–Apr 2016 | 5,808 | Fitting models, scalers, historical averages, clusters |
| val | May 2016 | 1,488 | Early stopping, choosing hyper-parameters, fitting the hybrids |
| test | June 2016 | 1,440 | Final scores only, never used for any decision |

## 6. Data analysis

Code: [analysis/eda.py](src/taxi_demand/analysis/eda.py), [analysis/clustering.py](src/taxi_demand/analysis/clustering.py), run by [scripts/run_analysis.py](scripts/run_analysis.py). Shown in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb) and [notebooks/02_spatial_hotspots.ipynb](notebooks/02_spatial_hotspots.ipynb), and on the app's "Phân tích dữ liệu" page.

Main findings (useful for thesis chapter 3):
- **Volume:** 7,804 trips/day on average, 182 days.
- **Hour of day:** lowest at 04–05h, highest at 18–20h. Weekends have a late-night peak (00–02h) and a later morning.
- **Weekday:** Thursday–Saturday busiest (Friday 8,369 trips/day), Monday (7,002) and Sunday (7,293) quietest.
- **Anomalies:** the **blizzard of 23–25 January 2016** cut demand to 1,617 trips on 23 January. These days are flagged `is_special` in the features. US/NY holidays are flagged `is_holiday`.
- **Airports** (outside the grid): JFK 1.5% and LaGuardia 2.5% of pickups.
- **KMeans hotspots:** pickup coordinates converted to km. Tried K ∈ {8, 12, 16, 20, 25, 30} on a 200k sample, scored on 20k points. The rule was the best silhouette among runs whose closest centres are ≥ 1 km apart: **K = 16** (silhouette 0.413, Davies–Bouldin 0.676). KMeans is used for *analysis* and as one XGBoost feature (`cell_cluster`), not as the forecasting unit (that was problem P4).

## 7. Forecasting setup: the core concept

Understand this section well. Every model, metric and API call is built on it. Code: [evaluation/protocol.py](src/taxi_demand/evaluation/protocol.py).

### 7.1 Forecast origin and horizon
A **forecast origin** `t` is the index of the last **complete** 30-minute slot we have observed. From `t`, every model predicts the next 4 slots `t+1 … t+4` (horizon h = 1..4, i.e. 30–120 min) for every active cell.

Example (the default on the app's forecast page):

```
origin t = slot 17:00–17:30 on 2016-06-17  → everything up to 17:30 is known
h=1 → slot 17:30–18:00     h=2 → 18:00–18:30     h=3 → 18:30–19:00     h=4 → 19:00–19:30
```

For that origin, H2 predicts 180.0 pickups in total over the 36 cells for 17:30–18:00, and 173 actually happened.

### 7.2 Which origins count
`split_origins(data, split, horizon)` keeps origins whose 4 target slots all fall **inside** the split and that have at least **one week (336 slots) of history** (needed for the "same slot last week" features).

| Split | Origins | Note |
|---|---|---|
| train | 5,468 | The first week of January is history only |
| val | 1,485 | |
| test | 1,437 | The first test origin is 2016-05-31 23:30: its targets are the first 4 slots of June |

The evaluation set is 1,437 origins × 4 horizons × 36 cells = **206,928 predictions per model**. Every model is scored on exactly the same ones.

### 7.3 No-leakage rules
- Features for origin `t` only use data up to `t`. Calendar features describe the *target* slot, which is known in advance.
- Scalers, historical-average tables, cell means and clusters are fit on **train only**.
- The hybrids are fit on **May** predictions made by models trained on **Jan–Apr**, so they are out-of-sample.
- June is never used for any choice. Test `test_tabular_has_no_future_leakage` checks the feature builder.

### 7.4 Metrics
[evaluation/metrics.py](src/taxi_demand/evaluation/metrics.py), `compute_metrics`. `y` = actual pickups, `ŷ` = predicted, over all origins × horizons × active cells:

| Metric | Formula | Meaning |
|---|---|---|
| MAE | mean \|y − ŷ\| | Average error in trips per cell per slot. **Main metric** |
| RMSE | √mean (y − ŷ)² | Punishes large errors more |
| WAPE | Σ\|y − ŷ\| / Σy × 100 | Error as % of total demand (robust to zeros) |
| MAPE | mean \|y − ŷ\| / y × 100, only where y ≥ 5 | Relative error. Undefined for y = 0, hence the threshold |
| R² | 1 − Σ(y − ŷ)² / Σ(y − ȳ)² | Share of variance explained |

### 7.5 Poisson noise floor
With ~4 trips per cell per slot, counts are random even if the true demand rate is known. If `Y ~ Poisson(λ)`, the best possible MAE is `E|Y − λ|`. Using λ = the best model's predictions gives **≈ 1.419**: no model can score much below this.

So the useful comparison is not "MAE vs 0" but **how much of the gap between the historical average (1.558) and the floor (1.419) a model closes**: H2 closes 48%. Code: `poisson_noise_floor` in [evaluation/evaluate.py](src/taxi_demand/evaluation/evaluate.py).

### 7.6 Significance test (Diebold–Mariano)
For each pair of models, `diebold_mariano` in [evaluation/evaluate.py](src/taxi_demand/evaluation/evaluate.py) does the following:
- Computes the per-origin difference in absolute error, averaged over horizons and cells.
- Tests whether its mean is zero, using a Newey–West variance with a one-day window (48 origins), because neighbouring origins share target slots.

Output: `artifacts/metrics/comparison_dm_test.csv`. With 15 pairs, a strict Bonferroni threshold is 0.05 / 15 ≈ 0.0033.

## 8. Models

All models output a `Forecast` (see [protocol.py](src/taxi_demand/evaluation/protocol.py)): `origins (N,)`, `y_pred (N, 4, 36)` in real counts, `cells`, `meta`. It is saved as `artifacts/predictions/{model}_{split}.npz`. This common format is what makes the comparison fair and simple.

### 8.1 Baselines
[models/baselines.py](src/taxi_demand/models/baselines.py):

| Baseline | Prediction for slot t+h |
|---|---|
| Naive | Value at t (last observed) |
| Seasonal naive (day) | Same slot yesterday (t+h−48) |
| Seasonal naive (week) | Same slot last week (t+h−336) |
| Historical average | Mean of the train months for the same weekday × slot of day × cell |

The historical average is a strong baseline because taxi demand is very periodic. Every learned model must beat it.

### 8.2 XGBoost
- Model: [models/xgb.py](src/taxi_demand/models/xgb.py), `XGBForecaster`.
- Features: [features/tabular.py](src/taxi_demand/features/tabular.py), `TabularBuilder.build(origins, h)`.
- Layout: one row = (origin, active cell), so training has 5,468 × 36 = 196,848 rows. **One global model per horizon** (4 models), shared by all cells.

30 features:

| Group | Features |
|---|---|
| Recent lags | `lag_0` … `lag_5` (pickups at t … t−5) |
| Periodic lags | `same_slot_yday` (t+h−48), `same_slot_lweek` (t+h−336) |
| Rolling | `roll_mean_3h`, `roll_std_3h`, `roll_mean_24h` |
| Inflow | `drop_0`, `drop_1` (dropoffs in the cell at t, t−1) |
| Spatial | `nb_pick_0`, `nb_pick_1` (mean pickups of the 8 neighbours at t, t−1), `nb_drop_0` |
| Cell context | `row`, `col`, `cell_mean` (train mean), `cell_cluster` (KMeans), `hist_avg_target` (historical average for the target slot) |
| Calendar (of t+h) | `hour`, `slot_of_day`, `dow`, `is_weekend`, `is_holiday`, `is_special`, `is_morning_rush`, `is_evening_rush`, `is_night` |

Most important features (gain): `hist_avg_target` ≫ `same_slot_lweek`, `lag_0`, `is_night`, `is_special`, `same_slot_yday`, `roll_mean_3h`, `slot_of_day`. Periodic history dominates.

### 8.3 CNN-LSTM
- Model: [models/cnn_lstm.py](src/taxi_demand/models/cnn_lstm.py), `CNNLSTM`, 1,061,140 parameters.
- Inputs: [features/sequences.py](src/taxi_demand/features/sequences.py), `SequenceData.batch(origins)`. Inputs are `log1p` then standardized per channel with train statistics (`SeqScaler`).

| Input | Shape (batch B) | Content |
|---|---|---|
| `x_seq` | (B, 12, 2, 10, 10) | Last 12 slots (6 h) of pickups + dropoffs on the full grid |
| `x_per` | (B, 8, 10, 10) | For each target slot t+h: pickups yesterday and last week at that slot (4 × 2 frames) |
| `x_ext` | (B, 48) | 12 calendar features × 4 target slots (sin/cos of hour, weekday, slot; weekend, holiday, special, rush, night flags) |
| target `y` | (B, 4, 10, 10) | Pickups at t+1..t+4 (loss only on the 36 active cells) |

Architecture:

```
x_seq ─► CNN per time step: Conv3×3(2→32)+BN+ReLU → Conv3×3(32→64)+BN+ReLU → MaxPool2 → Linear → 256
          ─► LSTM (2 layers, 128 units) over the 12 steps ─► last hidden state (128) ──┐
x_per ─► Conv(8→32) → Conv(32→32) → MaxPool → Linear → 128 ───────────────────────────┼─► concat (320)
x_ext ─► Linear(48→64) ───────────────────────────────────────────────────────────────┘     │
                                                                    Linear 320→256→400, reshape (4, 10, 10)
                                                                    + 1×1 conv of x_per ("seasonal skip")
                                                                    ─► Softplus ─► expected pickups ≥ 0
```

Why each piece:
- The **CNN** learns spatial patterns in each frame.
- The **LSTM** learns how they evolve over the last 6 h.
- The **periodic branch and skip** give direct access to "what happened at this slot yesterday / last week", the strongest signal.
- **Softplus** keeps outputs non-negative.
- The **Poisson loss** fits count data.

### 8.4 LSTM without CNN (ablation)
- Model: [models/lstm.py](src/taxi_demand/models/lstm.py), `LSTMOnly`, 675,424 parameters.
- Same inputs, outputs and training as the CNN-LSTM, but each frame is **flattened** into a vector (no convolution, no notion of neighbourhood).
- Purpose: measure what the CNN adds. This is the ablation in thesis chapter 4.

### 8.5 Hybrid H1: weighted ensemble
`fit_ensemble_weights` / `apply_ensemble` in [models/hybrid.py](src/taxi_demand/models/hybrid.py): `ŷ = w·CNN-LSTM + (1 − w)·XGBoost`.
- `w` is chosen per horizon on May, from 0 to 1 in steps of 0.05.
- Result: **w = 0.65 / 0.70 / 0.70 / 0.65**.

### 8.6 Hybrid H2: residual correction (best model)
`ResidualHybrid` in [models/hybrid.py](src/taxi_demand/models/hybrid.py), trained by `train_hybrid` in [training/run.py](src/taxi_demand/training/run.py).

```
CNN-LSTM and XGBoost trained on Jan–Apr ──► predict May (out-of-sample) and June
                                              │
Residual XGBoost (one per horizon):
   features = the 30 tabular features + cnn_lstm_pred + xgb_pred + (cnn_lstm_pred − xgb_pred)
   target   = actual − cnn_lstm_pred                           (fit on May, except its last 7 days)
   early stopping on the last 7 days of May
                                              │
June prediction = cnn_lstm_pred + predicted residual, clipped at 0
```

It learns *when and where* the CNN-LSTM is biased (hour, cell, disagreement with XGBoost) and corrects it. The base models are never refit on May, so June predictions stay honest.

## 9. Training settings and tuning trials

### 9.1 Deep models (CNN-LSTM, LSTM)
Trainer: [training/trainer.py](src/taxi_demand/training/trainer.py), run by [training/deep.py](src/taxi_demand/training/deep.py).

| Setting | Value |
|---|---|
| Batch size | 64, shuffled each epoch (86 batches/epoch); validation batch 512 |
| Epochs | Up to 60; early stopping when validation loss has not improved for 8 epochs; best weights restored |
| Optimizer | AdamW, lr 0.001, weight decay 1e-4 |
| LR schedule | ReduceLROnPlateau: halve lr after 2 epochs without improvement |
| Gradient clipping | Norm 1.0 |
| Loss | Poisson negative log-likelihood, masked to the 36 active cells |
| Seed | 42 |
| Hardware | CPU. The GPU driver only supports CUDA 11.2, too old for the installed PyTorch |

How the runs went:

| | Best epoch | Epochs run | LR halved at epochs | Val MAE: epoch 0 → best | Time |
|---|---|---|---|---|---|
| CNN-LSTM | 33 | 42 | 29, 36, 39 | 1.705 → 1.531 | 669 s (≈16 s/epoch) |
| LSTM | 23 | 32 | 18, 22, 26 | 1.646 → 1.527 | 114 s (≈3.6 s/epoch) |

The histories are in `artifacts/metrics/{cnn_lstm,lstm}_history.json` and plotted on the comparison page.

### 9.2 XGBoost
`count:poisson` objective, learning rate 0.02, max_depth 8, min_child_weight 200, subsample and colsample 0.8, up to 4,000 trees with early stopping after 100 rounds on validation MAE. It stopped at 1,618 / 1,610 / 1,552 / 1,709 trees, about 30 s per horizon (129 s in total).

### 9.3 Tuning trials (all chosen on May, never on June)

1. **First XGBoost settings** (squared error, lr 0.05, min_child_weight 5, early stopping on RMSE): stopped after ~50 trees, val MAE 1.574.
2. **XGBoost grid** (horizon 30 min, early stopping on MAE):

   | Objective | depth / min_child_weight / lr | Trees | Val MAE |
   |---|---|---|---|
   | squared error | 4 / 50 / 0.05 | 1492 | 1.5521 |
   | squared error | 6 / 50 / 0.03 | 1491 | 1.5496 |
   | squared error | 6 / 200 / 0.03 | 1502 | 1.5501 |
   | squared error | 8 / 200 / 0.02 | 694 | 1.5504 |
   | Poisson | 4 / 50 / 0.05 | 1478 | 1.5457 |
   | Poisson | 6 / 50 / 0.03 | 1618 | 1.5446 |
   | Poisson | 6 / 200 / 0.03 | 1903 | 1.5442 |
   | **Poisson** | **8 / 200 / 0.02** | 1618 | **1.5428** ← chosen |

   Poisson beat squared error in every setting. Overall val MAE improved 1.574 → 1.554. On test, MAE barely moved (1.557 → 1.554) and RMSE rose slightly (2.145 → 2.183), because selection optimized MAE.
3. **Optimizers for the CNN-LSTM** ([scripts/compare_optimizers.py](scripts/compare_optimizers.py), 20 epochs each): AdamW 1.535 · Adam 1.538 · RAdam 1.548 · SGD+momentum 1.681 val MAE. AdamW was kept. RAdam and SGD were still improving at epoch 19, so the ranking holds for a short budget only.
4. **H2 objective**, on the last 7 days of May. The CNN-LSTM alone scores 1.511 there.

   | Objective | Hold-out MAE | Trees used |
   |---|---|---|
   | Squared error | 1.504 | 1–20 (stops almost at once) |
   | Pseudo-Huber | 1.487 | 25–76 |
   | **Absolute error** | **1.483** | 106–392 ← chosen |

   This moved H2's test MAE from 1.509 to **1.491**.

**Not tuned:** the deep models' batch size, learning rate, look-back and layer sizes are standard values set once, and every model was trained with a single seed (see [§21](#21-limitations)).

## 10. Results

### 10.1 Main table (test, June 2016)

| Model | MAE | RMSE | WAPE % | MAPE % (y ≥ 5) | R² | Train time (CPU) |
|---|---|---|---|---|---|---|
| Naive | 2.212 | 3.185 | 56.6 | 43.0 | 0.371 | – |
| Seasonal naive (day) | 2.185 | 3.189 | 55.9 | 41.9 | 0.369 | – |
| Seasonal naive (week) | 2.041 | 2.954 | 52.2 | 40.1 | 0.459 | – |
| Historical average | 1.558 | 2.194 | 39.8 | 29.4 | 0.702 | – |
| XGBoost | 1.554 | 2.183 | 39.7 | 29.1 | 0.704 | 129 s |
| LSTM (no CNN) | 1.507 | 2.122 | 38.5 | 28.2 | 0.721 | 114 s |
| CNN-LSTM | 1.516 | 2.131 | 38.8 | 28.2 | 0.718 | 669 s |
| H1 weighted ensemble | 1.513 | 2.125 | 38.7 | 28.2 | 0.720 | 808 s* |
| **H2 residual** | **1.491** | **2.100** | **38.1** | **27.8** | **0.727** | 808 s* |

\* includes the training time of its base models. The Poisson noise floor is ≈ 1.419.

MAE by horizon (30 / 60 / 90 / 120 min):

| Model | 30 | 60 | 90 | 120 |
|---|---|---|---|---|
| H2 | **1.487** | **1.491** | **1.492** | **1.496** |
| LSTM | 1.502 | 1.505 | 1.508 | 1.514 |
| CNN-LSTM | 1.514 | 1.514 | 1.517 | 1.520 |
| XGBoost | 1.542 | 1.552 | 1.558 | 1.563 |
| Historical average | 1.557 | 1.557 | 1.558 | 1.559 |

Error grows only slightly with the horizon, because the periodic inputs (yesterday, last week) are known for every horizon.

### 10.2 Significance (Diebold–Mariano)
- H2 is better than **every** other model: p < 10⁻⁶ in each pair.
- All deep and hybrid models beat XGBoost and the historical average (p < 10⁻⁴).
- **XGBoost is not significantly better than the historical average** (p = 0.16).
- **LSTM is significantly better than CNN-LSTM** on test (p = 0.0001), though they are tied on May (1.527 vs 1.531).

### 10.3 What the results mean
1. **The hybrid is the contribution:** combining the CNN-LSTM with XGBoost on its residuals gives the best and most significant improvement.
2. **The CNN adds nothing at this resolution.** On a 10×10 grid built from a 1% sample, the spatial signal is weak. The flattened LSTM already sees every cell, and periodic history dominates. This is an honest negative result: report it as an ablation finding.
3. **Alone, XGBoost ≈ the historical average.** Its top feature *is* the historical average, so the extra features add little on their own. Its value appears in the hybrid, as a correction model.
4. **All errors are close to the noise floor.** WAPE ≈ 38% sounds high, but with ~4 trips per cell per slot much of it is unavoidable randomness.

Figures: `artifacts/figures/results/` (overall MAE/RMSE, MAE by horizon and hour, WAPE map per cell, busiest cell series, feature importance, learning curves). Full analysis: [notebooks/03_results_analysis.ipynb](notebooks/03_results_analysis.ipynb).

## 11. Web application

### 11.1 Architecture

```
Browser (React SPA)  ──HTTP/JSON──►  FastAPI (app/backend/main.py)
                                        ├─ Store: precomputed JSON + test predictions from artifacts/app/   (fast pages)
                                        └─ Predictor (src/taxi_demand/inference/predictor.py): loads trained
                                           models once and runs them on demand                            (live forecast)
```

- `scripts/export_for_app.py` precomputes everything the pages need, so the app starts fast and never reads the raw CSV.
- The backend warms up the models in a background thread at startup.
- Warm inference time: CNN-LSTM ≈ 12 ms, XGBoost ≈ 70 ms, H2 ≈ 170 ms.
- "Live" means the model runs when you click, on the historical data up to the chosen time. It is a replay of June 2016, not a live NYC feed.

### 11.2 API

Interactive docs at http://127.0.0.1:8000/docs when the backend runs.

| Method | Endpoint | Returns |
|---|---|---|
| GET | `/api/health` | Status |
| GET | `/api/meta` | Grid GeoJSON, active cells, models, test range, summary and cleaning info |
| GET | `/api/eda` | EDA aggregates for the analysis page |
| GET | `/api/metrics` | Comparison tables, DM tests, feature importance, learning curves, optimizer table |
| GET | `/api/demand?model&h&ts` (or `&i`) | Actual, predicted, error and 80% interval for every active cell at one origin |
| GET | `/api/cells/{cell}/series?models&h&start&days` | Time series of actual vs predicted for one cell |
| GET | `/api/timeline?model&h` | Total demand over the test month, actual vs predicted |
| POST | `/api/forecast` `{ts, model, top_n}` | Live inference for the next 2 h + top-N cells + latency |
| … | `/api/simulation/…` | Taxi fleet simulator, see [§12.8](#128-api-and-page) |

The 80% interval is the 10th–90th percentile of each model's validation errors, per horizon (one width for all cells).

### 11.3 Pages
Files in [app/frontend/src/pages/](app/frontend/src/pages/):

| Tab | File | Shows |
|---|---|---|
| Tổng quan | `Overview.jsx` | KPIs, total demand chart for June (actual vs forecast), pipeline, model ranking |
| Phân tích dữ liệu | `Analysis.jsx` | Daily series with holidays/blizzard, hourly and weekday profiles, weekday×hour heatmap, KMeans hotspot map, distributions, K selection |
| Bản đồ nhu cầu | `DemandMap.jsx` | Grid map with time slider/playback, model and horizon choice, actual/predicted/error. Click a cell → 3-day series with 80% band |
| So sánh mô hình | `Comparison.jsx` | Metrics table with noise floor, by horizon and hour, WAPE map, feature importance, DM test table, learning curves, optimizer table |
| Dự báo | `Forecast.jsx` | Pick a "current time" and a model → live forecast map, per-slot totals, top 10 cells to send taxis to |
| Mô phỏng | `Simulation.jsx` | Taxi fleet simulator: adjustable scenario, animated map with signals, add customers by coordinates, run comparison, experiment results (§12) |

Shared pieces:
- [api.js](app/frontend/src/api.js): one function per endpoint
- [utils.js](app/frontend/src/utils.js): Vietnamese model names, colours, formatting
- [components/GridMap.jsx](app/frontend/src/components/GridMap.jsx): Leaflet grid map
- [components/SimMap.jsx](app/frontend/src/components/SimMap.jsx): animated simulator map (canvas over Leaflet)
- [components/ui.jsx](app/frontend/src/components/ui.jsx): cards, KPI tiles, heatmap

## 12. Taxi fleet simulator

Phase 8 adds a simulator that turns the forecasts into **dispatch decisions** and measures what they are worth in service terms. Taxis drive on the real street network of Manhattan, pick up and drop off customers, and signal every step. Vacant taxis can be sent ahead of time to cells where a forecast model expects more customers than there are taxis. The simulator answers a question the MAE table cannot: **does a better forecast give better service?**

It is a **discrete-time simulation** with a 5-second clock. It is shown on the app's **Mô phỏng** page and evaluated with a 14-day experiment ([§12.7](#127-experiment-does-forecasting-help)).

### 12.1 Components

```
scripts/build_simulation.py  (once, ~1.5 min)  →  artifacts/app/simulation/
    roads.npz         road graph of Manhattan (OpenStreetMap)
    trips.parquet     June 2016 customers
    congestion.json   travel-time factor per hour, fitted on Jan–Apr
    staging.npz       waiting points per active cell, from Jan–Apr pickups

src/taxi_demand/simulation/
    roads.py     RoadNetwork: graph, shortest paths (Dijkstra), route geometry
    world.py     World: everything read-only (roads, customers, traffic factors, forecasts of every model)
    engine.py    Simulation: taxis, customers, dispatching, repositioning, signals, measures

app/backend/simulation.py                                   API, one session per browser tab
app/frontend/src/pages/Simulation.jsx, components/SimMap.jsx   the "Mô phỏng" page
scripts/run_simulation.py                                   14-day policy experiment
```

The simulator uses the forecasts already stored in `artifacts/app/predictions_test.npz`. It does not run the models again, so a simulated hour takes only 1–2 s to compute.

### 12.2 Inputs (`build_simulation.py`)

**Road network** ([simulation/roads.py](src/taxi_demand/simulation/roads.py), `RoadNetwork.from_osm`)
- **Download:** OpenStreetMap roads that cars can use (motorway down to residential and living street) inside the grid box plus a 0.005° margin, through the Overpass API. If the main server is down, mirrors are tried. The download is cached in `data/raw/osm/roads_manhattan.json`.
- **Directions:** the graph is **directed**. `oneway=yes` keeps one direction and `oneway=-1` reverses it; motorways and roundabouts are one-way by default.
- **Closed roads:** ways with `access=no/private` or `motor_vehicle=no/private` are dropped.
- **Nodes and edges:** only intersections and way ends become nodes; the points between them become the edge's shape. The weight is the free-flow travel time: length ÷ an assumed speed per road class (`SPEED_KMH`, e.g. primary 40 km/h, residential 30 km/h). Only the ratios between classes matter, because the absolute level is calibrated next.
- **Reachability:** only the **largest strongly connected component** is kept, so every node can reach every other node.
- **Result:** **10,122 nodes, 18,594 directed edges, ≈ 1,614 km of lanes.**

**Traffic calibration** (`calibrate`)
- **Method:** 60,000 **training (Jan–Apr)** trips are matched to the nearest road nodes. Up to 400 per (weekday/weekend, hour) are routed at free-flow speed, and the **median of real duration ÷ free-flow time** is taken for each pair. That gives 24 factors for weekdays and 24 for weekends.
- **Values:** weekdays range from ≈ 1.6 at 04–05h to ≈ 3.3 at midday.
- **During a run:** `World.travel_factor` interpolates between hours (the factor of hour h applies at h:30), and every route time is multiplied by it.
- **Check on unseen June trips:** median real trip 624 s, median simulated 568 s, **median absolute error 22.6% per trip.**

**Customers**
- **Source:** June 2016 trips (plus the last 6 hours of May, used only to place the fleet).
- **Filter:** both ends inside the grid and within 250 m of a road, with different start and end nodes. **198,007 of 229,831 trips (86.2%)** are kept.
- **Representation:** each trip is one customer, with its real request time, coordinates and snapped road nodes.

**Staging points**
- **Purpose:** a taxi sent to a cell needs a concrete place to wait.
- **Method:** for each of the 36 active cells, 15 road nodes are sampled from **Jan–Apr pickup locations** in that cell. Taxis therefore wait where customers actually appear, not at the centre of a square.

No June data is used for any calibration or staging choice.

### 12.3 Taxis and customers ([simulation/engine.py](src/taxi_demand/simulation/engine.py))

**Taxi states**

```
            assigned                 arrives            45 s
  IDLE ─────────────────► TO_PICKUP ─────────► BOARDING ─────► OCCUPIED
   ▲  │                                                              │ arrives
   │  │ forecast shortage                                            ▼
   │  └──► REPOSITIONING ──(arrives)──► IDLE              DROPPING (30 s)
   │                                                                 │
   └───────────────── signal "free" ◄────────────────────────────────┘
```

| State | Map colour | Meaning |
|---|---|---|
| `idle` | green | Vacant, parked where it last stopped |
| `repositioning` | purple | Vacant, driving to a cell with a forecast shortage |
| `to_pickup` | orange | Driving empty to an assigned customer |
| `boarding` / `dropping` | pink | Stopped while the customer gets in (45 s) or out (30 s) |
| `occupied` | blue | Carrying a customer |

- **Timing:** each state ends at an exact time (`Taxi.until`), not at the next 5-second tick, so waiting times do not depend on the tick size.
- **Free signal:** after the drop-off the taxi signals that it is free and waits there, unless repositioning moves it.

**Movement**
- **Legs:** a drive is a `Leg`, the route's points with the arrival time and distance at each point. Times are free-flow × the congestion factor at departure.
- **Position:** at any moment it is interpolated along the leg, so taxis can be anywhere, including mid-block.
- **Changing route while moving:** a repositioning taxi can be given a customer while driving. It first finishes the road segment up to the next intersection, then follows the new route. The two legs join without a jump.

**Customers**
- **Replayed customers** appear at their real 2016 request time and **give up after `max_wait_min`** (default 10 min) if no taxi has been assigned. Giving up counts as **lost**.
- **Customers added by the user** (map click or coordinates) are handled as follows:
  - The pickup point must be within 300 m of a road; a point in the river is rejected with the distance in the message.
  - Without a destination, one is drawn from **real trips that started near that point**.
  - They are matched first and never give up, so a demo always completes.

**Fleet start:** the taxis start at the drop-off points of the last 500 real trips before the start time.

### 12.4 Dispatching (every 10 s)

1. Collect the **waiting customers** and the **vacant taxis** (idle or repositioning).
2. Compute the **pickup time** of every customer–taxi pair.
   - One reverse Dijkstra per customer gives the time from every node to that customer at once, so this step is cheap.
   - For a moving taxi, the time to reach its next intersection is added.
3. **Rule:** a pair is not allowed if *time already waited + pickup time > maximum wait*. No customer is sent a taxi they would not wait for.
4. **Matching:** the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`) pairs customers and taxis with the smallest total pickup time. This beats "nearest taxi first" when several customers compete for the same taxi.
5. **Unmatched customers** wait and are retried 10 s later.

### 12.5 Repositioning with the forecast (every 5 min)

This is where the forecasting models enter.

1. **Expected demand** (`World.expected_demand`): forecast pickups per active cell over the **next 30 minutes**.
   - **No look-ahead:** it uses the forecast issued at the end of the **last complete slot**, with the same origin rule as §7.1. At 17:10 that is the forecast with origin 16:30, i.e. data up to 17:00.
   - **Blending:** the next 30 minutes cover the rest of the current slot (h=1) and the start of the next one (h=2), so the two are mixed by the time already elapsed. At 17:10 that is ⅔ h=1 + ⅓ h=2.
   - Test `test_forecast_uses_only_the_past` checks this rule.
2. **Supply per cell:** taxis idle there, repositioning towards it, dropping off there, or carrying a customer who will be dropped there within 15 min.
3. **Target:** the total supply is split between cells in proportion to the forecast: target = demand share × total supply, and gap = target − supply.
   - **Slots:** cells short by ≥ 0.5 taxi get rounded slots.
   - **Candidates:** idle taxis in cells with a surplus, or outside the active cells, are candidates to move, longest-idle first.
4. **Moves:** the Hungarian algorithm assigns candidates to slots by travel time to a random staging point of the cell. Moves longer than **12 min** are not allowed.

With policy `none`, no taxi is ever moved in advance. Each policy name is a model whose stored forecasts are used: `hist_avg`, `xgboost`, `cnn_lstm`, `hybrid_residual`, and so on. The pseudo-model `oracle`, which uses the **actual** June demand, is available only in the experiment, as an upper bound.

### 12.6 Signals, measures and scenarios

**Signals:** every change is recorded with its time and location.

| Signal | Meaning |
|---|---|
| `request` | A customer calls a taxi |
| `assigned` | A taxi is sent, with its expected pickup time |
| `pickup` | The taxi reaches the customer |
| `dropoff` | The customer gets out; the taxi signals it is free |
| `reposition` | A vacant taxi is sent towards a forecast shortage |
| `lost` | A customer gives up |

**Measures** (`Simulation.stats`)

| Measure | Definition |
|---|---|
| Service rate | served ÷ (served + lost) |
| Average / 90th-percentile wait | taxi arrival − request time, for customers who were picked up |
| Utilisation | share of fleet time spent carrying a customer |
| Empty km / occupied km | km driven without / with a customer (including drives still in progress) |

**Scenario settings** (`SimParams`; defaults in `simulation:` of [config.yaml](configs/config.yaml))

| Setting | Effect |
|---|---|
| `fleet_size` | Number of taxis. Default 120 ≈ 1% of the NYC yellow fleet, matching the ≈ 1% trip sample |
| `policy` | `none` or a forecast model |
| `demand_scale` | 0.5 keeps half the customers; 1.5 adds copies of real trips moved randomly by up to ±10 min |
| `traffic_scale` | Multiplies all travel times (1.5 = 50% slower) |
| `max_wait_min`, `replay`, `duration_h`, `seed`, `start` | Customer patience, whether real customers appear, length, randomness, start time |

**Fair comparisons:** customers and starting positions depend only on the seed, never on the policy. Test `test_same_seed_same_customers_for_every_policy` checks this. Two runs that differ only in policy therefore see exactly the same customers.

### 12.7 Experiment: does forecasting help?

**Design** ([scripts/run_simulation.py](scripts/run_simulation.py)):
- 14 full days (6–19 June 2016) × fleets of 100, 120 and 160 taxis × 6 policies = **252 simulated days**, run in 10 parallel processes in ≈ 18 min.
- Results are **paired by day**, with 95% confidence intervals from a t-distribution over the 14 daily differences.

Daily averages, 120 taxis (`artifacts/metrics/simulation_policies.csv`):

| Repositioning policy | Served | Lost / day | Average wait | Utilisation | Empty km / day |
|---|---|---|---|---|---|
| None | 83.2% | 1,101 | 5.6 min | 33.4% | 6,050 |
| Historical average | 92.3% | 504 | 4.7 min | 37.3% | 8,387 |
| XGBoost | 92.2% | 514 | 4.7 min | 37.2% | 8,411 |
| CNN-LSTM | 91.9% | 531 | 4.7 min | 37.1% | 8,207 |
| **H2** | 92.1% | 520 | 4.7 min | 37.2% | 8,259 |
| Oracle (real future demand) | 92.6% | 486 | 4.6 min | 37.4% | 8,981 |

Customers served by fleet size:

| Fleet | None | Historical average | H2 | Oracle |
|---|---|---|---|---|
| 100 | 74.6% | 84.2% | 84.2% | 84.6% |
| 120 | 83.2% | 92.3% | 92.1% | 92.6% |
| 160 | 93.7% | 99.0% | 99.0% | 99.1% |

Paired differences, 120 taxis (`simulation_paired.csv`):

| Comparison | Served | Average wait | Empty km / day |
|---|---|---|---|
| H2 − none | **+8.9 pts** [7.1, 10.7] | **−53 s** [−70, −36] | **+2,209** [2,022, 2,396] |
| H2 − historical average | −0.2 pts [−0.7, 0.2], n.s. | +1 s [−1, 3], n.s. | **−128** [−192, −64] |
| H2 − XGBoost | −0.1 pts [−0.5, 0.3], n.s. | −0.1 s, n.s. | **−151** [−222, −81] |
| Oracle − H2 | +0.5 pts [−0.1, 1.1], n.s. | **−5.8 s** [−8.0, −3.6] | **+722** [556, 888] |

**What it means:**
1. **Repositioning by forecast clearly helps.** With 120 taxis it serves about 9 points more customers and cuts the average wait by almost a minute. The cost is about 37% more empty km, the fuel spent moving vacant taxis.
2. **The choice of model barely matters for service.** H2, XGBoost, CNN-LSTM and the historical average do not differ significantly in customers served at any fleet size. With 160 taxis H2's average wait is even 4 s longer than the historical average's (significant, but negligible).
3. **H2 is a little more efficient.** It needs about 1.5% fewer empty km than the historical average and XGBoost for the same service.
4. **Even perfect knowledge adds little.** The oracle gains at most 0.5 points. What still limits service is the dispatching rule and the fleet size, not the forecast.

**Why better forecasts do not mean more customers served:**
- **Shares, not counts:** repositioning only needs each cell's *share* of demand over the next 30 minutes, which is dominated by the regular daily pattern that every model captures, including the historical average.
- **Whole taxis:** moves are rounded to whole taxis, so an error of a few tenths of a trip per cell rarely changes a decision.

This is an honest finding to report: *for this use, a simple forecast is enough; the accuracy gained by H2 matters for the forecasts themselves, not for this repositioning rule.*

### 12.8 API and page

| Method | Endpoint (`/api/simulation/…`) | Purpose |
|---|---|---|
| GET | `/meta` | Limits, defaults, policies, experiment results |
| POST | `/sessions` | Create a simulation from a scenario |
| POST | `/sessions/{id}/advance` `{seconds, track, animate}` | Run and return positions every 5 s, signals, customers, measures, forecast map and the followed taxi's route. With `animate: false`, up to 1 hour per call (used by "Chạy nhanh") |
| POST | `/sessions/{id}/customers` `{lat, lon, dest_lat?, dest_lon?}` | Add a customer by coordinates |
| GET | `/sessions/{id}/taxis/{n}` | One taxi's state and route |
| DELETE | `/sessions/{id}` | End the session |

- **Sessions** live in server memory, at most 8 at a time (the oldest is dropped). Each has a lock, so two requests cannot change it at once.
- **Smooth animation:** the page keeps a **playback buffer**. It requests the next stretch of simulated time before the playhead reaches it, then interpolates positions and headings between the 5-second samples at every screen frame.
- **Signals and measures** appear when the playhead reaches their time, so the log matches the map.
- **Drawing:** taxis, customers, routes and signal pulses are drawn on one canvas over the Leaflet map.

Page sections:
1. **Kịch bản mô phỏng:** all scenario settings; they apply on *Tạo mô phỏng mới*.
2. **Map:** play/pause, speed ×10–×240, *Chạy nhanh đến hết*, forecast overlay, number of taxis per state.
3. **Thêm khách hàng:** pick points on the map or type coordinates. The taxi sent to that customer is followed automatically.
4. **Theo dõi một taxi:** click a taxi for its state, customer, trips and km.
5. **Tín hiệu:** the live signal log, with a filter for the user's own customers.
6. **KPIs** and **So sánh các lần mô phỏng của bạn:** each finished run is kept in the browser (last 20) and can be reloaded with *Dùng lại thông số*.
7. **Thí nghiệm:** the results of §12.7.

### 12.9 Simplifications

1. **Today's map:** the road network is 2026 OpenStreetMap, not 2016.
2. **Simple traffic:** travel times depend only on hour and day type (median error ≈ 23% per trip). They have no randomness and do not react to the taxis.
3. **Small world:** customers and fleet are both ≈ 1% of reality, so taxis are spread thinner and waits (≈ 5 min) are longer than in the real city.
4. **Partial demand:** trips with an end outside the grid are left out (13.8%).
5. **Weak "none" baseline:** in the "none" policy taxis wait where they are, while real drivers look for customers on their own. The real gain from repositioning would be smaller.
6. **Simple customers:** no ride-sharing and no advance booking; customers board at the nearest intersection, not the exact door.
7. **Simple rules:** dispatching is batched every 10 s and repositioning uses a proportional rule. Nothing optimises over future time.

## 13. Tests and reproducibility

`pytest` runs 25 tests ([tests/](tests/)):
- **[test_data.py](tests/test_data.py)** (7): haversine distance, grid assignment, grid neighbours are map neighbours, tensor counts, chronological split, cleaning rules, processed-data checks.
- **[test_models.py](tests/test_models.py)** (7): metric formulas, origins inside splits, baseline shapes, neighbour mean, **no future leakage in features**, target shapes, DM test.
- **[test_api.py](tests/test_api.py)** (4): health/meta, demand snapshot, series and error cases, and **the live forecast equals the stored test prediction**. That last test proves the app runs the same models as the evaluation. These tests are skipped if `artifacts/app` is missing.
- **[test_simulation.py](tests/test_simulation.py)** (7):
  - the road graph handles one-way streets, shape points and closed or unreachable roads;
  - repositioning uses only forecasts available at that moment;
  - for both `none` and H2, every customer is served, lost, waiting or on board, event times are in order, waits respect the limit and no taxi moves faster than a free motorway;
  - every policy sees the same customers, and `demand_scale` works;
  - an added customer goes through request → assigned → pickup → drop-off, and a point in the river is rejected;
  - the simulation API works end to end.

  Skipped if `artifacts/app/simulation` is missing.

The Postman collection ([app/backend/postman_collection.json](app/backend/postman_collection.json)) has 12 requests and 18 assertions (5 requests for the simulator); all pass.

**Fresh-clone check (Phase 7):** from a clean clone of `nguyen` plus `NYC.csv`, the tensor, grid and KMeans clusters were bit-identical, and the baselines and XGBoost reproduced the same test metrics. The deep models were not re-run there (CPU time).

---

# Part B — Tracing guide

## 14. Recommended reading order

Seven sessions of 1–2 hours each. In each one, read the code, then run the matching snippet from [§16](#16-hands-on-inspect-the-project-in-python).

| # | Goal | Read | Then |
|---|---|---|---|
| 1 | The big picture | This report Part A, [config.yaml](configs/config.yaml), [config.py](src/taxi_demand/config.py) | Open notebooks 01 and 02 |
| 2 | From CSV to tensor | [load.py](src/taxi_demand/data/load.py) → [clean.py](src/taxi_demand/data/clean.py) → [grid.py](src/taxi_demand/data/grid.py) → [aggregate.py](src/taxi_demand/data/aggregate.py) → [split.py](src/taxi_demand/data/split.py) → [processed.py](src/taxi_demand/data/processed.py), driven by [prepare_data.py](scripts/prepare_data.py) | Snippet A |
| 3 | The forecasting problem | [protocol.py](src/taxi_demand/evaluation/protocol.py) (origins!), [metrics.py](src/taxi_demand/evaluation/metrics.py), [baselines.py](src/taxi_demand/models/baselines.py) | Snippet B |
| 4 | XGBoost | [calendar.py](src/taxi_demand/features/calendar.py) → [tabular.py](src/taxi_demand/features/tabular.py) → [xgb.py](src/taxi_demand/models/xgb.py) → `train_xgb` in [run.py](src/taxi_demand/training/run.py) | Snippet C |
| 5 | Deep models and hybrids | [sequences.py](src/taxi_demand/features/sequences.py) → [cnn_lstm.py](src/taxi_demand/models/cnn_lstm.py), [lstm.py](src/taxi_demand/models/lstm.py) → [trainer.py](src/taxi_demand/training/trainer.py) → [deep.py](src/taxi_demand/training/deep.py) → [hybrid.py](src/taxi_demand/models/hybrid.py) + `train_hybrid` | Snippet D |
| 6 | Evaluation and app | [evaluate.py](src/taxi_demand/evaluation/evaluate.py), [scripts/evaluate.py](scripts/evaluate.py), notebook 03 → [predictor.py](src/taxi_demand/inference/predictor.py) → [main.py](app/backend/main.py) → [api.js](app/frontend/src/api.js) → one page, e.g. [Forecast.jsx](app/frontend/src/pages/Forecast.jsx) | Snippet E, run the app |
| 7 | Simulator | §12, then [roads.py](src/taxi_demand/simulation/roads.py) → [world.py](src/taxi_demand/simulation/world.py) → [engine.py](src/taxi_demand/simulation/engine.py) (`step`, `_dispatch`, `_reposition`, `_advance_taxi`) → [app/backend/simulation.py](app/backend/simulation.py) → [Simulation.jsx](app/frontend/src/pages/Simulation.jsx) | Snippet G, then the Mô phỏng page |

Tip: every script has a docstring at the top saying what it reads and writes. Read that first.

## 15. Follow one number end to end

Take **H2's test MAE = 1.491** in the README and walk it back to the raw data:

```
README.md results table
  ◄── artifacts/metrics/comparison_overall.csv        (row hybrid_residual, column MAE)
      ◄── scripts/evaluate.py → evaluation/evaluate.py: compare()
            loads every artifacts/predictions/*_test.npz (load_forecasts), aligns them on common origins,
            builds actual targets with protocol.targets(), calls metrics.compute_metrics()
          ◄── artifacts/predictions/hybrid_residual_test.npz
              ◄── scripts/train.py hybrid → training/run.py: train_hybrid()
                    ResidualHybrid.fit() on May, .predict() on June   (models/hybrid.py)
                  ├── artifacts/predictions/cnn_lstm_test.npz + cnn_lstm_val.npz
                  │     ◄── scripts/train.py cnn_lstm → training/deep.py: train_deep()
                  │           Trainer.fit()/predict() (training/trainer.py) on CNNLSTM (models/cnn_lstm.py)
                  │           inputs from SequenceData.batch() (features/sequences.py)
                  ├── artifacts/predictions/xgboost_test.npz + xgboost_val.npz
                  │     ◄── scripts/train.py xgb → training/run.py: train_xgb()
                  │           XGBForecaster (models/xgb.py), features from TabularBuilder (features/tabular.py)
                  └── all of them read data/processed/demand.npz
                        ◄── scripts/prepare_data.py → data/load.py → clean.py → grid.py → aggregate.py → split.py
                              ◄── data/raw/NYC.csv
```

To check the first link yourself, recompute the number from the prediction file (Snippet B prints `1.4913838`).

## 16. Hands-on: inspect the project in Python

Run from the project root with `.\.venv\Scripts\python.exe` (or in a notebook with the "taxi-demand" kernel). All snippets were tested; the outputs shown are real.

**A. The data**
```python
from taxi_demand.config import load_config
from taxi_demand.data.processed import load_processed
cfg = load_config(); data = load_processed(cfg)

print(data.tensor.shape)                       # (8736, 2, 10, 10)
print(data.timestamps[0], data.timestamps[-1]) # 2016-01-01 00:00:00  2016-06-30 23:30:00
print({k: len(v) for k, v in data.splits.items()})   # {'train': 5808, 'val': 1488, 'test': 1440}
print(data.active_cells)                       # the 36 active cell ids
r, c = divmod(44, 10)                          # cell 44 = row 4, col 4 (Midtown)
print(data.pickups[:48, r, c])                 # pickups in cell 44 for each half hour of 1 Jan 2016
```

**B. Origins, targets, and recomputing a result**
```python
import numpy as np
from taxi_demand.evaluation.protocol import split_origins, targets, Forecast
o = split_origins(data, "test", 4)             # 1437 origins; first = 2016-05-31 23:30
y = targets(data, o, 4, data.active_cells)     # (1437, 4, 36) actual pickups
fc = Forecast.load(cfg.artifacts_dir / "predictions" / "hybrid_residual_test.npz")
print((fc.origins == o).all(), np.abs(fc.y_pred - y).mean())   # True 1.4913838  ← H2 test MAE
```
Try other files (`xgboost_test.npz`, `cnn_lstm_test.npz`, `hist_avg_test.npz`), or one horizon (`y[:, 0]`) or one cell (`y[:, :, j]`).

**C. The XGBoost feature table**
```python
from taxi_demand.training.run import _tabular
b = _tabular(cfg, data)                        # builds the train-only context (HA table, clusters, ...)
X, y1 = b.build(o[:1], 1)                      # 1 origin, horizon 1 → 36 rows (one per active cell) × 30 features
print(X.shape); print(X.head())
```

**D. A deep-model batch**
- Open [features/sequences.py](src/taxi_demand/features/sequences.py) and look at `SequenceData.batch`: it returns `x_seq, x_per, x_ext, y` with the shapes in [§8.3](#83-cnn-lstm).
- `load_deep` in [training/deep.py](src/taxi_demand/training/deep.py) shows how a saved `.pt` file is turned back into a working model.

**E. A live forecast (what the app's Dự báo page does)**
```python
from taxi_demand.inference.predictor import Predictor
p = Predictor()
res = p.forecast("2016-06-17 17:00", "hybrid_residual")
print(res["origin"], res["targets"][0])        # 2016-06-17 17:00:00  2016-06-17 17:30:00
print(round(sum(res["pred"][0]), 1), sum(res["actual"][0]))   # 180.0 173  (total over 36 cells, h=1)
print(res["latency_ms"])
```

**F. The API** (with the backend running, in PowerShell)
```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
Invoke-RestMethod "http://127.0.0.1:8000/api/demand?model=xgboost&h=2&ts=2016-06-17 17:00"
Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/forecast -ContentType application/json `
  -Body '{"ts": "2016-06-17 17:00", "model": "cnn_lstm", "top_n": 5}'
```

**G. A simulation (what the Mô phỏng page and the experiment do)**
```python
from taxi_demand.simulation import World, Simulation, SimParams
w = World.load(cfg)                            # roads, customers, traffic factors, stored forecasts
for policy in ("none", "hybrid_residual"):
    sim = Simulation(w, "2016-06-15 17:00", SimParams(fleet_size=120, policy=policy, duration_h=4))
    sim.run(4 * 3600)                          # a few seconds
    st = sim.stats()
    print(policy, st["served"], st["lost"], st["avg_wait_s"], st["empty_km"])
# none 1326 218 341.7 1554.6
# hybrid_residual 1351 194 330.0 1684.2
sim.add_customer(40.758, -73.9855)             # a customer at Times Square (raises if the point is off-road)
```
The same customers appear in both runs, so the difference is due to the policy alone.

## 17. Where is…?

| Question | Look in |
|---|---|
| Change grid size, slot length, split dates, hyper-parameters | [configs/config.yaml](configs/config.yaml) |
| How a trip gets its cell | `Grid.assign` in [data/grid.py](src/taxi_demand/data/grid.py) |
| How "active cells" are chosen | `prepare_data.py` + `grid.active_min_mean` in the config |
| Holiday / special-day / rush-hour definitions | [features/calendar.py](src/taxi_demand/features/calendar.py) |
| The XGBoost feature list | Module docstring of [features/tabular.py](src/taxi_demand/features/tabular.py) |
| The loss function | `masked_loss` in [training/trainer.py](src/taxi_demand/training/trainer.py) |
| Early stopping and LR schedule | `Trainer.fit` in [training/trainer.py](src/taxi_demand/training/trainer.py) |
| Where models are registered / how `train.py all` works | `TRAINERS` in [training/run.py](src/taxi_demand/training/run.py) + registrations in [training/deep.py](src/taxi_demand/training/deep.py) |
| Model display names (English) | `DISPLAY_NAMES` in [evaluation/evaluate.py](src/taxi_demand/evaluation/evaluate.py) |
| Model display names (Vietnamese, in the app) | `MODEL_VI` in [app/frontend/src/utils.js](app/frontend/src/utils.js) |
| Noise floor / DM test | `poisson_noise_floor`, `diebold_mariano` in [evaluation/evaluate.py](src/taxi_demand/evaluation/evaluate.py) |
| Result figures | [evaluation/plots.py](src/taxi_demand/evaluation/plots.py) → `artifacts/figures/results/` |
| Prediction intervals in the app | `intervals` block in [scripts/export_for_app.py](scripts/export_for_app.py) |
| An API endpoint | `@app.get` / `@app.post` in [app/backend/main.py](app/backend/main.py) |
| A UI text or chart | The page file in [app/frontend/src/pages/](app/frontend/src/pages/) |
| Simulator settings (fleet, waits, dispatch and repositioning intervals) | `simulation:` in [configs/config.yaml](configs/config.yaml), `SimParams` in [simulation/engine.py](src/taxi_demand/simulation/engine.py) |
| Road speeds by road class, one-way handling | `SPEED_KMH`, `RoadNetwork.from_osm` in [simulation/roads.py](src/taxi_demand/simulation/roads.py) |
| Traffic calibration | `calibrate` in [scripts/build_simulation.py](scripts/build_simulation.py) |
| Which forecast the simulator uses at a given time | `World.expected_demand` in [simulation/world.py](src/taxi_demand/simulation/world.py) |
| Dispatching / repositioning rules | `Simulation._dispatch`, `Simulation._reposition` in [simulation/engine.py](src/taxi_demand/simulation/engine.py) |
| Simulator API | [app/backend/simulation.py](app/backend/simulation.py) |
| Signal texts and taxi colours on the page | `signalText` in [Simulation.jsx](app/frontend/src/pages/Simulation.jsx), `TAXI_STATES` in [SimMap.jsx](app/frontend/src/components/SimMap.jsx) |
| The old notebook (for comparison) | [legacy/notebooks/](legacy/notebooks/) |

## 18. Artifact map

| File | Produced by | Used by |
|---|---|---|
| `data/interim/trips_clean.parquet` | prepare_data.py | run_analysis.py |
| `data/processed/demand.npz`, `grid.json` | prepare_data.py | everything downstream |
| `data/processed/cleaning_report.json` | prepare_data.py | export_for_app.py, thesis ch. 3 |
| `artifacts/analysis/*` (incl. `cell_clusters.json`, `summary.json`) | run_analysis.py | tabular features (cluster id), export_for_app.py, notebooks |
| `artifacts/figures/eda/*.png` | run_analysis.py | thesis ch. 3 |
| `artifacts/models/xgb/xgb_h{1..4}.json` | train.py xgb | hybrid, predictor |
| `artifacts/models/{cnn_lstm,lstm}.pt` | train.py cnn_lstm / lstm | predictor |
| `artifacts/models/hybrid/*` | train.py hybrid | predictor |
| `artifacts/predictions/{model}_{split}.npz` | train.py | train_hybrid (val/test), evaluate.py, export_for_app.py |
| `artifacts/metrics/{cnn_lstm,lstm,xgb}_history.json`, `xgb_feature_importance.csv` | train.py | evaluate.py, app |
| `artifacts/metrics/comparison_*.csv` | evaluate.py | README, notebook 03, export_for_app.py, thesis ch. 4 |
| `artifacts/metrics/optimizer_comparison.csv` | compare_optimizers.py | notebook 03, app |
| `artifacts/figures/results/*.png` | evaluate.py | notebook 03, thesis ch. 4 |
| `artifacts/app/*` | export_for_app.py | backend |
| `data/raw/osm/roads_manhattan.json` | build_simulation.py (download, once) | build_simulation.py |
| `artifacts/app/simulation/*` (roads, trips, congestion, staging) | build_simulation.py | simulator (backend, run_simulation.py, tests) |
| `artifacts/metrics/simulation_{daily,policies,paired}.csv` | run_simulation.py | Mô phỏng page (policies), README, thesis ch. 4–5 |

## 19. Command cheat sheet

```powershell
# full pipeline (from the project root)
.\.venv\Scripts\python.exe scripts\prepare_data.py           # ~10 s
.\.venv\Scripts\python.exe scripts\run_analysis.py           # ~1 min
.\.venv\Scripts\python.exe scripts\train.py all              # ~20-30 min on CPU (or: baselines xgb lstm cnn_lstm hybrid)
.\.venv\Scripts\python.exe scripts\evaluate.py               # ~1 min, prints the tables
.\.venv\Scripts\python.exe scripts\compare_optimizers.py 20  # optional, ~25 min
.\.venv\Scripts\python.exe scripts\export_for_app.py         # data for the web app
.\.venv\Scripts\python.exe scripts\build_simulation.py       # ~1.5 min, simulator inputs (downloads roads once)
.\.venv\Scripts\python.exe scripts\run_simulation.py         # ~18 min, 14-day policy experiment (--days, --fleets, --workers)
.\.venv\Scripts\python.exe -m pytest -q                      # 25 tests

# web app
.\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --port 8000   # http://127.0.0.1:8000 (+ /docs)
cd app\frontend; npm run dev                                             # dev UI on http://localhost:5173
cd app\frontend; npm run build                                           # rebuild the UI served on :8000
postman collection run app/backend/postman_collection.json               # API checks (backend running)

# re-run notebooks after retraining
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\03_results_analysis.ipynb
```

`train.py` order matters: `hybrid` needs the `xgb` and `cnn_lstm` predictions, so retrain the hybrid after retraining either base model. After any retraining, run `evaluate.py` and `export_for_app.py` again, then `build_simulation.py` (it checks that the active cells still match) and `run_simulation.py`, and restart the backend.

---

# Part C — Writing and defending the thesis

## 20. Mapping to thesis chapters

| Chapter | Content | Source in the project |
|---|---|---|
| Ch.1 Tổng quan | Problem, motivation, related work | This report §1, RESTRUCTURE_PLAN §1 |
| Ch.2 Cơ sở lý thuyết | XGBoost, CNN, LSTM, CNN-LSTM, stacking/hybrid, Poisson regression, metrics, DM test | `models/*`, `metrics.py`, `evaluate.py` (formulas match the code) |
| Ch.3 Dữ liệu & phân tích | Dataset, cleaning table, grid, tensor, EDA, hotspots | §5–6, `cleaning_report.json`, notebooks 01–02, `figures/eda` |
| Ch.4 Mô hình & thực nghiệm | Setup (§7), features, architectures, training, trials, results, ablation, significance, discussion; **application: does a better forecast give better service?** | §7–10, §12.7, notebook 03, `artifacts/metrics`, `figures/results` |
| Ch.5 Xây dựng phần mềm | Requirements, architecture, API, UI, simulator, demo, testing | §11–13, `app/`, Swagger `/docs`, Postman collection, screenshots of the 6 pages |
| Kết luận | Results, limits, future work | §10.3, §12.7, §21 |

## 21. Limitations

Say these yourself before the committee does:
- **Data:** a ~1% sample of NYC trips, only 6 months, only Manhattan. Airports are outside the grid. No weather or event data (except the hand-flagged blizzard).
- **Single seed:** each model was trained once (seed 42), so there is no ± spread. The DM test covers sampling noise in June, not seed-to-seed variation.
- **Deep models not tuned:** standard hyper-parameters set once. The CNN-LSTM might do better after a search.
- **Base models not refit on May:** June forecasts come from models trained on Jan–Apr. That's honest, but slightly pessimistic.
- **Simple intervals:** the 80% interval is one width per horizon from validation errors, not per cell. For H2 it may be slightly too narrow, since H2 was fit on May.
- **"Live" forecast is a replay** of June 2016 data, not a real-time feed.
- **CPU-only training:** the GPU driver is too old for the installed PyTorch build.
- **Simulator:** today's road map, traffic by hour only (≈ 23% error per trip), a fleet scaled to the 1% sample, and a "none" baseline in which taxis do not look for customers on their own. The full list is in §12.9.

## 22. Likely committee questions

**Why a 10×10 grid and 30-minute slots?**
On a 1% sample, 15-minute bins average only ~2 trips per cell: mostly noise. 30 minutes gives ~4. The 10×10 box covers 93.7% of pickups with cells of about 1.3 × 0.8 km, a realistic dispatch area.

**Why only 36 cells?**
The other 64 are water or near-empty (mean < 1 pickup per slot). The 36 hold 95.6% of in-grid pickups. Scoring empty cells would make every model look better than it is.

**Is MAE 1.49 good?**
Compare it with two things. The historical average scores 1.558, and the Poisson noise floor (≈ 1.419) is the best any model could do. H2 closes 48% of that gap.

**Why is the plain LSTM better than the CNN-LSTM?**
These are hypotheses: the grid is small (10×10, pooled to 5×5) and sparse. The flattened LSTM already sees every cell. Periodic inputs carry most of the signal. A finer grid on the full dataset would test whether the CNN helps at scale. Present it as an ablation result.

**Why does XGBoost barely beat the historical average?**
Its strongest feature is the historical average. Demand is so periodic that, at this noise level, few extra signals remain. It is valuable in H2, where it models the CNN-LSTM's errors using context.

**How do you prevent data leakage?**
Chronological split, train-only statistics, features only up to the origin, hybrids fit on out-of-sample predictions, test never used for choices. A unit test checks the features (§7.3).

**Why the Poisson loss / objective?**
Targets are non-negative counts whose variance grows with the mean. Poisson matches that, and in the XGBoost grid it beat squared error in every setting (§9.3).

**Is H2 really better, or is it luck?**
The Diebold–Mariano test gives p < 10⁻⁶ against every other model, using a one-day HAC window to account for autocorrelation.

**What was wrong with the old code?**
Time-zone shift, scaled metrics, imputed test targets, a CNN on meaningless zone ids, in-sample hybrid residuals (§4).

**How does the software use the model?**
FastAPI loads the trained models once. The React UI calls the REST API. The Forecast page runs the model for a chosen time and ranks the cells that will need the most taxis. A test checks that the app's forecasts equal the evaluated ones (§11–13).

**Why build a simulator?**
MAE says how close a forecast is, not whether it is useful. The simulator measures the effect on service: repositioning vacant taxis by forecast serves +8.9 points more customers and cuts the wait by ≈ 53 s (95% CIs exclude zero, 14 paired days).

**If H2 is the best forecaster, why does it not serve more customers than the historical average?**
Repositioning only uses each cell's share of demand over the next 30 minutes, and that share is dominated by the regular pattern all models capture. Decisions are whole taxis, so small errors rarely change a move. Even the real future demand (oracle) adds only 0.5 points. H2 does save ≈ 1.5% of empty km. The conclusion: forecast accuracy pays off in the forecasts themselves; for this repositioning rule a simple forecast is enough (§12.7).

**Are the simulated numbers realistic?**
The traffic factors are fitted on Jan–Apr trips and checked on June (median error 22.6% per trip). Absolute waits are longer than in reality because both the customers and the fleet are a 1% sample. The comparison between policies is fair because every policy sees the same customers and starting positions (§12.6).

**How do taxis find their way?**
Dijkstra on a directed OpenStreetMap graph (one-way streets respected), with free-flow times multiplied by the hourly congestion factor. Customers and taxis are matched every 10 s with the Hungarian algorithm (§12.2–12.4).

## 23. Open items

- [x] **Merge into `main`:** done in Phase 8; `main` now follows `nguyen` after every change.
- [ ] Optional: **smarter repositioning** (e.g. weighting the gap by the forecast's uncertainty, or letting idle taxis cruise) to test whether a better forecast can matter more.
- [ ] **Delete `legacy/`** once you no longer need the old notebook for reference (planned in RESTRUCTURE_PLAN Phase 7).
- [ ] Optional: **seed study** (3–5 seeds per deep model) to report mean ± std (≈ 1–3 h on CPU).
- [ ] Optional: **small CNN-LSTM search on May** (learning rate, batch size, look-back).
- [ ] Optional: **sensitivity run** with 60-min slots or an 8×8 grid.
- [ ] Optional: **update the NVIDIA driver** to train on the GPU (much faster retraining).
- [ ] Take **screenshots of the 6 app pages** for chapter 5 (`npm run build`, start the backend, open each tab), including the simulator with a customer you added.

## Glossary

| Term | Meaning here |
|---|---|
| Slot | A 30-minute time interval. 48 per day |
| Cell | One square of the 10×10 grid. Id = row × 10 + col |
| Active cell | A cell with mean ≥ 1 pickup per slot on train (36 cells) |
| Forecast origin | The last observed slot t, from which t+1..t+4 are predicted |
| Horizon (h) | How many slots ahead: h=1 → 30 min, … h=4 → 120 min |
| Out-of-sample | Predictions on data the model was not trained on |
| Ablation | Removing one component (here the CNN) to measure its contribution |
| Early stopping | Stop training when the validation score stops improving; keep the best version |
| Poisson NLL | Loss for count data: penalizes predicted rate λ given observed count y as λ − y·log λ |
| Noise floor | The lowest MAE achievable because counts are random (≈ 1.419 here) |
| WAPE | Total absolute error divided by total demand |
| Residual | Actual − predicted. H2 learns to predict the CNN-LSTM's residual |
| Diebold–Mariano test | Statistical test of whether two forecasts have equal expected loss |
| Dispatching | Assigning a vacant taxi to a waiting customer (here: Hungarian matching every 10 s) |
| Repositioning | Sending vacant taxis, before customers call, to cells where the forecast exceeds the taxi supply |
| Staging point | A road node in a cell, taken from past pickups, where a repositioned taxi waits |
| Service rate | Customers served ÷ (served + those who gave up) |
| Oracle | A pseudo-model that knows the real future demand; an upper bound for repositioning |
| Congestion factor | Real travel time ÷ free-flow travel time, by hour and day type |
