# Restructure Plan — DATN Taxi Demand Prediction

**Thesis title:** ỨNG DỤNG THUẬT TOÁN XGBOOST VÀ CNN-LSTM ĐỂ PHÂN TÍCH DỮ LIỆU GIAO THÔNG VÀ DỰ BÁO NHU CẦU TAXI THEO KHÔNG GIAN - THỜI GIAN

**Goal of the restructure:** turn the current Colab notebooks, which mix taxi routing and demand forecasting, into one clean, reproducible project that:

1. **Analyzes** NYC taxi traffic data (EDA: temporal patterns, spatial hotspots).
2. **Forecasts** taxi demand per spatial cell per time slot with **XGBoost**, **CNN-LSTM**, and a **CNN-LSTM + XGBoost hybrid**, compared against simple baselines on the same test set and in real trip counts.
3. Ships a **web application** that shows the data analysis, the forecasts, and the model comparison (requested by the supervisor).

Anything that does not serve these three goals (VRP/routing, depots, fleet sizing, local search, trip-duration regression, DCRNN/GCN) is removed or archived.

---

## 1. What the current code does (audit)

| Part | Location | Thesis relevance |
|---|---|---|
| Data cleaning (Haversine distance, speed, NYC bounding box, quantile trimming) | `PHASE_1…ipynb` cells 9–14 | **Keep**: port to `src/` |
| KMeans zone clustering with a grid search (K = 20/25/30) | `PHASE_1…ipynb` cells 17–26 | **Keep, change role**: becomes hotspot *analysis*, no longer the forecasting unit |
| 15-min binning, zone×time matrix, weekly-median imputation, EWMA smoothing | cells 27–40, 62–63 | **Rewrite**: see the issues below |
| Depot placement, fleet sizing, per-day distance matrices, dynamic routing | cells 43–61, `Code/MLP_PyTorch_Implementation_V0.ipynb` cells 26–80, `Pha 01/` | **Remove**: routing problem, out of scope |
| "CNN-LSTM" (Conv3D) / ConvLSTM / Multi-output LSTM | cells 64–72 | **Redesign** the CNN-LSTM; keep the LSTM as an ablation baseline |
| XGBoost (quantile, one booster per zone×step) | cells 73–75 | **Rewrite** as a global model with lag/spatial features |
| Hybrid residual (LSTM base + XGBoost residual) | cells 76–78 | **Keep the idea, fix the protocol** |
| DCRNN / GCN, zone adjacency | cells 79–99 | **Remove** (mention as future work) |
| Trip-duration MLP (Kaggle competition task) | `MLP_PyTorch.ipynb`, `Code/MLP_…V0.ipynb` | **Remove**: a different problem |
| Tkinter visualizer, Excel export, KMeans on 1,000 rows | root `*.py` | **Remove**: superseded |
| CatBoost / LightGBM / RandomForest baselines | `BASELINES/` (results only, no code) | Drop (optional extra) |

### 1.1 Problems that must be fixed (they affect the validity of the thesis results)

| # | Problem in the old code | Consequence | Fix in the new code |
|---|---|---|---|
| P1 | **Timezone bug**: `pickup_datetime` is already NYC local time (checked: fewest trips at 04–05h, peak at 18–19h), but the code reads it as UTC and converts it to `America/New_York` | Every timestamp shifts by 4–5 hours, so hour-of-day, rush-hour and night features are misaligned | Treat timestamps as naive local time and never convert them |
| P2 | Metrics are computed in **standardized (scaled) units** | Results can't be compared or interpreted; the CNN model reports MAPE = 327.9% while the others report 15–26% | Inverse-transform first, then report metrics in **trip counts** |
| P3 | Test targets were **imputed** (zeros replaced by weekly medians) and **EWMA-smoothed**, and the imputer was fit on Feb–Jun *including the test period* | The models are evaluated against a modified series instead of real demand, and test information leaks into training | Zeros are real demand: no imputation of targets. Smoothing is at most an *input feature*. Everything is fit on train only |
| P4 | The "CNN" convolves a **5×5 grid of KMeans zone IDs** (zone k is placed at cell `divmod(k,5)`) | Neighboring grid cells are not neighboring regions, so the convolution learns nothing spatial | Use a **regular geographic grid**, where neighboring cells are neighbors on the map |
| P5 | `MultiZoneConvLSTM2D` applies Conv3D to demand and runs the LSTM **only over calendar features** | It is not a CNN→LSTM architecture | A proper CNN-LSTM: a CNN per time step, then an LSTM over the sequence |
| P6 | XGBoost uses **only demand at t−1** (no lags, rolling or spatial features), trains 3×4×20 = 240 boosters, and has no early stopping despite the function name | A weak and unfair XGBoost | One global XGBoost model per horizon with rich features and real early stopping |
| P7 | The hybrid's residual XGBoost is trained on **in-sample** base predictions; the CNN checkpoint `best_multizonelstm_model.pth` is loaded into a different class (`IntegratedConvLSTM`) | Residuals are biased on train, so the hybrid result can't be trusted | Train the residual model on **out-of-sample** predictions (see §5.5) |
| P8 | Calendar features are defined three different ways (business hour 7–19 vs 9–17, etc.), and the XGBoost preprocessor's holiday set is empty | Models see inconsistent features, and XGBoost never sees a holiday | One `features.py` used by every model |
| P9 | January is used only to fit KMeans and then dropped | One sixth of the data is unused | Use all six months with a chronological split |
| P10 | 15-min bins on a ~1% sample (≈ 8,000 trips/day): about 3–4 trips per zone per bin | Targets are dominated by noise | 30-min bins (see §3) |
| P11 | Hard-coded Colab/Drive paths; preprocessor, trainer and metrics copied 3–4 times; global notebook state | Not reproducible or maintainable | A Python package with one config file and CLI scripts |

---

## 2. Target project structure

```
DATN-taxi-prediction/
├── README.md                    # how to install, run the pipeline, start the app
├── RESTRUCTURE_PLAN.md          # this file
├── requirements.txt             # pandas, pyarrow, numpy, scikit-learn, xgboost, torch, holidays, fastapi, ...
├── configs/
│   └── config.yaml              # bbox, grid size, bin size, split dates, model hyper-params, seeds
├── data/                        # git-ignored except for .gitkeep
│   ├── raw/NYC.csv              # Kaggle: yasserh/nyc-taxi-trip-duration (1,458,644 trips, 2016-01-01 → 2016-06-30)
│   ├── interim/trips_clean.parquet
│   └── processed/
│       ├── demand.npz           # tensor (T, C=2, H, W): pickups + dropoffs per slot per cell, plus timestamps
│       ├── grid.json            # cell id → row, col, bounds, centroid, active flag
│       └── features_xgb.parquet # long-format table for XGBoost
├── notebooks/                   # analysis/reporting only: they import from src, no logic lives here
│   ├── 01_eda.ipynb
│   ├── 02_spatial_hotspots.ipynb
│   └── 03_results_analysis.ipynb
├── src/taxi_demand/
│   ├── config.py                # loads config.yaml into a dataclass
│   ├── data/
│   │   ├── load.py              # read raw CSV with dtypes, parse datetimes (no tz conversion)
│   │   ├── clean.py             # port of clean_data_haversine (+ cleaning report)
│   │   ├── grid.py              # lat/lon → (row, col) cell; active-cell selection
│   │   ├── aggregate.py         # trips → demand tensor (pickups, dropoffs) per 30-min slot
│   │   └── split.py             # chronological train/val/test by date
│   ├── features/
│   │   ├── calendar.py          # ONE definition of hour/dow/holiday/rush/weekend features
│   │   ├── tabular.py           # lag, rolling, spatial-neighbor features for XGBoost
│   │   └── sequences.py         # sliding windows + torch Dataset for CNN-LSTM/LSTM
│   ├── analysis/
│   │   ├── eda.py               # aggregations used by notebooks + app (hour×weekday, daily series, ...)
│   │   └── clustering.py        # KMeans hotspot analysis (port of run_kmeans_grid)
│   ├── models/
│   │   ├── baselines.py         # Naive, Seasonal-naive (t−1 day / t−1 week), Historical Average
│   │   ├── xgb.py               # global XGBoost, direct multi-horizon
│   │   ├── cnn_lstm.py          # CNN-LSTM (main deep model)
│   │   ├── lstm.py              # LSTM without CNN (ablation: what does the CNN add?)
│   │   └── hybrid.py            # weighted ensemble + residual stacking
│   ├── training/
│   │   ├── trainer.py           # ONE PyTorch trainer (early stopping, checkpoints, history)
│   │   └── run.py               # train any model by name from config
│   ├── evaluation/
│   │   ├── metrics.py           # MAE, RMSE, WAPE, masked MAPE, R² in real units
│   │   ├── evaluate.py          # per horizon / cell / hour / weekday tables
│   │   └── plots.py             # port of plot_dual_panel_forecast_paper_clean, maps, etc.
│   └── inference/
│       └── predictor.py         # load artifacts → forecast from any timestamp (used by the app)
├── scripts/                     # thin CLI entry points
│   ├── prepare_data.py          # raw → clean → grid → tensor → features
│   ├── train.py                 # --model {baselines,xgb,lstm,cnn_lstm,hybrid}
│   ├── evaluate.py              # writes artifacts/metrics/*.csv and figures
│   └── export_for_app.py        # precompute predictions/EDA JSON for the web app
├── artifacts/                   # git-ignored outputs
│   ├── models/                  # xgb_h{1..4}.json, cnn_lstm.pt, lstm.pt, hybrid_*.json, scalers
│   ├── predictions/             # test predictions per model (parquet)
│   ├── metrics/                 # comparison tables (CSV) → thesis tables
│   └── figures/                 # PNG/PDF → thesis figures
├── app/
│   ├── backend/                 # FastAPI (REST API, serves predictions + live inference)
│   └── frontend/                # React + Vite + Leaflet + Recharts
├── tests/                       # pytest: grid mapping, aggregation sums, no split leakage, metrics
└── legacy/                      # old notebook + old results for reference, delete once ported
```

Principles: notebooks contain no logic; one config drives everything; every number in the thesis comes from `artifacts/metrics/` produced by `scripts/evaluate.py`; fixed random seeds.

---

## 3. Spatio-temporal setup (decided from the data)

Measured on `NYC.csv` (after a basic bounding-box and duration filter, 1,451,327 trips):

- Trips per month are stable at 228k–255k (≈ 8,000/day). This is a **~1% sample** of NYC taxi trips, so demand per cell is low.
- The bbox **lat 40.70–40.82, lon −74.02 to −73.93** (Manhattan + nearby Brooklyn/Queens) contains **92.9% of trips**.
- Sparsity for that bbox (mean trips per active cell per bin, over the cells holding 90% of trips):

| Grid | Cell size | 15 min | **30 min** | 60 min |
|---|---|---|---|---|
| 8×8 | 1.7 × 0.9 km | 3.7 | 7.3 | 14.7 |
| **10×10** | 1.3 × 0.8 km | 2.3 | **4.7** | 9.4 |
| 16×16 | 0.8 × 0.5 km | 1.1 | 2.2 | 4.3 |

**Default (in `config.yaml`):**

| Setting | Value | Reason |
|---|---|---|
| Spatial unit | Regular **10×10** grid over the bbox above | Keeps the CNN spatially meaningful (fixes P4); fine enough to show spatial patterns |
| Time slot | **30 minutes** (48 slots/day, T = 8,736) | 15 min is too sparse (P10); 30 min is common in the literature |
| Input channels | pickups, dropoffs | Dropoffs (taxi inflow) help predict future pickups |
| Look-back | 12 slots (6 h) + same slot 1 day and 1 week earlier | Captures short-term trend and daily/weekly periodicity |
| Horizon | 1–4 slots (30 min → 2 h ahead), direct strategy | Useful operational range |
| Active cells | Cells with mean ≥ 1 pickup/slot on **train** | Evaluate where demand exists; mask water/empty cells |
| Split | Train **2016-01-01 → 04-30**, Val **05-01 → 05-31**, Test **06-01 → 06-30** | Chronological, uses all data (P9) |
| Special days | US holidays + the Jan 23–24 blizzard (1,648 and 3,383 trips/day) flagged as features | They are real outliers; the thesis can discuss them |

Airports (JFK/LGA, ≈ 7% of trips) fall outside the grid. They are analyzed in the EDA and listed as a limitation. Sensitivity runs (8×8, 60 min) are optional and would make a good extra experiment section.

---

## 4. Data pipeline (`scripts/prepare_data.py`)

1. **load.py**: read `data/raw/NYC.csv` with explicit dtypes; parse `pickup_datetime`/`dropoff_datetime` as naive local time (P1). Drop `id`, `vendor_id` and `store_and_fwd_flag` for modeling but keep them for EDA.
2. **clean.py** (port of `clean_data_haversine`, same rules, plus a report):
   - zero/invalid GPS, NYC bbox 40.5–41.0 / −74.3 to −73.7
   - trip duration 30 s – 2 h and ≤ p99.5
   - Haversine distance > 10 m and ≤ p99.5
   - passenger count 1–6
   - speed 1–160 km/h and ≤ p99.5
   - outputs: `trips_clean.parquet` and `cleaning_report.json` (rows removed per rule, for a thesis table)
3. **grid.py**: map pickups and dropoffs to `(row, col)`; trips outside the grid get cell = −1, are excluded from the tensor, and are counted in the report.
4. **aggregate.py**: count pickups and dropoffs per (30-min slot, cell), producing a dense tensor `(T, 2, 10, 10)` with real zeros. Check that the tensor sum equals the number of trips inside the grid.
5. **split.py**: split by date; save slot indices per split.
6. **features**: build the XGBoost long table and keep the tensor for the deep models. Scalers (e.g. `log1p` + MinMax/Standard) are **fit on train only** and saved to `artifacts/models/`.

---

## 5. Models

All models predict the same target, **pickups per cell for slots t+1…t+4**, on the same test slots, scored by the same `metrics.py` in real trip counts.

### 5.1 Baselines (`models/baselines.py`)
- **Naive**: ŷ(t+h) = y(t)
- **Seasonal naive**: ŷ(t+h) = y(t+h − 336) (same slot last week)
- **Historical Average**: mean of the same (weekday, slot, cell) on train

These show how much the ML models actually add.

### 5.2 XGBoost (`models/xgb.py`) — main model #1
- **One global model per horizon h** (4 models) over the long table: one row = (slot t, cell). This replaces the 240 per-zone boosters (P6).
- Features:
  - **Temporal lags** of the cell: y(t), y(t−1) … y(t−5), y(t−47) (yesterday), y(t−335) (last week)
  - **Rolling**: mean/std over the last 3 h and 24 h
  - **Spatial**: mean of the 3×3 neighbors at t and t−1; dropoff (inflow) lags of the cell
  - **Cell context**: row, col, centroid lat/lon, train mean of the cell, KMeans hotspot cluster id (links the analysis to the model)
  - **Calendar of the target slot**: hour, slot, day of week, weekend, holiday/special day, sin/cos encodings
- `objective`: `reg:squarederror` (also try `count:poisson`/`reg:tweedie`); `early_stopping_rounds` on val; small hyper-parameter search (grid or Optuna) on val.
- Analysis outputs: feature importance (gain) and SHAP summary. These give the "phân tích" (analysis) part of the thesis a data-driven answer to *what drives taxi demand*.
- Optional: quantile models (α = 0.1/0.9) for prediction intervals shown in the app.

### 5.3 CNN-LSTM (`models/cnn_lstm.py`) — main model #2
```
input  X_seq: (B, L=12, C=2, 10, 10)   + X_ext: calendar/holiday features of target slots (B, 4, F)
CNN encoder (shared across time steps, TimeDistributed):
   Conv2d(2→32, 3×3) → BN → ReLU → Conv2d(32→64, 3×3) → BN → ReLU → MaxPool(2) → Flatten → Linear(→256)
LSTM over the 12 encoded steps: LSTM(256→128, 2 layers, dropout 0.2)
Fusion: concat(last hidden, MLP(X_ext)) → FC → reshape (B, 4, 10, 10) → Softplus (non-negative)
loss: MSE on scaled targets, masked to active cells
```
- Periodic context (same slot 1 day / 1 week earlier) is added as extra input channels or extra sequence steps.
- Adam/AdamW, LR scheduler, early stopping on val, gradient clipping. Small enough to train on the local **RTX 3050 (4 GB)**.
- The **optimizer comparison** (Adam / AdamW / RAdam / SGD-momentum) from the old work can be kept as a small experiment.
- Ablations for the thesis: **LSTM-only** (`models/lstm.py`, no CNN), which shows the value of spatial convolution; optional ConvLSTM variant.

### 5.4 Why both models
XGBoost is strong on hand-crafted tabular features and is interpretable. CNN-LSTM learns spatial patterns (CNN) and temporal patterns (LSTM) directly from the demand grid. The thesis compares them and then combines them.

### 5.5 Hybrid CNN-LSTM + XGBoost (`models/hybrid.py`) — proposed model
Two variants, both trained only on **out-of-sample** CNN-LSTM predictions (fixes P7):
- **H1: Weighted ensemble**: ŷ = w·ŷ_CNN-LSTM + (1−w)·ŷ_XGB, with w per horizon tuned on val.
- **H2: Residual stacking** (main proposal): an XGBoost model learns r = y − ŷ_CNN-LSTM from [XGB features + ŷ_CNN-LSTM]; final ŷ = ŷ_CNN-LSTM + r̂.
  - Protocol: CNN-LSTM is trained on Train (Jan–Apr) with early stopping on Val. Its Val predictions (May) train the residual XGBoost, which early-stops on the last week of May. Everything is scored once on Test (June).
  - Stronger option if time allows: out-of-fold CNN-LSTM predictions on Train (blocked monthly folds), giving the residual model more data.

---

## 6. Evaluation (`src/taxi_demand/evaluation/`)

- Metrics in **trip counts** (P2): **MAE, RMSE, WAPE** (= Σ|y−ŷ| / Σy, robust to zeros), **MAPE only where y ≥ 5** (state the threshold), R².
- Breakdowns: per horizon (30/60/90/120 min), per cell (error map), by hour of day, weekday vs weekend, peak vs off-peak, holidays.
- Cost: training time and inference latency per model (also relevant for the software chapter).
- Significance test: Diebold–Mariano for every pair of main models (`comparison_dm_test.csv`; Newey–West variance, 1-day window). Done: H2 beats every model (p < 1e-6); XGBoost vs historical average is not significant (p = 0.16); LSTM beats CNN-LSTM (p = 0.0001).
- Outputs:
  - `artifacts/metrics/comparison_overall.csv` (main thesis table)
  - `comparison_by_horizon.csv`, `per_cell.csv`
  - figures: actual vs predicted for top cells, error maps, learning curves, feature importance

Main table (test = June 2016, filled by the pipeline; Poisson noise floor ≈ 1.419):

| Model | MAE | RMSE | WAPE | MAPE (y≥5) | Train time |
|---|---|---|---|---|---|
| Naive / Seasonal naive (day) / (week) | 2.212 / 2.185 / 2.041 | 3.185 / 3.189 / 2.954 | 56.6 / 55.9 / 52.2% | 43.0 / 41.9 / 40.1% | – |
| Historical average | 1.558 | 2.194 | 39.8% | 29.4% | – |
| LSTM (ablation) | 1.507 | 2.122 | 38.5% | 28.2% | 114 s |
| XGBoost | 1.554 | 2.183 | 39.7% | 29.1% | 129 s |
| CNN-LSTM | 1.516 | 2.131 | 38.8% | 28.2% | 669 s |
| Hybrid H1 (ensemble) | 1.513 | 2.125 | 38.7% | 28.2% | 808 s |
| **Hybrid H2 (residual)** | **1.491** | **2.100** | **38.1%** | **27.8%** | 808 s |

---

## 7. Web application (requested by the supervisor)

### 7.1 Recommended stack
- **Backend: FastAPI** (Python) loads the saved models and scalers through `inference/predictor.py`, serves precomputed test predictions, and runs live inference.
- **Frontend: React + Vite**, with **Leaflet** (grid map over NYC) and **Recharts** (time series, bar charts).
- This gives a clear client–server architecture with a REST API for the "software" chapter (use-case diagram, architecture diagram, API spec). The API can be tested with a Postman collection run by the Postman CLI.
- *Fallback if time is short*: **Streamlit** (pure Python, one process, ~1–2 days of work, but a less "software-engineered" look). Decide this with the supervisor.

### 7.2 Pages / features
1. **Overview (Tổng quan)**: dataset KPIs (trips, period, cleaning report), pipeline diagram, best-model summary.
2. **Data analysis (Phân tích dữ liệu)**: demand by hour, weekday, hour×weekday heatmap, daily series with holidays and blizzard marked, trip distance/duration/speed distributions, **KMeans hotspot map**.
3. **Spatio-temporal demand map (Bản đồ nhu cầu)**: 10×10 grid on the NYC map colored by demand. Choose a timestamp in June 2016 with a time slider/playback, a model, and a horizon. Toggle actual / predicted / error.
4. **Cell detail**: click a cell to see actual vs predicted lines for every model (with prediction interval if available) and that cell's metrics.
5. **Model comparison (So sánh mô hình)**: the main metrics table, metrics by horizon, by hour, per-cell error heatmap, XGBoost feature importance.
6. **Forecast demo (Dự báo)**: pick a "current time" in the test period and run live inference for the next 30–120 min with the chosen model. The map and a ranked list of "top-N high-demand cells" update, which shows the practical use (where to send taxis).

### 7.3 API sketch
| Method | Endpoint | Returns |
|---|---|---|
| GET | `/api/meta` | grid geometry (GeoJSON), time range, models, horizons |
| GET | `/api/eda/{chart}` | precomputed EDA aggregates (JSON) |
| GET | `/api/metrics?group=overall\|horizon\|cell\|hour` | comparison tables |
| GET | `/api/demand?ts=…&model=…&h=…` | per-cell actual, predicted and error at one slot |
| GET | `/api/cells/{id}/series?start=…&end=…&models=…` | time series for the cell-detail chart |
| POST | `/api/forecast` `{ts, model, horizon}` | live inference result (+ latency) |

`scripts/export_for_app.py` precomputes EDA JSON and test predictions, so the app starts fast and does not need the raw CSV.

---

## 8. Execution phases and checklist

Each phase ends with a checkpoint that produces something you can show the supervisor.

### Phase 0: Cleanup and setup
- [x] Remove off-topic files/folders; archive old notebook and results in `legacy/` (done together with this plan, see §9)
- [x] Move `NYC.csv` → `data/raw/NYC.csv`
- [x] `git init`, `.gitignore` (data/, artifacts/, legacy/results/, .venv/, node_modules/), pushed to `main`
- [x] virtual env, `requirements.txt`
- [x] Create the package skeleton from §2 and `configs/config.yaml`

### Phase 1: Data pipeline
- [x] `load.py`, `clean.py` (fix P1), cleaning report
- [x] `grid.py`, `aggregate.py`, `split.py`
- [x] tests: tensor sum = trips in grid; splits do not overlap; hour profile has its minimum at 04–05h
- Result: 1,420,396 clean trips (2.6% removed); 93.7% of pickups inside the grid; 36/100 active cells hold 95.6% of grid pickups
- ✅ Checkpoint: `python scripts/prepare_data.py` produces `data/processed/*`

### Phase 2: Data analysis (EDA + hotspots)
- [x] `analysis/eda.py`, `notebooks/01_eda.ipynb`: temporal patterns, anomalies, distributions, cleaning before/after
- [x] `analysis/clustering.py`, `notebooks/02_spatial_hotspots.ipynb`: KMeans hotspots (port of the grid search with silhouette and Davies–Bouldin)
- Run: `python scripts/run_analysis.py` → `artifacts/analysis/*.csv|json`, `artifacts/figures/eda/*.png`. Chosen K = 16 (best silhouette 0.413 with centres ≥ 1 km apart)
- ✅ Checkpoint: figures for the thesis data chapter

### Phase 3: Baselines + XGBoost
- [x] `metrics.py`, `evaluate.py` first, so every model is scored the same way
- [x] baselines, then `features/tabular.py` + `models/xgb.py` with early stopping, then feature importance (gain)
- Finding: Poisson noise floor ≈ 1.48 MAE (mean ≈ 4 trips/cell/slot). Historical average 1.558 → tuned XGBoost (Poisson objective) 1.554 on test; most of the remaining error is irreducible count noise
- ✅ Checkpoint: first rows of the comparison table

### Phase 4: CNN-LSTM (+ LSTM ablation)
- [x] `features/sequences.py`, `training/trainer.py`, `models/cnn_lstm.py`, `models/lstm.py`
- [x] optimizer comparison script (`scripts/compare_optimizers.py`): AdamW 1.535 · Adam 1.538 · RAdam 1.548 · SGD-m 1.681 val MAE (20-epoch budget)
- ✅ Checkpoint: CNN-LSTM vs XGBoost vs baselines on test (CNN-LSTM test MAE 1.516 vs XGBoost 1.554)
- Note: trained on CPU (~1 min/epoch) because the NVIDIA driver only supports CUDA 11.2; updating the driver enables the GPU build

### Phase 5: Hybrid
- [x] H1 weighted ensemble, H2 residual stacking with the out-of-sample protocol
- Result: H2 (residual objective = absolute error, chosen on the May hold-out week) test MAE 1.491 / RMSE 2.100 — best model; H1 1.513
- ✅ Checkpoint: complete comparison table + breakdowns + figures

### Phase 6: Web application
- [x] `inference/predictor.py`, `scripts/export_for_app.py`
- [x] FastAPI backend (+ Postman collection), React frontend pages 1–6
- Result: 5 tabs (cell detail opens from the map page); live inference warm latency ≈ 12 ms (CNN-LSTM), 70 ms (XGBoost), 170 ms (H2) on CPU; API tests + Postman collection pass
- ✅ Checkpoint: demo-ready app (`uvicorn` + `npm run dev`), screenshots for the thesis

### Phase 7: Finalize
- [x] README (install, run pipeline, run app, results), notebook `03_results_analysis`
- [x] Reproducibility check from a fresh clone: data tensor, grid, KMeans clusters bit-identical; baselines and XGBoost reproduce the same test metrics
- [ ] Delete `legacy/` once everything has been ported and reproduced (left to the author)

---

## 9. Cleanup performed with this plan

**Deleted (off-topic, duplicated, or regenerated by the new pipeline):**
- `train.csv` (byte-identical to `NYC.csv`), `test.csv`, `sample_submission.csv` (Kaggle trip-duration competition files)
- `train_clean.csv`, `train_clean_no_vendor.csv` (regenerated by `prepare_data.py`)
- `daily_zone_requests_feb_may.csv`, `slot_15mins_zone_requests_feb_may.csv` (old KMeans-zone aggregates)
- Routing/fleet data: `fleet_by_day_by_depot.csv`, `june_depot_info.csv`, `may_depot_info.csv`, `RL_DataSet_Test 01.xlsx`
- DCRNN/GCN inputs: `zone_adjacency.csv`, `zone_distance_matrix.csv`
- Folders: `data_for_dynamic_routing_ver2/`, `depots_from_zones/`, `distance_matrices/`, `dynamic_routing_results/`, `dynamic_v2_outputs/`, `last_10_days_requests/`, `last_month_daily/`, `prev_month_daily/`, `Pha 01/`
- Notebooks: `MLP_PyTorch.ipynb`, `Code/MLP_PyTorch_Implementation_V0.ipynb` (trip-duration MLP + VRP/local search)
- Root scripts: `Main.py`, `File_import.py`, `Data_visualize.py`, `Excel_export.py`, `kmeans_cluster.py`, `assign_clusters_to_trips.py`

**Archived to `legacy/`** (reference while porting; delete in Phase 7):
- `legacy/notebooks/PHASE_1_Static&Dynamic_routing_V1.ipynb`: source of the cleaning, clustering, model and plotting code to port
- `legacy/results/`: `LSTM/`, `BASELINES/`, `HYBRID_CNNLSTM_XGB/`, `HYBRID_MOLSTM_XGB/`, `clusters/` (old metrics are in scaled units, see P2, so don't reuse them in the thesis)

---

## 10. Mapping code → thesis chapters

| Thesis chapter | Produced by |
|---|---|
| Ch.1 Tổng quan (overview, problem statement, related work) | — |
| Ch.2 Cơ sở lý thuyết (XGBoost, CNN, LSTM, CNN-LSTM, hybrid/stacking, metrics) | `models/*`, `metrics.py` (formulas match the code) |
| Ch.3 Dữ liệu & phân tích dữ liệu giao thông (dataset, cleaning, EDA, hotspots, spatio-temporal setup) | `data/*`, `analysis/*`, notebooks 01–02, `cleaning_report.json` |
| Ch.4 Mô hình dự báo & thực nghiệm (features, architectures, training, results, ablation, discussion) | `features/*`, `models/*`, `training/*`, `artifacts/metrics`, notebook 03 |
| Ch.5 Xây dựng phần mềm (requirements, architecture, API, UI, demo) | `app/`, `inference/`, Postman collection |
| Kết luận & hướng phát triển (limits: ~1% sample, airports outside the grid, no weather; future: weather data, GCN, dispatching using the forecasts) | — |
