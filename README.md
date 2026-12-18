# Dự báo nhu cầu taxi theo không gian – thời gian (XGBoost & CNN-LSTM)

**Đề tài:** ỨNG DỤNG THUẬT TOÁN XGBOOST VÀ CNN-LSTM ĐỂ PHÂN TÍCH DỮ LIỆU GIAO THÔNG VÀ DỰ BÁO NHU CẦU TAXI THEO KHÔNG GIAN - THỜI GIAN

Forecasts NYC taxi pickups for every cell of a 10×10 grid over Manhattan, 30–120 minutes ahead, with
baselines, **XGBoost**, **CNN-LSTM** and two **CNN-LSTM + XGBoost hybrids**, and ships a web app
(FastAPI + React) that shows the data analysis, forecasts and model comparison.

See [RESTRUCTURE_PLAN.md](RESTRUCTURE_PLAN.md) for the design decisions and the issues fixed from the old notebooks.

## Results (test set: June 2016)

<!-- RESULTS:START -->
1,437 forecast origins × 36 active cells × 4 horizons (30–120 min); unit = pickups per cell per 30 min
(mean ≈ 3.9). Nothing was tuned on the test month.

| Model | MAE | RMSE | WAPE % | MAPE % (y ≥ 5) | R² | Train (s, CPU) |
|---|---|---|---|---|---|---|
| Naive (last value) | 2.212 | 3.185 | 56.6 | 43.0 | 0.371 | – |
| Seasonal naive (1 day) | 2.185 | 3.189 | 55.9 | 41.9 | 0.369 | – |
| Seasonal naive (1 week) | 2.041 | 2.954 | 52.2 | 40.1 | 0.459 | – |
| Historical average | 1.558 | 2.194 | 39.8 | 29.4 | 0.702 | – |
| XGBoost | 1.554 | 2.183 | 39.7 | 29.1 | 0.704 | 129 |
| LSTM (no CNN, ablation) | 1.507 | 2.122 | 38.5 | 28.2 | 0.721 | 114 |
| CNN-LSTM | 1.516 | 2.131 | 38.8 | 28.2 | 0.718 | 669 |
| Hybrid H1: weighted ensemble | 1.513 | 2.125 | 38.7 | 28.2 | 0.720 | 808 |
| **Hybrid H2: CNN-LSTM + XGBoost residual** | **1.491** | **2.100** | **38.1** | **27.8** | **0.727** | 808 |

- **Best model: H2**, i.e. CNN-LSTM corrected by an XGBoost model of its residuals (trained on out-of-sample May
  predictions). It beats every single model at every horizon (MAE 1.487 / 1.491 / 1.492 / 1.496 for 30 / 60 / 90 / 120 min).
- **Poisson noise floor ≈ 1.419**: even a model that knew the true demand rate would score about this MAE, because counts
  of ~4 trips per cell are random. H2 closes 48% of the gap between the historical average and that floor.
- **Significance** (Diebold–Mariano on per-origin absolute errors, Newey–West variance with a 1-day window,
  `artifacts/metrics/comparison_dm_test.csv`): H2 is better than every other model (p < 10⁻⁶ in each pair); all deep
  and hybrid models beat XGBoost and the historical average (p < 10⁻⁴); **XGBoost alone is not significantly better
  than the historical average** (p = 0.16).
- **CNN ablation:** an LSTM with the same inputs but no convolution is slightly better than the CNN-LSTM on test
  (1.507 vs 1.516, p = 0.0001) and tied on validation (1.527 vs 1.531). At this grid size the spatial convolution
  adds no accuracy; the gain comes from combining the deep model with XGBoost.
- Optimizers for the CNN-LSTM (same 20-epoch budget, validation MAE): AdamW 1.535 · Adam 1.538 · RAdam 1.548 ·
  SGD + momentum 1.681, so AdamW is the default (`scripts/compare_optimizers.py`).
- XGBoost's most important features: historical average for the target slot, same slot last week, the latest count,
  night / special-day flags.
<!-- RESULTS:END -->

## 1. Setup

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
# optional GPU build of PyTorch (needs a recent NVIDIA driver):
# pip install torch --index-url https://download.pytorch.org/whl/cu126
```

**Data** (not stored in git, 191 MB): download the CSV from
<https://www.kaggle.com/datasets/yasserh/nyc-taxi-trip-duration> and save it as `data/raw/NYC.csv`.

## 2. Pipeline

```bash
python scripts/prepare_data.py        # clean trips, grid cells, demand tensor (8736, 2, 10, 10), splits
python scripts/run_analysis.py        # EDA tables/figures + KMeans hotspots  -> artifacts/analysis, artifacts/figures/eda
python scripts/train.py all           # baselines, xgb, lstm, cnn_lstm, hybrid -> artifacts/models, artifacts/predictions
python scripts/evaluate.py            # comparison tables + figures         -> artifacts/metrics, artifacts/figures/results
python scripts/compare_optimizers.py  # optional: Adam/AdamW/RAdam/SGD for CNN-LSTM
python scripts/export_for_app.py      # precompute data for the web app     -> artifacts/app
python scripts/build_simulation.py    # roads (OpenStreetMap), customers, traffic for the simulator -> artifacts/app/simulation
python scripts/run_simulation.py      # optional: 14-day comparison of repositioning policies -> artifacts/metrics
pytest                                # unit + API tests
```

All settings (grid, slot size, split dates, hyper-parameters) live in [configs/config.yaml](configs/config.yaml).

| Setting | Value |
|---|---|
| Data | 1,458,644 trips, 2016-01-01 → 2016-06-30 (≈ 1% sample of NYC taxi trips) |
| Grid | 10×10 over lat 40.70–40.82, lon −74.02 to −73.93 (93.7% of pickups); 36 active cells |
| Time slot | 30 min; look-back 6 h + same slot yesterday / last week; horizon 1–4 slots |
| Split | train Jan–Apr · validation May · test June |
| Metrics | MAE, RMSE, WAPE, MAPE (actual ≥ 5), R² — in real trip counts, on the same origins and cells for all models |

## 3. Web app

```bash
# terminal 1 — API (http://127.0.0.1:8000/docs for the Swagger UI)
uvicorn app.backend.main:app --port 8000
# terminal 2 — UI in dev mode (http://localhost:5173)
cd app/frontend && npm install && npm run dev
```

Or build the UI once (`cd app/frontend && npm run build`) and open http://127.0.0.1:8000 — FastAPI serves the built app.

Pages: **Tổng quan** (overview) · **Phân tích dữ liệu** (EDA, KMeans hotspots) · **Bản đồ nhu cầu** (grid map with
time slider, actual / predicted / error, cell detail with 80% intervals) · **So sánh mô hình** (metrics tables and charts,
feature importance, learning curves) · **Dự báo** (live inference from any “current time” in June 2016, top cells to send taxis to) ·
**Mô phỏng** (taxi fleet simulator, next section).

API smoke tests with the Postman CLI: `postman collection run app/backend/postman_collection.json` (backend running).

## 4. Taxi fleet simulator

The **Mô phỏng** page animates a taxi fleet on the real street network of Manhattan:

- **Taxis** drive to a customer, stop to pick up, drive to the destination, stop to drop off, then signal that they are free.
  Every step appears as a pulse on the map and a line in the signal log. Click a taxi to see its route.
- **Customers** are the real trips of June 2016. You can add your own by clicking the map or typing coordinates; a nearby
  vacant taxi is sent to them. Your customers have priority and never give up.
- **Scenarios** are adjustable: start time, duration, fleet size, number of customers, travel times, longest wait, and which
  forecast model moves vacant taxis. Finished runs are listed side by side for comparison.

How it works (`src/taxi_demand/simulation/`):

| Part | Method |
|---|---|
| Roads | OpenStreetMap, one-way streets respected, fastest route (Dijkstra) |
| Travel time | Free-flow time × a factor per hour and weekday/weekend, calibrated on Jan–Apr trips (median error on June trips ≈ 23%) |
| Dispatching | Every 10 s, waiting customers and vacant taxis are matched with the smallest total pickup time (Hungarian algorithm) |
| Repositioning | Every 5 min, vacant taxis move from cells with too many taxis to cells where the forecast demand exceeds the supply. Only forecasts available at that moment are used |

Simplifications: the road map is today's, not 2016's; only trips that start and end inside the grid are used (86%); customers
and fleet are both about 1% of the real ones, so waits are longer than in the real city; traffic does not react to the taxis.

**Does forecasting help?** `scripts/run_simulation.py` simulates 14 full days (6–19 June) with 120 taxis; every policy gets the same customers
and starting positions (100 and 160 taxis give the same picture, see `artifacts/metrics/simulation_policies.csv`):

| Repositioning of vacant taxis | Customers served | Average wait | Empty km / day |
|---|---|---|---|
| None (wait at the last drop-off) | 83.2% | 5.6 min | 6,050 |
| Historical average | 92.3% | 4.7 min | 8,387 |
| XGBoost | 92.2% | 4.7 min | 8,411 |
| CNN-LSTM | 91.9% | 4.7 min | 8,207 |
| Hybrid H2 | 92.1% | 4.7 min | 8,259 |
| Real future demand (upper bound) | 92.6% | 4.6 min | 8,981 |

- Repositioning with H2 serves **+8.9 points** more customers than no repositioning (95% CI 7.1 to 10.7), at the cost of about 37% more empty km.
- **The choice of forecast model makes no significant difference to the share of customers served.** H2 drives about 1.5% fewer empty km than
  the historical average, but its better MAE does not turn into more customers served. Even perfect knowledge of demand adds only 0.5 points (not
  significant with 120 taxis): knowing the usual spatial pattern is already enough for this dispatching rule.
- The "none" baseline is simple: real drivers look for customers on their own, so the real gain would be smaller.

## 5. Project structure

```
configs/config.yaml          one config for the whole pipeline
src/taxi_demand/
  data/                      load, clean, grid, aggregate (demand tensor), split
  features/                  calendar (shared), tabular (XGBoost), sequences (deep models)
  analysis/                  EDA, KMeans hotspots, figures
  models/                    baselines, xgb, cnn_lstm, lstm (ablation), hybrid
  training/                  trainer (PyTorch), deep, run (train any model by name)
  evaluation/                protocol (origins, Forecast), metrics, evaluate, plots
  inference/predictor.py     live forecasting for the app
  simulation/                roads (road graph), world (inputs), engine (taxis, dispatching, repositioning)
scripts/                     CLI entry points (see Pipeline)
notebooks/                   01_eda, 02_spatial_hotspots, 03_results_analysis (call src/)
app/backend/                 FastAPI + Postman collection
app/frontend/                React + Vite + Leaflet + Recharts
tests/                       pytest
legacy/notebooks/            the original Colab notebook (reference)
```
