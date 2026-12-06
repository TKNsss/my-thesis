# Dự báo nhu cầu taxi theo không gian – thời gian (XGBoost & CNN-LSTM)

**Đề tài:** ỨNG DỤNG THUẬT TOÁN XGBOOST VÀ CNN-LSTM ĐỂ PHÂN TÍCH DỮ LIỆU GIAO THÔNG VÀ DỰ BÁO NHU CẦU TAXI THEO KHÔNG GIAN - THỜI GIAN

Forecasts NYC taxi pickups for every cell of a 10×10 grid over Manhattan, 30–120 minutes ahead, with
baselines, **XGBoost**, **CNN-LSTM** and two **CNN-LSTM + XGBoost hybrids**, and ships a web app
(FastAPI + React) that shows the data analysis, forecasts and model comparison.

See [RESTRUCTURE_PLAN.md](RESTRUCTURE_PLAN.md) for the design decisions and the issues fixed from the old notebooks.

## Results (test set: June 2016)

<!-- RESULTS:START -->
Run the pipeline below; `python scripts/evaluate.py` prints the table.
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
feature importance, learning curves) · **Dự báo** (live inference from any “current time” in June 2016, top cells to send taxis to).

API smoke tests with the Postman CLI: `postman collection run app/backend/postman_collection.json` (backend running).

## 4. Project structure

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
scripts/                     CLI entry points (see Pipeline)
notebooks/                   01_eda, 02_spatial_hotspots (analysis only, call src/)
app/backend/                 FastAPI + Postman collection
app/frontend/                React + Vite + Leaflet + Recharts
tests/                       pytest
legacy/notebooks/            the original Colab notebook (reference)
```
