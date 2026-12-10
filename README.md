# Smart Traffic Intelligence — V2

An ML-backed traffic forecasting starter for smart-city analysis. V2 separates the FastAPI inference service, model training pipeline, and Streamlit dashboard.

## Current capabilities
- FastAPI health and prediction endpoints.
- Random Forest training pipeline using a user-provided CSV.
- Congestion classification based on predicted vehicle count versus road capacity.
- Streamlit dashboard for submitting road-segment features.
- API tests for health and request validation.

> **Data honesty:** This repository does not include a verified traffic dataset or live traffic feed. The prediction endpoint returns HTTP 503 until a model has been trained. Do not describe forecasts as live traffic observations.

## Project structure
```
backend/
  app/main.py
  app/schemas.py
  app/services/predictor.py
  scripts/train.py
  tests/test_api.py
  requirements.txt
frontend/
  app.py
  requirements.txt
```

## Setup

### 1. Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
API docs: http://127.0.0.1:8000/docs

### 2. Train a model
Prepare a CSV with these columns:
`hour, day_of_week, day_of_year, temperature, rainfall_mm, vehicle_count, road_capacity, target_vehicle_count`

Then run from the `backend` directory:
```bash
python scripts/train.py --data /absolute/path/to/traffic.csv
```
The trained artifact is written to `backend/artifacts/` and is intentionally excluded from Git.

### 3. Dashboard
In another terminal:
```bash
cd frontend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Set `TRAFFIC_API_URL` if the API is not running at `http://127.0.0.1:8000`.

### 4. Tests
From the `backend` directory:
```bash
pip install pytest httpx
PYTHONPATH=. pytest
```

## Important next steps
1. Select and validate a real traffic dataset; document its source, units, location, and time resolution.
2. Confirm target definition and feature engineering before interpreting model metrics.
3. Add chronological train/validation/test splits for time-dependent data.
4. Evaluate baselines and model drift before any operational deployment.
5. Integrate an approved live traffic data provider only after validating its terms and API.
