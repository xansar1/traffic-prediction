# Smart Traffic Intelligence — V2

An ML-backed, next-hour traffic-volume forecasting project using the UCI Metro Interstate Traffic Volume dataset. The V2 architecture separates model training, FastAPI inference, and the Streamlit dashboard.

## Dataset

Download the official CSV from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume).

Expected filename: `Metro_Interstate_Traffic_Volume.csv`

The dataset contains 48,204 observations from I-94 westbound in the United States (2012–2018). It is not Kerala traffic data. The CSV is not committed to this repository; keep the downloaded file locally.

## V2 capabilities

- Timestamp-aware preprocessing and duplicate timestamp aggregation.
- Next-hour target with exact-time lags (current hour, 1 hour, 24 hours, and 168 hours).
- Chronological 80/20 evaluation to avoid random time-series leakage.
- Random Forest and HistGradientBoosting model comparison.
- Persistence baseline for context.
- MAE, RMSE, and R² reporting.
- FastAPI prediction and evaluation-metrics endpoints.
- Streamlit Smart City dashboard with interactive hourly, weekday, daily, and weekly historical charts.\n- Historical analytics endpoint (`GET /analytics`) generated alongside model artifacts.

## Project structure

```
backend/
  app/
    main.py
    schemas.py
    services/predictor.py
  scripts/train.py
  tests/test_api.py
  requirements.txt
  artifacts/              # generated locally; not committed
frontend/
  app.py
  requirements.txt
```

## Setup

### 1. Train the model

From the repository root:

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py --data "$HOME/Downloads/Metro_Interstate_Traffic_Volume.csv"
```

The script writes `backend/artifacts/traffic_model.joblib`, `backend/artifacts/metrics.json`, and `backend/artifacts/analytics.json`. It selects the better of the two candidate regressors by test-set MAE. The final 20% of usable timestamps is held out chronologically.

### 2. Start the API

From the `backend` directory:

```bash
uvicorn app.main:app --reload
```

- Health: http://127.0.0.1:8000/health
- Metrics: http://127.0.0.1:8000/metrics\n- Historical analytics: http://127.0.0.1:8000/analytics
- Interactive API docs: http://127.0.0.1:8000/docs

### 3. Start the dashboard

In a second terminal, from the repository root:

```bash
cd frontend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Set `TRAFFIC_API_URL` if the API is hosted elsewhere.\n\n## Live traffic data\n\nNo live traffic-volume feed is enabled by default. The dashboard documents Road511 as a possible North American traffic-events integration, but it requires an API key and jurisdiction access. Its free tier is documented with a 15-minute data delay. MnDOT publishes traffic-count products through its official data portal, but these should not be represented as a guaranteed live-volume API. Do not treat live incidents as measured vehicle counts or feed them into this trained model without a validated mapping.

### 4. Run tests

From `backend`:

```bash
PYTHONPATH=. pytest
```

## Interpretation and limitations

- The target is the recorded traffic volume at timestamp t + 1 hour.
- Lag features are looked up by exact timestamps. Missing hours are not silently treated as adjacent observations.
- Congestion labels are relative historical-volume bands derived from the training target distribution. They are not road-capacity or engineering-level congestion classifications.
- This is a historical-data forecasting demonstration, not a live traffic feed and not a Kerala-specific model.
- Validate generalization and data licensing before operational use.
