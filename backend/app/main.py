import os
from pathlib import Path
import json

import httpx
from fastapi import FastAPI, HTTPException

from app.schemas import PredictionResponse, TrafficFeatures
from app.services.predictor import (
    MODEL_PATH, ModelUnavailableError, classify_congestion, load_artifact, predict,
)

ANALYTICS_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "analytics.json"
ROAD511_URL = "https://api.road511.com/api/v1/events"

app = FastAPI(
    title="Smart Traffic Prediction API",
    version="2.3.0",
    description="Next-hour forecasting, historical analytics, and optional 511 traffic-event data.",
)


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists(), "version": "2.3.0"}


@app.get("/metrics")
def metrics():
    try:
        return load_artifact()["metrics"]
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.get("/analytics")
def analytics():
    if not ANALYTICS_PATH.exists():
        raise HTTPException(status_code=503, detail="Historical analytics not generated. Run scripts/train.py first.")
    return json.loads(ANALYTICS_PATH.read_text())


@app.get("/live/events")
def live_events():
    """Optional Road511 active incident/construction feed; not a vehicle-count feed."""
    api_key = os.getenv("ROAD511_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Live events are not configured. Set ROAD511_API_KEY in the backend environment.",
        )
    jurisdiction = os.getenv("ROAD511_JURISDICTION", "MN")
    try:
        response = httpx.get(
            ROAD511_URL,
            params={"jurisdiction": jurisdiction, "status": "active", "limit": 100},
            headers={"X-API-Key": api_key},
            timeout=12.0,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Road511 returned HTTP {exc.response.status_code}. Check API key and plan access.")
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Road511 request failed: {exc}")
    return {
        "source": "Road511",
        "jurisdiction": jurisdiction,
        "feed_type": "traffic_events_not_vehicle_counts",
        "data": payload.get("data", []) if isinstance(payload, dict) else payload,
    }


@app.post("/predict", response_model=PredictionResponse)
def create_prediction(item: TrafficFeatures):
    try:
        count, model_name, _ = predict(item.model_dump())
        artifact = load_artifact()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return PredictionResponse(
        predicted_traffic_volume=round(count, 2),
        congestion_level=classify_congestion(count, artifact["congestion_thresholds"]),
        model_status="trained",
        model_name=model_name,
    )
