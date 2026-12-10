from fastapi import FastAPI, HTTPException

from app.schemas import PredictionResponse, TrafficFeatures
from app.services.predictor import (
    MODEL_PATH,
    ModelUnavailableError,
    classify_congestion,
    load_artifact,
    predict,
)

app = FastAPI(
    title="Smart Traffic Prediction API",
    version="2.1.0",
    description="Next-hour traffic-volume forecasting using historical traffic observations.",
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_ready": MODEL_PATH.exists(),
        "version": "2.1.0",
    }


@app.get("/metrics")
def metrics():
    try:
        artifact = load_artifact()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return artifact["metrics"]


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
