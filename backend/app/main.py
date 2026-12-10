from fastapi import FastAPI, HTTPException
from app.schemas import TrafficFeatures, PredictionResponse
from app.services.predictor import predict, classify_congestion, ModelUnavailableError

app = FastAPI(title="Smart Traffic Prediction API", version="2.0.0",
              description="Traffic forecasting API backed by a trained scikit-learn model.")

@app.get("/health")
def health():
    from app.services.predictor import MODEL_PATH
    return {"status": "ok", "model_ready": MODEL_PATH.exists(), "version": "2.0.0"}

@app.post("/predict", response_model=PredictionResponse)
def create_prediction(item: TrafficFeatures):
    try:
        count, model_name = predict(item.model_dump())
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return PredictionResponse(
        predicted_vehicle_count=round(count, 2),
        congestion_level=classify_congestion(count, item.road_capacity),
        model_status="trained",
        model_name=model_name,
    )
