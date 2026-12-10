from pathlib import Path
import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "traffic_model.joblib"
FEATURES = ["hour", "day_of_week", "day_of_year", "temperature", "rainfall_mm", "vehicle_count", "road_capacity"]

class ModelUnavailableError(RuntimeError):
    pass

def predict(features: dict) -> tuple[float, str]:
    if not MODEL_PATH.exists():
        raise ModelUnavailableError("Model is not trained. Add a CSV dataset and run scripts/train.py.")
    artifact = joblib.load(MODEL_PATH)
    model = artifact["model"]
    row = np.array([[features[name] for name in FEATURES]], dtype=float)
    value = float(model.predict(row)[0])
    return max(0.0, value), artifact.get("model_name", "RandomForestRegressor")

def classify_congestion(predicted_count: float, capacity: int) -> str:
    ratio = predicted_count / max(capacity, 1)
    if ratio < 0.4:
        return "Low"
    if ratio < 0.75:
        return "Moderate"
    if ratio < 1.0:
        return "High"
    return "Severe"
