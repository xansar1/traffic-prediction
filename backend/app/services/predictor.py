from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "traffic_model.joblib"
FEATURES = [
    "forecast_hour",
    "forecast_day_of_week",
    "forecast_month",
    "traffic_current",
    "traffic_1h_ago",
    "traffic_24h_ago",
    "traffic_168h_ago",
]


class ModelUnavailableError(RuntimeError):
    pass


def load_artifact():
    if not MODEL_PATH.exists():
        raise ModelUnavailableError(
            "Model is not trained. Run scripts/train.py with the Metro Interstate CSV."
        )
    return joblib.load(MODEL_PATH)


def predict(features: dict) -> tuple[float, str, dict]:
    artifact = load_artifact()
    model = artifact["model"]
    ordered = [features[name] for name in artifact.get("features", FEATURES)]
    value = float(model.predict(np.asarray([ordered], dtype=float))[0])
    return max(0.0, value), artifact["model_name"], artifact["metrics"]


def classify_congestion(predicted_volume: float, thresholds: dict) -> str:
    if predicted_volume <= thresholds["low"]:
        return "Low"
    if predicted_volume <= thresholds["moderate"]:
        return "Moderate"
    if predicted_volume <= thresholds["high"]:
        return "High"
    return "Very High"
