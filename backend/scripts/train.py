"""Train a Random Forest model from a user-provided traffic CSV.

Required columns: hour, day_of_week, day_of_year, temperature, rainfall_mm,
vehicle_count, road_capacity, target_vehicle_count.
"""
from pathlib import Path
import argparse
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["hour", "day_of_week", "day_of_year", "temperature", "rainfall_mm", "vehicle_count", "road_capacity"]
TARGET = "target_vehicle_count"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to CSV dataset")
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {', '.join(missing)}")
    df = df[required].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df) < 30:
        raise SystemExit("At least 30 clean rows are required for a meaningful train/test split.")
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=300, max_depth=16, min_samples_leaf=2,
                                  random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(mean_squared_error(y_test, pred) ** 0.5),
        "r2": float(r2_score(y_test, pred)),
        "train_rows": len(X_train), "test_rows": len(X_test),
    }
    artifact_dir = ROOT / "artifacts"
    artifact_dir.mkdir(exist_ok=True)
    joblib.dump({"model": model, "model_name": "RandomForestRegressor",
                 "features": FEATURES, "metrics": metrics}, artifact_dir / "traffic_model.joblib")
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    main()
