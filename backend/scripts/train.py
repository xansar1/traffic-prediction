"""Train and compare models on the UCI Metro Interstate Traffic Volume CSV.

The target is traffic volume one hour after the observation timestamp.
Lag features are joined by exact timestamps, not by row position, so gaps in
the source timeline cannot silently turn a multi-hour gap into a one-hour lag.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
FEATURES = [
    "forecast_hour",
    "forecast_day_of_week",
    "forecast_month",
    "traffic_current",
    "traffic_1h_ago",
    "traffic_24h_ago",
    "traffic_168h_ago",
]
TARGET = "target_traffic_volume"


def load_and_prepare(path: str) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    required = {"date_time", "traffic_volume"}
    missing = sorted(required.difference(raw.columns))
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    raw["date_time"] = pd.to_datetime(raw["date_time"], errors="coerce")
    raw["traffic_volume"] = pd.to_numeric(raw["traffic_volume"], errors="coerce")
    raw = raw.dropna(subset=["date_time", "traffic_volume"])

    # Multiple source rows can share a timestamp. Traffic values are identical
    # in the supplied file; averaging also gives deterministic behavior if not.
    series = raw.groupby("date_time")["traffic_volume"].mean().sort_index()
    series.index = pd.DatetimeIndex(series.index)

    # Align all lags and the next-hour target to actual hourly timestamps.
    frame = pd.DataFrame(index=series.index)
    frame["traffic_current"] = series
    frame["traffic_1h_ago"] = series.reindex(frame.index - pd.Timedelta(hours=1)).to_numpy()
    frame["traffic_24h_ago"] = series.reindex(frame.index - pd.Timedelta(hours=24)).to_numpy()
    frame["traffic_168h_ago"] = series.reindex(frame.index - pd.Timedelta(hours=168)).to_numpy()

    target_index = frame.index + pd.Timedelta(hours=1)
    frame[TARGET] = series.reindex(target_index).to_numpy()
    frame["forecast_hour"] = target_index.hour
    frame["forecast_day_of_week"] = target_index.dayofweek
    frame["forecast_month"] = target_index.month

    clean = frame.replace([np.inf, -np.inf], np.nan).dropna().copy()
    clean[TARGET] = clean[TARGET].clip(lower=0)
    report = {
        "source_rows": int(len(raw)),
        "unique_timestamps": int(len(series)),
        "duplicate_timestamp_rows_collapsed": int(len(raw) - len(series)),
        "usable_training_rows": int(len(clean)),
        "first_timestamp": series.index.min().isoformat(),
        "last_timestamp": series.index.max().isoformat(),
        "target_definition": "traffic_volume at timestamp t + 1 hour",
        "features": FEATURES,
        "dropped_rows_due_to_unavailable_hourly_lags_or_target": int(len(frame) - len(clean)),
    }
    return clean, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to Metro_Interstate_Traffic_Volume.csv")
    args = parser.parse_args()

    data, data_report = load_and_prepare(args.data)
    if len(data) < 500:
        raise SystemExit(f"Only {len(data)} usable rows; refusing to train on such a small sample.")

    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    candidates = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300, max_depth=18, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=42
        ),
    }

    results = {}
    fitted = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        prediction = np.maximum(0, model.predict(X_test))
        results[name] = {
            "mae": float(mean_absolute_error(y_test, prediction)),
            "rmse": float(mean_squared_error(y_test, prediction) ** 0.5),
            "r2": float(r2_score(y_test, prediction)),
        }
        fitted[name] = model

    # A last-observation baseline is useful context for a time-series task.
    baseline = np.maximum(0, X_test["traffic_current"].to_numpy())
    results["PersistenceBaseline"] = {
        "mae": float(mean_absolute_error(y_test, baseline)),
        "rmse": float(mean_squared_error(y_test, baseline) ** 0.5),
        "r2": float(r2_score(y_test, baseline)),
    }

    best_name = min(candidates, key=lambda name: results[name]["mae"])
    thresholds = {
        "low": float(y_train.quantile(0.25)),
        "moderate": float(y_train.quantile(0.50)),
        "high": float(y_train.quantile(0.75)),
    }
    metrics = {
        "dataset": "UCI Metro Interstate Traffic Volume",
        "location_note": "I-94 westbound traffic volume; not Kerala road traffic.",
        "split": "chronological 80/20 holdout",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "best_model": best_name,
        "models": results,
        "data": data_report,
    }

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": fitted[best_name],
            "model_name": best_name,
            "features": FEATURES,
            "metrics": metrics,
            "congestion_thresholds": thresholds,
        },
        ARTIFACT_DIR / "traffic_model.joblib",
    )
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
