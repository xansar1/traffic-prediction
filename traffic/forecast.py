"""Everything the app needs from the saved model and data."""
import json
from pathlib import Path

import joblib
import pandas as pd

from .features import FEATURES, build

ROOT = Path(__file__).resolve().parent.parent


def load_report() -> dict:
    return json.loads((ROOT / "artifacts" / "report.json").read_text())


def load_model():
    return joblib.load(ROOT / "artifacts" / "model.joblib")


def load_counts() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "hourly_counts.csv.gz", index_col="time", parse_dates=["time"])


def with_forecast(model, rows: pd.DataFrame, report: dict) -> pd.DataFrame:
    rows = rows.copy()
    rows["forecast"] = model.predict(rows[FEATURES]).clip(min=0)
    margin = rows["hour"].map({int(h): m for h, m in report["margin_by_hour"].items()})
    rows["low"], rows["high"] = (rows["forecast"] - margin).clip(lower=0), rows["forecast"] + margin
    return rows


def unseen_hours(model, counts: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Forecasts for the newest part of the data, which the model never saw."""
    return with_forecast(model, build(counts).loc[report["test_from"]:], report)


def typical_week(counts: pd.DataFrame, report: dict) -> pd.DataFrame:
    """Average count for each weekday (rows) and hour (columns), from the training years, holidays left out."""
    past = counts[(counts.index < report["test_from"]) & (counts["holiday"] == 0)]
    return past.groupby([past.index.dayofweek, past.index.hour])["volume"].mean().unstack()


def what_if(model, week: pd.DataFrame, report: dict, weekday: int, hour: int, month: int, change: float) -> pd.Series:
    """Forecast an hour when the two hours before it are `change` busier than usual (0.2 = 20%)."""
    def usual(hours_before: int) -> float:
        moment = weekday * 24 + hour - hours_before
        return week.loc[moment // 24 % 7, moment % 24]
    row = {"hour": hour, "weekday": weekday, "month": month, "holiday": 0,
           "previous_hour": usual(1) * (1 + change), "two_hours_before": usual(2) * (1 + change),
           "same_hour_yesterday": usual(24), "same_hour_last_week": usual(0)}
    return with_forecast(model, pd.DataFrame([row]), report).iloc[0]
