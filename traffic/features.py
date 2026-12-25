"""One place that turns the hourly counts into model inputs, used by training and by the app."""
import numpy as np
import pandas as pd

# How many hours before the forecast hour each count was taken. The forecast is made one hour ahead.
LAGS = {"previous_hour": 1, "two_hours_before": 2, "same_hour_yesterday": 24, "same_hour_last_week": 168}
FEATURES = ["hour", "weekday", "month", "holiday", *LAGS]


def read_counts(path) -> pd.DataFrame:
    """The UCI file repeats an hour when several weather types were logged, so those rows are merged."""
    raw = pd.read_csv(path, parse_dates=["date_time"], keep_default_na=False)
    raw["volume"] = pd.to_numeric(raw["traffic_volume"])
    hourly = raw.groupby("date_time")["volume"].mean().sort_index()
    # A holiday is named only on its midnight row, so it is spread over the whole day.
    named = raw.loc[raw["holiday"] != "None", "date_time"].dt.normalize().unique()
    return pd.DataFrame({"volume": hourly, "holiday": hourly.index.normalize().isin(named).astype(int)})


def build(counts: pd.DataFrame) -> pd.DataFrame:
    """One row per hour that has every input and the real count. Gaps are never filled in."""
    index = counts.index
    table = pd.DataFrame({"hour": index.hour, "weekday": index.dayofweek, "month": index.month,
                          "holiday": counts["holiday"].to_numpy()}, index=index)
    for name, hours in LAGS.items():
        table[name] = counts["volume"].reindex(index - pd.Timedelta(f"{hours}h")).to_numpy()
    table["actual"] = counts["volume"]
    return table.replace([np.inf, -np.inf], np.nan).dropna()
