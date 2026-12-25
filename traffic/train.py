"""Train and evaluate:  python -m traffic.train --data Metro_Interstate_Traffic_Volume.csv"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from .features import FEATURES, build, read_counts

ROOT = Path(__file__).resolve().parent.parent


def scores(actual, predicted) -> dict:
    return {"mae": round(float(mean_absolute_error(actual, predicted)), 1),
            "rmse": round(float(root_mean_squared_error(actual, predicted)), 1),
            "r2": round(float(r2_score(actual, predicted)), 4)}


def candidates() -> dict:
    return {
        "Gradient boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.07, l2_regularization=1.0, random_state=42),
        "Random forest": RandomForestRegressor(
            n_estimators=200, max_depth=18, min_samples_leaf=2, random_state=42, n_jobs=-1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Metro_Interstate_Traffic_Volume.csv (.gz also works)")
    counts = read_counts(parser.parse_args().data)
    table = build(counts)

    # In time order: learn from the oldest 70%, choose on the next 10%, report on the newest 20%.
    a, b = int(len(table) * 0.7), int(len(table) * 0.8)
    train, choose, test = table.iloc[:a], table.iloc[a:b], table.iloc[b:]
    validation, errors = {}, {}
    for name, model in candidates().items():
        guess = model.fit(train[FEATURES], train["actual"]).predict(choose[FEATURES]).clip(min=0)
        validation[name] = scores(choose["actual"], guess)
        errors[name] = (choose["actual"] - guess).abs()
    best = min(validation, key=lambda n: validation[n]["mae"])
    # 80% of the errors at each hour of the day were smaller than this.
    margin = errors[best].groupby(choose["hour"]).quantile(0.8).round().astype(int)

    results = {}
    for name, model in candidates().items():
        model.fit(table.iloc[:b][FEATURES], table.iloc[:b]["actual"])
        guess = model.predict(test[FEATURES]).clip(min=0)
        results[name] = scores(test["actual"], guess)
        if name == best:
            chosen = model
            inside = (test["actual"] - guess).abs() <= test["hour"].map(margin)
    results["Same as last week"] = scores(test["actual"], test["same_hour_last_week"])
    results["Same as the hour before"] = scores(test["actual"], test["previous_hour"])

    report = {
        "best": best, "validation": validation, "test": results,
        "rows": {"train": len(train), "choose": len(choose), "test": len(test)},
        "test_from": str(test.index[0]), "test_to": str(test.index[-1]),
        "margin_by_hour": {int(h): int(m) for h, m in margin.items()},
        "margin_coverage": round(float(np.mean(inside)), 3),
        "source_rows_hours": len(counts), "scikit_learn": sklearn.__version__,
    }
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "data").mkdir(exist_ok=True)
    joblib.dump(chosen, ROOT / "artifacts" / "model.joblib", compress=3)
    (ROOT / "artifacts" / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    counts.round(1).to_csv(ROOT / "data" / "hourly_counts.csv.gz", index_label="time",
                           compression={"method": "gzip", "mtime": 0})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
