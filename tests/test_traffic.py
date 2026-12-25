from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error
from streamlit.testing.v1 import AppTest

from traffic import forecast as fc
from traffic.features import build, read_counts

APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture(scope="module")
def saved():
    return fc.load_report(), fc.load_model(), fc.load_counts()


def test_reading_merges_hours_and_spreads_holidays(tmp_path):
    file = tmp_path / "x.csv"
    file.write_text("holiday,date_time,traffic_volume\nLabor Day,2018-09-03 00:00:00,100\nNone,2018-09-03 01:00:00,200\n"
                    "None,2018-09-03 01:00:00,200\nNone,2018-09-04 00:00:00,300\n")
    counts = read_counts(file)
    assert list(counts["volume"]) == [100, 200, 300] and list(counts["holiday"]) == [1, 1, 0]


def test_inputs_come_only_from_the_past_and_gaps_are_dropped():
    index = pd.date_range("2018-01-01", periods=200, freq="h").delete(180)
    table = build(pd.DataFrame({"volume": range(199), "holiday": 0}, index=index))
    row = table.loc["2018-01-08 01:00"]
    assert row["actual"] == 169 and row["previous_hour"] == 168 and row["same_hour_last_week"] == 1
    assert pd.Timestamp("2018-01-08 13:00") not in table.index  # the hour before it is missing


def test_reported_error_is_what_the_saved_model_gives(saved):
    report, model, counts = saved
    rows = fc.unseen_hours(model, counts, report)
    assert len(rows) == report["rows"]["test"]
    assert mean_absolute_error(rows["actual"], rows["forecast"]) == pytest.approx(report["test"][report["best"]]["mae"], abs=.2)
    assert ((rows["actual"] >= rows["low"]) & (rows["actual"] <= rows["high"])).mean() == pytest.approx(report["margin_coverage"], abs=.01)


def test_what_if_follows_the_change(saved):
    report, model, counts = saved
    week = fc.typical_week(counts, report)
    quiet, usual, busy = (fc.what_if(model, week, report, 1, 8, 5, c).forecast for c in (-.4, 0, .4))
    assert quiet < usual < busy
    assert fc.what_if(model, week, report, 0, 0, 1, 0).forecast >= 0  # Monday midnight looks back to Sunday


def test_app_runs_and_answers():
    app = AppTest.from_file(APP, default_timeout=90).run()
    assert not app.exception
    app.selectbox[0].select_index(0).run()
    app.slider[0].set_value(50).run()
    assert not app.exception and app.metric[0].value
