import json
import math
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from backtestlab import harness, rule


def local_day(hour_utc: datetime) -> date:
    return hour_utc.astimezone(rule.ZONE).date()


def flat(history, hours, tables):
    return [50.0] * len(hours)


def test_a_model_never_sees_what_was_published_after_its_issue(prices_2026):
    """The showpiece. A spy model records everything it is given, over days that hold both clock changes.

    The price table holds the whole year, the future included. Whatever reaches the model must
    have been published at or before the issue instant of the day it is asked to forecast.
    """
    first, last = prices_2026["time_utc"].min(), prices_2026["time_utc"].max()
    runs = [first + timedelta(hours=6 * i) for i in range(int((last - first) / timedelta(hours=6)))]
    weather = pl.DataFrame(  # a weather run every six hours, each about the 48 hours after it came out
        [(run + timedelta(hours=h), run, float(h)) for run in runs for h in range(0, 48, 6)],
        schema={"time_utc": rule.UTC_US, "known_utc": rule.UTC_US, "wind": pl.Float64}, orient="row",
    )
    seen = []

    def spy(history, hours, tables):
        seen.append((hours, history, tables["weather"]))
        return [0.0] * len(hours)

    days = harness.days_between(date(2026, 3, 27), date(2026, 3, 31)) + harness.days_between(date(2026, 10, 23), date(2026, 10, 27))
    run = harness.run(spy, "spy", prices_2026, days, tables={"weather": weather})

    assert len(seen) == 10 and run.skipped == []
    assert sorted({len(hours) for hours, _, _ in seen}) == [23, 24, 25]
    for hours, history, wx in seen:
        issue = rule.issue_instant(local_day(hours[0]))
        assert history.select(rule.known_from(pl.col("time_utc")).max()).item() <= issue
        assert history["time_utc"].max() == hours[0] - timedelta(hours=1)  # the last hour of the day before
        assert wx["known_utc"].max() <= issue
        assert wx["known_utc"].max() > issue - timedelta(hours=6)  # and the newest run it may see is there


def test_the_forecast_file_has_the_labs_columns_and_types(prices_2026):
    run = harness.run(flat, "flat", prices_2026, harness.days_between(date(2026, 1, 15), date(2026, 1, 16)))
    f = run.forecasts
    assert f.schema == {
        "issue_time_utc": rule.UTC_US, "target_time_utc": rule.UTC_US,
        "target": pl.String, "method": pl.String, "value": pl.Float64,
    }
    assert f.height == 48 and f["method"].unique().to_list() == ["flat"] and f["target"].unique().to_list() == ["da_price"]
    first = f.sort("target_time_utc").row(0, named=True)
    assert first["issue_time_utc"] == datetime(2026, 1, 14, 10, 30, tzinfo=UTC)
    assert first["target_time_utc"] == datetime(2026, 1, 14, 23, tzinfo=UTC)


def test_a_model_that_raises_costs_only_its_day(prices_2026):
    def moody(history, hours, tables):
        if hours[0].astimezone(rule.ZONE).date() == date(2026, 1, 16):
            raise RuntimeError("no coffee")
        return [1.0] * len(hours)

    run = harness.run(moody, "moody", prices_2026, harness.days_between(date(2026, 1, 15), date(2026, 1, 17)))
    assert run.skipped == [(date(2026, 1, 16), "RuntimeError: no coffee")]
    assert run.forecasts.height == 48


def test_a_wrong_number_of_values_is_skipped_with_the_reason(prices_2026):
    run = harness.run(lambda h, hours, t: [1.0] * 23, "short", prices_2026, [date(2026, 1, 15)])
    assert run.skipped == [(date(2026, 1, 15), "returned 23 values for 24 hours")]
    assert run.forecasts.is_empty() and run.forecasts.columns == list(harness.COLUMNS)


def test_a_value_that_is_not_finite_is_skipped(prices_2026):
    run = harness.run(lambda h, hours, t: [1.0] * 23 + [math.nan], "nan", prices_2026, [date(2026, 1, 15)])
    assert run.skipped == [(date(2026, 1, 15), "returned a value that is not a finite number")]
    run = harness.run(lambda h, hours, t: [1.0] * 23 + [None], "none", prices_2026, [date(2026, 1, 15)])
    assert run.skipped == [(date(2026, 1, 15), "returned a value that is not a finite number")]


def test_load_model_from_a_module_and_from_a_file(tmp_path):
    assert harness.load_model("backtestlab.rule:hours_of_day") is rule.hours_of_day
    file = tmp_path / "mine.py"
    file.write_text("def forecast(history, hours, tables):\n    return [7.0] * len(hours)\n")
    assert harness.load_model(f"{file}:forecast")(None, [1, 2], {}) == [7.0, 7.0]


def test_load_model_names_what_is_missing(tmp_path):
    with pytest.raises(ValueError, match="no function 'nope'"):
        harness.load_model("backtestlab.rule:nope")
    with pytest.raises(ValueError, match="no module 'not_a_module_at_all'"):
        harness.load_model("not_a_module_at_all:forecast")
    with pytest.raises(ValueError, match="no file"):
        harness.load_model(f"{tmp_path}/missing.py:forecast")
    with pytest.raises(ValueError, match="module:function"):
        harness.load_model("justaname")


def test_write_makes_the_file_and_the_runs_json_entry_and_replaces_on_a_second_write(prices_2026, tmp_path):
    run = harness.run(flat, "flat", prices_2026, [date(2026, 1, 15)])
    path = harness.write(run, tmp_path / "runs", "flat", "A flat line")
    assert path == tmp_path / "runs" / "predictions-flat.parquet" and pl.read_parquet(path).height == 24
    body = json.loads((tmp_path / "runs" / "runs.json").read_text())
    assert body == {"experiment": "My runs", "runs": [{"match": "predictions-flat.parquet", "name": "A flat line"}]}

    longer = harness.run(flat, "flat", prices_2026, harness.days_between(date(2026, 1, 15), date(2026, 1, 16)))
    harness.write(longer, tmp_path / "runs", "flat", "A flat line, longer")
    other = harness.run(flat, "other", prices_2026, [date(2026, 1, 15)])
    harness.write(other, tmp_path / "runs", "other", "Another")
    body = json.loads((tmp_path / "runs" / "runs.json").read_text())
    assert [e["name"] for e in body["runs"]] == ["A flat line, longer", "Another"]
    assert pl.read_parquet(path).height == 48


def test_a_model_that_fails_on_each_of_the_first_days_stops_the_run(prices_2026):
    def broken(history, hours, tables):
        raise KeyError("wind_speed")

    days = harness.days_between(date(2026, 1, 15), date(2026, 3, 15))
    with pytest.raises(harness.ModelFailed, match="each of the first 3 days") as stopped:
        harness.run(broken, "broken", prices_2026, days, give_up_after=3)
    assert isinstance(stopped.value.__cause__, KeyError)
    with pytest.raises(harness.ModelFailed, match="returned 23 values for 24 hours"):
        harness.run(lambda h, hours, t: [1.0] * 23, "short", prices_2026, days, give_up_after=3)
    assert len(harness.run(broken, "broken", prices_2026, days).skipped) == len(days)  # without the limit it goes on


def test_a_model_that_fails_later_does_not_stop_the_run(prices_2026):
    def moody(history, hours, tables):
        if hours[0].astimezone(rule.ZONE).date() >= date(2026, 1, 17):
            raise RuntimeError("no coffee")
        return [1.0] * len(hours)

    run = harness.run(moody, "moody", prices_2026, harness.days_between(date(2026, 1, 15), date(2026, 1, 25)), give_up_after=3)
    assert len(run.skipped) == 9 and run.forecasts.height == 48
