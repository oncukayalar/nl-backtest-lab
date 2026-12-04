from datetime import UTC, datetime

import polars as pl
import pytest

from backtestlab import inputs, rule

T = datetime(2026, 1, 15, 12, tzinfo=UTC)


def table(rows) -> pl.DataFrame:
    return pl.DataFrame(
        rows, schema={"time_utc": rule.UTC_US, "known_utc": rule.UTC_US, "wind": pl.Float64}, orient="row"
    )


def test_an_empty_or_missing_folder_gives_no_inputs(tmp_path):
    assert inputs.load(tmp_path / "nothing") == {}
    (tmp_path / "README.md").write_text("not a table")
    assert inputs.load(tmp_path) == {}


def test_parquet_and_csv_are_read_by_file_name(tmp_path):
    table([(T, datetime(2026, 1, 14, 6, tzinfo=UTC), 7.5)]).write_parquet(tmp_path / "weather.parquet")
    (tmp_path / "gas.csv").write_text("time_utc,known_utc,ttf\n2026-01-15T00:00:00+00:00,2026-01-14T17:00:00+01:00,31.2\n")
    tables = inputs.load(tmp_path)
    assert set(tables) == {"weather", "gas"}
    assert tables["gas"].schema["time_utc"] == rule.UTC_US and tables["gas"].schema["known_utc"] == rule.UTC_US
    assert tables["gas"]["known_utc"].item() == datetime(2026, 1, 14, 16, tzinfo=UTC)
    assert tables["gas"]["ttf"].item() == 31.2


def test_a_file_without_known_utc_is_refused_by_name(tmp_path):
    (tmp_path / "weather.csv").write_text("time_utc,wind\n2026-01-15T00:00:00+00:00,7.5\n")
    with pytest.raises(ValueError, match=r"weather\.csv: column 'known_utc' is missing"):
        inputs.load(tmp_path)


def test_times_without_a_time_zone_are_refused(tmp_path):
    naive = pl.DataFrame({"time_utc": [datetime(2026, 1, 15)], "known_utc": [T], "wind": [1.0]})
    naive.write_parquet(tmp_path / "weather.parquet")
    with pytest.raises(ValueError, match=r"weather\.parquet: column 'time_utc' has no time zone"):
        inputs.load(tmp_path)
    (tmp_path / "weather.parquet").unlink()
    (tmp_path / "gas.csv").write_text("time_utc,known_utc,ttf\n2026-01-15 00:00:00,2026-01-14T17:00:00+01:00,31.2\n")
    with pytest.raises(ValueError, match=r"gas\.csv: column 'time_utc' has no time zone"):
        inputs.load(tmp_path)


def test_visible_drops_what_was_published_after_the_issue():
    issue = datetime(2026, 1, 14, 10, 30, tzinfo=UTC)
    wx = table([
        (T, datetime(2026, 1, 14, 7, tzinfo=UTC), 1.0),
        (datetime(2026, 1, 15, 13, tzinfo=UTC), datetime(2026, 1, 14, 10, 31, tzinfo=UTC), 2.0),
    ])
    seen = inputs.visible({"wx": wx}, issue)["wx"]
    assert seen["wind"].to_list() == [1.0]


def test_visible_keeps_the_last_published_row_of_an_hour():
    issue = datetime(2026, 1, 14, 10, 30, tzinfo=UTC)
    wx = table([
        (T, datetime(2026, 1, 13, 7, tzinfo=UTC), 1.0),   # an older run
        (T, datetime(2026, 1, 14, 7, tzinfo=UTC), 2.0),   # the newest run known at the issue
        (T, datetime(2026, 1, 14, 19, tzinfo=UTC), 3.0),  # a run after the issue
    ])
    seen = inputs.visible({"wx": wx}, issue)["wx"]
    assert seen["wind"].to_list() == [2.0]
    assert seen.columns == ["time_utc", "known_utc", "wind"]
