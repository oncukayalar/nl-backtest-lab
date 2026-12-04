from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from backtestlab import rule
from backtestlab.models import lgbm_lags
from conftest import daily_pattern, make_hourly


@pytest.fixture
def pattern():
    """Sixty days of a price that repeats every day (in UTC hours), known through 14 January 2026."""
    full = make_hourly(datetime(2025, 11, 15, tzinfo=UTC), datetime(2026, 1, 20, tzinfo=UTC), daily_pattern)
    return rule.visible(full, rule.issue_instant(date(2026, 1, 15)))


def test_the_two_columns_are_the_price_24_and_48_hours_before(pattern):
    hours = rule.hours_of_day(date(2026, 1, 15))
    train, ahead = lgbm_lags.features(pattern, hours)
    assert train.columns == ["lag_24", "lag_48", "price"] and ahead.columns == ["lag_24", "lag_48"]
    at = {t: p for t, p in pattern.iter_rows()}
    assert ahead["lag_24"].to_list() == [at[h - timedelta(hours=24)] for h in hours]
    assert ahead["lag_48"].to_list() == [at[h - timedelta(hours=48)] for h in hours]
    assert train.height == pattern.height  # every known hour is a training row; its first lags are null
    assert train["lag_48"].null_count() == 48 and train["lag_24"].null_count() == 24


def test_a_25_hour_day_reads_its_lags_by_time_not_by_row(prices_2026):
    day = date(2026, 10, 25)
    hours = rule.hours_of_day(day)
    history = rule.visible(prices_2026, rule.issue_instant(day))
    _, ahead = lgbm_lags.features(history, hours)
    at = {t: p for t, p in history.iter_rows()}
    assert ahead.height == 25
    assert ahead["lag_24"].to_list() == [at.get(h - timedelta(hours=24)) for h in hours]
    assert ahead["lag_24"][-1] is None  # 24 hours before the 25th hour is the day's own first hour: not known
    assert ahead["lag_48"].null_count() == 0


def test_a_missing_lag_is_null_and_a_row_without_a_price_is_not_trained_on(pattern):
    hole = datetime(2026, 1, 13, 12, tzinfo=UTC)
    holed = pattern.with_columns(pl.when(pl.col("time_utc") == hole).then(None).otherwise(pl.col("price")).alias("price"))
    hours = rule.hours_of_day(date(2026, 1, 15))
    train, ahead = lgbm_lags.features(holed, hours)
    assert train.height == pattern.height - 1 and train["price"].null_count() == 0
    assert ahead["lag_48"].null_count() == 1 and ahead["lag_24"].null_count() == 0
    values = lgbm_lags.forecast(holed, hours, {})
    assert len(values) == 24 and all(v == v for v in values)  # a null lag still gives a forecast


def test_on_a_price_that_repeats_every_day_the_forecast_is_that_day(pattern):
    hours = rule.hours_of_day(date(2026, 1, 15))
    values = lgbm_lags.forecast(pattern, hours, {})
    truth = [daily_pattern(0, h) for h in hours]
    assert max(abs(v - t) for v, t in zip(values, truth, strict=True)) < 3.0


def test_two_runs_give_the_same_values(pattern):
    hours = rule.hours_of_day(date(2026, 1, 15))
    assert lgbm_lags.forecast(pattern, hours, {}) == lgbm_lags.forecast(pattern, hours, {})


def test_the_function_reads_nothing_but_its_arguments(pattern, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # an empty folder: no data file, no inputs
    assert len(lgbm_lags.forecast(pattern, rule.hours_of_day(date(2026, 1, 15)), {})) == 24
    assert list(tmp_path.iterdir()) == []
