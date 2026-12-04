from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from backtestlab import harness, rule, scoring


def forecast_of(method: str, day: date, values) -> pl.DataFrame:
    hours = rule.hours_of_day(day)
    values = [values] * len(hours) if isinstance(values, (int, float)) else values
    return pl.DataFrame(
        {"issue_time_utc": [rule.issue_instant(day)] * len(hours), "target_time_utc": hours,
         "target": "da_price", "method": method, "value": [float(v) for v in values]}, schema=harness.SCHEMA)


@pytest.fixture
def flat_prices(hourly):
    """10 EUR/MWh until 14 January 2026 (local), 20 from the 15th on."""
    switch = rule.hours_of_day(date(2026, 1, 15))[0]
    return hourly(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 20, 22, tzinfo=UTC), lambda i, t: 10.0 if t < switch else 20.0)


def test_mae_and_rmae_by_hand(flat_prices):
    # Day 14: actual 10, forecast 11 -> error 1. Day 15: actual 20, forecast 23 -> error 3. MAE 2.0.
    # Same hour last week: day 14 reads 10 (error 0), day 15 reads 10 (error 10). MAE 5.0. rMAE 0.4.
    f = pl.concat([forecast_of("mine", date(2026, 1, 14), 11), forecast_of("mine", date(2026, 1, 15), 23)])
    table = scoring.score(scoring.with_benchmarks(f, flat_prices), flat_prices)
    rows = {r["method"]: r for r in table.iter_rows(named=True)}
    assert rows["mine"]["mae"] == pytest.approx(2.0) and rows["mine"]["days"] == 2
    assert rows["naive_lastweek"]["mae"] == pytest.approx(5.0) and rows["naive_lastweek"]["rmae"] == pytest.approx(1.0)
    assert rows["mine"]["rmae"] == pytest.approx(0.4)
    assert rows["naive_yesterday"]["mae"] == pytest.approx(5.0)  # day 14 reads 10, day 15 reads 10
    assert table["mae"].is_sorted()


def test_a_day_without_every_actual_hour_is_not_scored(flat_prices):
    f = pl.concat([forecast_of("mine", date(2026, 1, 14), 11), forecast_of("mine", date(2026, 1, 15), 23)])
    holed = flat_prices.filter(pl.col("time_utc") != rule.hours_of_day(date(2026, 1, 15))[5])
    table = scoring.score(f, holed, common=False)
    assert table.row(0, named=True) == {"method": "mine", "days": 1, "mae": pytest.approx(1.0), "rmae": None}


def test_a_day_past_the_fetched_prices_is_forecast_but_not_scored(flat_prices):
    f = pl.concat([forecast_of("mine", date(2026, 1, 20), 21), forecast_of("mine", date(2026, 1, 21), 21)])
    table = scoring.score(f, flat_prices, common=False)
    assert table["days"].to_list() == [1]  # 21 January has no actual price yet


def test_common_days_only_counts_the_days_every_method_has(flat_prices):
    a = pl.concat([forecast_of("a", date(2026, 1, 14), 11), forecast_of("a", date(2026, 1, 15), 23)])
    b = forecast_of("b", date(2026, 1, 15), 20)
    both = pl.concat([a, b])
    common = {r["method"]: r for r in scoring.score(both, flat_prices, common=True).iter_rows(named=True)}
    assert common["a"]["days"] == 1 and common["a"]["mae"] == pytest.approx(3.0) and common["b"]["mae"] == pytest.approx(0.0)
    own = {r["method"]: r for r in scoring.score(both, flat_prices, common=False).iter_rows(named=True)}
    assert own["a"]["days"] == 2 and own["a"]["mae"] == pytest.approx(2.0) and own["b"]["days"] == 1


def test_a_forecast_with_an_hour_missing_does_not_count_that_day(flat_prices):
    partial = forecast_of("mine", date(2026, 1, 15), 23).head(20)
    assert scoring.score(pl.concat([partial, forecast_of("mine", date(2026, 1, 14), 11)]), flat_prices, common=False)["days"].to_list() == [1]


def test_the_period_cuts_by_delivery_day(flat_prices):
    f = pl.concat([forecast_of("mine", date(2026, 1, 14), 11), forecast_of("mine", date(2026, 1, 15), 23)])
    late = scoring.score(f, flat_prices, common=False, first=date(2026, 1, 15))
    assert late["days"].to_list() == [1] and late["mae"].to_list() == [pytest.approx(3.0)]
    early = scoring.score(f, flat_prices, common=False, last=date(2026, 1, 14))
    assert early["mae"].to_list() == [pytest.approx(1.0)]
    assert scoring.AFTER_WEIGHTS == date(2026, 10, 16)


def test_a_naive_benchmark_never_reads_a_price_published_after_the_issue(hourly):
    # The price is the row number, so a benchmark's value tells which hour it read.
    prices = hourly(datetime(2025, 9, 1, tzinfo=UTC), datetime(2026, 12, 31, 22, tzinfo=UTC))
    hour_of = dict(zip(prices["price"].to_list(), prices["time_utc"].to_list(), strict=True))
    days = harness.days_between(date(2025, 11, 1), date(2026, 12, 1))  # both clock changes are in it
    for method, lag in scoring.BENCHMARKS.items():
        naive = scoring.naive(prices, days, lag, method)
        assert naive.height == sum(len(rule.hours_of_day(d)) for d in days)  # no hour is lost
        read = naive.with_columns(pl.col("value").replace_strict(hour_of, return_dtype=rule.UTC_US).alias("read"))
        assert read.filter(rule.known_from(pl.col("read")) > pl.col("issue_time_utc")).is_empty()


def test_the_last_hour_of_a_25_hour_day_reads_two_days_back(hourly):
    # 24 hours before the 25th hour is the delivery day's own first hour: not published at the issue.
    prices = hourly(datetime(2025, 9, 1, tzinfo=UTC), datetime(2026, 12, 31, 22, tzinfo=UTC))
    at = dict(zip(prices["time_utc"].to_list(), prices["price"].to_list(), strict=True))
    naive = scoring.naive(prices, [date(2026, 10, 25)], 24, "naive_yesterday").sort("target_time_utc")
    hours = naive["target_time_utc"].to_list()
    assert len(hours) == 25
    assert naive["value"].to_list() == [at[h - timedelta(hours=24)] for h in hours[:-1]] + [at[hours[-1] - timedelta(hours=48)]]


def test_a_naive_hour_without_its_lagged_price_has_no_row(flat_prices):
    assert scoring.naive(flat_prices, [date(2026, 1, 5)], 168, "naive_lastweek").is_empty()  # the table starts 1 January
