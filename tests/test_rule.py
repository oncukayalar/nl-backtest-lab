from datetime import UTC, date, datetime, timedelta

import polars as pl

from backtestlab import rule


def test_hours_of_a_normal_day():
    h = rule.hours_of_day(date(2026, 1, 15))
    assert len(h) == 24
    assert h[0] == datetime(2026, 1, 14, 23, tzinfo=UTC)
    assert h[-1] == datetime(2026, 1, 15, 22, tzinfo=UTC)


def test_hours_of_the_clock_change_days():
    assert len(rule.hours_of_day(date(2026, 3, 29))) == 23
    assert len(rule.hours_of_day(date(2026, 10, 25))) == 25


def test_issue_instant_is_1130_local_the_day_before():
    assert rule.issue_instant(date(2026, 1, 15)) == datetime(2026, 1, 14, 10, 30, tzinfo=UTC)
    assert rule.issue_instant(date(2026, 7, 15)) == datetime(2026, 7, 14, 9, 30, tzinfo=UTC)


def test_a_price_is_known_from_1300_the_day_before():
    # 2026-01-14 23:00 UTC is the first hour of 15 January in Amsterdam: known from 14 January 13:00 there.
    df = pl.DataFrame({"t": [datetime(2026, 1, 14, 23, tzinfo=UTC)]}, schema={"t": rule.UTC_US})
    assert df.select(rule.known_from(pl.col("t"))).item() == datetime(2026, 1, 14, 12, 0, tzinfo=UTC)
    # In summer 13:00 in Amsterdam is 11:00 UTC.
    df = pl.DataFrame({"t": [datetime(2026, 7, 15, 10, tzinfo=UTC)]}, schema={"t": rule.UTC_US})
    assert df.select(rule.known_from(pl.col("t"))).item() == datetime(2026, 7, 14, 11, 0, tzinfo=UTC)


def test_visible_ends_with_the_last_hour_of_the_day_before_delivery(hourly):
    prices = hourly(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 20, tzinfo=UTC))
    v = rule.visible(prices, rule.issue_instant(date(2026, 1, 15)))
    assert v.columns == ["time_utc", "price"]
    assert v["time_utc"].max() == datetime(2026, 1, 14, 22, tzinfo=UTC)  # the last hour of 14 January there
    assert v["time_utc"].min() == datetime(2026, 1, 1, tzinfo=UTC)


def test_visible_keeps_a_gap_as_null_rows(hourly):
    prices = hourly(datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 1, 20, tzinfo=UTC))
    prices = prices.filter(pl.col("time_utc").dt.date() != date(2026, 1, 10))
    v = rule.visible(prices, rule.issue_instant(date(2026, 1, 15)))
    assert v.height == (v["time_utc"].max() - v["time_utc"].min()) // timedelta(hours=1) + 1
    assert v["price"].null_count() == 24
    assert v["time_utc"].is_sorted()
