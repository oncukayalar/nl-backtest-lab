"""The rule: what a forecast may know.

The day-ahead auction for a delivery day D closes at 12:00 on the day before. A forecast that is
of any use is made before that. This module fixes three things and nothing else:

    a delivery day     a calendar day in Europe/Amsterdam: 24 hours, 23 or 25 on a clock change
    the issue instant  11:30 Amsterdam time on D - 1
    known from         the price of an hour of day X is published at 13:00 on X - 1

So at the issue of D the last known price is the last hour of D - 1. The harness applies the rule
(`visible`), not the model: a model is handed the cut table and never the data file.

For another market, change the three settings below.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import polars as pl

ZONE = ZoneInfo("Europe/Amsterdam")
ISSUE_TIME = time(11, 30)  # on the day before delivery
PUBLISH_TIME = time(13, 0)  # on the day before the day a price is about

UTC_US = pl.Datetime("us", "UTC")
HOUR = timedelta(hours=1)


def _utc(day: date, at: time) -> datetime:
    """A wall-clock time of a local day, in UTC."""
    return datetime.combine(day, at, tzinfo=ZONE).astimezone(UTC)


def hours_of_day(day: date) -> list[datetime]:
    """The hours of the local day `day`, as UTC instants."""
    first, end = _utc(day, time(0)), _utc(day + timedelta(days=1), time(0))
    return [first + i * HOUR for i in range(int((end - first) / HOUR))]


def issue_instant(day: date) -> datetime:
    """When the forecast of delivery day `day` is made: 11:30 local on the day before."""
    return _utc(day - timedelta(days=1), ISSUE_TIME)


def known_from(time_utc: pl.Expr) -> pl.Expr:
    """The instant the price of each hour is published: 13:00 local on the day before its local day."""
    local_day = time_utc.dt.convert_time_zone(ZONE.key).dt.date()
    published = local_day.dt.offset_by("-1d").dt.combine(PUBLISH_TIME).dt.replace_time_zone(ZONE.key)
    return published.dt.convert_time_zone("UTC").dt.cast_time_unit("us")


def visible(prices: pl.DataFrame, issue_utc: datetime) -> pl.DataFrame:
    """The prices known at `issue_utc`, as a regular hourly table: `time_utc`, `price`.

    Every hour from the first row through the last known one is a row. An hour the source does
    not have is a row with a null price: "not known", never filled in.
    """
    known = (
        prices.select(pl.col("time_utc").cast(UTC_US), pl.col("price").cast(pl.Float64))
        .filter(known_from(pl.col("time_utc")) <= issue_utc)
        .unique("time_utc", keep="last")
        .sort("time_utc")
    )
    if known.is_empty():
        return known
    grid = pl.DataFrame(
        {"time_utc": pl.datetime_range(known["time_utc"][0], known["time_utc"][-1], "1h", time_unit="us", eager=True)}
    )
    return grid.join(known, on="time_utc", how="left").sort("time_utc")
