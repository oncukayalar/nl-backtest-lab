"""Scoring: mean absolute error on whole delivery days, against two naive benchmarks.

    MAE     the mean of |forecast - actual| over the scored hours, in EUR/MWh
    rMAE    MAE over the MAE of "the same hour a week earlier" on the same hours (Lago et al.
            2021). Below 1 beats that benchmark.

A delivery day counts for a run only when the run has a forecast and the source has an actual
price for every hour of it. By default the runs are compared on their common days: the days
every one of them has.

The two naive benchmarks need no model: the price of the same hour yesterday, and of the same
hour a week earlier. They follow the rule too. On a 25-hour day the hour 24 hours before the last
one is the delivery day's own first hour, not yet published at the issue: for such an hour the
benchmark reads one day further back.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

import polars as pl

from backtestlab import rule
from backtestlab.harness import SCHEMA, TARGET

YESTERDAY, LASTWEEK = "naive_yesterday", "naive_lastweek"
BENCHMARKS = {YESTERDAY: 24, LASTWEEK: 168}
AFTER_WEIGHTS = date(2026, 10, 16)  # the first delivery day after the Timestral weights (2026-10-15)

_DAY = pl.col("target_time_utc").dt.convert_time_zone(rule.ZONE.key).dt.date().alias("day")


def naive(prices: pl.DataFrame, days: Sequence[date], lag_hours: int, method: str) -> pl.DataFrame:
    """The price `lag_hours` before each hour of `days`, as a forecast. No lagged price, no row.

    Where that price is not published at the issue instant, the one 24 hours earlier is read.
    """
    rows = [(rule.issue_instant(day), hour) for day in days for hour in rule.hours_of_day(day)]
    if not rows:
        return pl.DataFrame(schema=SCHEMA)
    wanted = pl.DataFrame(rows, schema={"issue_time_utc": rule.UTC_US, "target_time_utc": rule.UTC_US}, orient="row")
    back = pl.col("target_time_utc") - timedelta(hours=lag_hours)
    published = rule.known_from(back) <= pl.col("issue_time_utc")
    wanted = wanted.with_columns(pl.when(published).then(back).otherwise(back - timedelta(hours=24)).alias("time_utc"))
    out = wanted.join(prices.select("time_utc", pl.col("price").alias("value")), on="time_utc").drop_nulls("value")
    return out.select("issue_time_utc", "target_time_utc", pl.lit(TARGET).alias("target"),
                      pl.lit(method).alias("method"), "value").cast(SCHEMA)


def with_benchmarks(forecasts: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    """The forecasts, and both naive benchmarks over the same delivery days."""
    days = forecasts.select(_DAY).unique().sort("day")["day"].to_list()
    return pl.concat([forecasts.cast(SCHEMA), *(naive(prices, days, lag, name) for name, lag in BENCHMARKS.items())])


def complete_days(forecasts: pl.DataFrame, prices: pl.DataFrame, common: bool = True) -> pl.DataFrame:
    """The forecast rows of the (run, day) pairs that can be scored, with `day` and `actual`.

    A pair counts when the run has a forecast and the source an actual for every hour of the day.
    With `common`, only the days every run has.
    """
    actual = prices.select(pl.col("time_utc").alias("target_time_utc"), pl.col("price").alias("actual"))
    rows = forecasts.join(actual, on="target_time_utc").drop_nulls(["value", "actual"]).with_columns(_DAY)
    days = rows["day"].unique().to_list()
    hours = pl.DataFrame({"day": days, "hours": [len(rule.hours_of_day(d)) for d in days]},
                         schema={"day": pl.Date, "hours": pl.UInt32})
    counted = rows.group_by("method", "day").agg(pl.len().alias("n")).join(hours, on="day")
    whole = counted.filter(pl.col("n") == pl.col("hours")).select("method", "day")
    if common:
        runs = forecasts["method"].n_unique()
        shared = whole.group_by("day").agg(pl.len().alias("n")).filter(pl.col("n") == runs).select("day")
        whole = whole.join(shared, on="day")
    return rows.join(whole, on=["method", "day"])


def score(forecasts: pl.DataFrame, prices: pl.DataFrame, common: bool = True,
          first: date | None = None, last: date | None = None) -> pl.DataFrame:
    """One row a run: `method`, `days`, `mae`, `rmae`; the best first.

    `first` and `last` cut by delivery day. `rmae` is null when the forecasts hold no
    `naive_lastweek` run (add it with `with_benchmarks`).
    """
    rows = forecasts.with_columns(_DAY)
    if first:
        rows = rows.filter(pl.col("day") >= first)
    if last:
        rows = rows.filter(pl.col("day") <= last)
    rows = complete_days(rows.drop("day"), prices, common)
    rows = rows.with_columns((pl.col("value") - pl.col("actual")).abs().alias("err"))
    base = rows.filter(pl.col("method") == LASTWEEK).select("target_time_utc", pl.col("err").alias("base"))
    rows = rows.join(base, on="target_time_utc", how="left")
    return (
        rows.group_by("method")
        .agg(pl.col("day").n_unique().alias("days"), pl.col("err").mean().alias("mae"),
             (pl.col("err").filter(pl.col("base").is_not_null()).mean() / pl.col("base").mean()).alias("rmae"))
        .sort("mae", "method")
    )
