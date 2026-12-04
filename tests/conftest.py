"""Helpers shared by the tests. No test needs the network, model weights or a GPU."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from backtestlab import rule


def make_hourly(first: datetime, last: datetime, price=None) -> pl.DataFrame:
    """Every hour from `first` through `last` (UTC). `price(i, t)` gives the value; default: the row number."""
    n = int((last - first) / timedelta(hours=1)) + 1
    times = [first + timedelta(hours=i) for i in range(n)]
    values = [float(i) if price is None else float(price(i, t)) for i, t in enumerate(times)]
    return pl.DataFrame({"time_utc": times, "price": values}, schema={"time_utc": rule.UTC_US, "price": pl.Float64})


def daily_pattern(i: int, t: datetime) -> float:
    """A price that repeats every day: a morning and an evening peak."""
    return 60.0 + 25.0 * math.sin((t.hour - 6) / 24 * 2 * math.pi) + 10.0 * math.sin(t.hour / 12 * 2 * math.pi)


@pytest.fixture
def hourly():
    return make_hourly


@pytest.fixture
def prices_2026() -> pl.DataFrame:
    """A year and a half of synthetic prices: late 2025 through 2026, a daily pattern plus a slow drift."""
    return make_hourly(
        datetime(2025, 9, 1, tzinfo=UTC), datetime(2026, 12, 31, 22, tzinfo=UTC),
        lambda i, t: daily_pattern(i, t) + 0.002 * i,
    )
