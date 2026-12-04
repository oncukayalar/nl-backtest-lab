import hashlib
from datetime import UTC, date, datetime, timedelta

import httpx
import polars as pl
import pytest

from backtestlab import prices

WEEK = 7 * 24 * 3600 * 1000
W1 = int(datetime(2024, 11, 3, 23, tzinfo=UTC).timestamp() * 1000)  # a Monday 00:00 in Berlin
WEEKS = [W1, W1 + WEEK, W1 + 2 * WEEK]


def week_file(start_ms: int, value: float, hours: int = 168) -> dict:
    return {"series": [[start_ms + i * 3600 * 1000, value + i] for i in range(hours)]}


class Smard:
    """A stand-in for SMARD: an index of three weeks and their files. Counts what is asked."""

    def __init__(self, values=(100.0, 200.0, 300.0), fail_on: int | None = None):
        self.values, self.fail_on, self.asked = dict(zip(WEEKS, values, strict=True)), fail_on, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("index_hour.json"):
            return httpx.Response(200, json={"timestamps": WEEKS})
        ms = int(path.rsplit("_", 1)[1].removesuffix(".json"))
        self.asked.append(ms)
        if self.fail_on is not None and len(self.asked) == self.fail_on:
            raise httpx.ConnectError("down")
        return httpx.Response(200, json=week_file(ms, self.values[ms]))

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def no_sleep(_):
    pass


def test_parse_drops_nulls_and_reads_milliseconds():
    df = prices.parse({"series": [[1730674800000, 81.5], [1730678400000, None]]})
    assert df.rows() == [(datetime(2024, 11, 3, 23, tzinfo=UTC), 81.5)]
    assert df.schema == {"time_utc": pl.Datetime("us", "UTC"), "price": pl.Float64}


def test_fetch_asks_only_the_weeks_from_start():
    smard = Smard()
    df = prices.fetch(date(2024, 11, 12), smard.client(), sleep=no_sleep)  # inside the second week
    assert smard.asked == WEEKS[1:]
    assert df.height == 2 * 168 and df["time_utc"].is_sorted()


def test_update_merges_and_a_new_value_replaces_the_cached_one(tmp_path):
    path = tmp_path / "data" / "prices.parquet"
    prices.update(path, date(2024, 11, 1), client=Smard().client(), sleep=no_sleep)
    df = prices.update(path, date(2024, 11, 1), client=Smard(values=(100.0, 200.0, 999.0)).client(), sleep=no_sleep)
    assert df.height == 3 * 168 and df["time_utc"].is_unique().all()
    assert df.filter(pl.col("time_utc") == datetime.fromtimestamp(WEEKS[2] / 1000, UTC))["price"].item() == 999.0
    assert pl.read_parquet(path).equals(df)


def test_update_goes_on_from_the_cache(tmp_path):
    path = tmp_path / "prices.parquet"
    prices.update(path, date(2024, 11, 1), client=Smard().client(), sleep=no_sleep)
    smard = Smard()
    prices.update(path, date(2024, 11, 1), client=smard.client(), sleep=no_sleep)
    assert smard.asked == WEEKS[2:]  # the week the cache ends in, nothing before it


def test_a_failed_fetch_leaves_the_cache_as_it_was(tmp_path):
    path = tmp_path / "prices.parquet"
    prices.update(path, date(2024, 11, 1), client=Smard().client(), sleep=no_sleep)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(httpx.ConnectError):
        prices.update(path, date(2024, 11, 1), client=Smard(values=(1.0, 2.0, 3.0), fail_on=1).client(), sleep=no_sleep)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert [p.name for p in tmp_path.iterdir()] == ["prices.parquet"]  # no half-written file left


def test_load_without_a_file_says_to_fetch(tmp_path):
    with pytest.raises(FileNotFoundError, match='run "lab fetch" first'):
        prices.load(tmp_path / "x.parquet")


def test_table_hash_is_stable_under_row_order():
    a = prices.parse(week_file(W1, 50.0, hours=30))
    assert prices.table_hash(a) == prices.table_hash(a.sort("time_utc", descending=True))
    assert prices.table_hash(a) != prices.table_hash(a.with_columns(pl.col("price") + 1))
    assert len(prices.table_hash(a)) == 64


def test_a_week_that_ends_before_start_is_not_asked():
    smard = Smard()
    prices.fetch(date(2024, 11, 3) + timedelta(days=30), smard.client(), sleep=no_sleep)
    assert smard.asked == []
