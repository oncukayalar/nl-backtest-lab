"""The Dutch day-ahead price, from SMARD, cached on your own disk.

SMARD is the electricity market portal of the German regulator (Bundesnetzagentur). Its series
256 is the hourly day-ahead price of the Netherlands in EUR/MWh. No key, no account. The data is
published in files of one week each:

    index   https://www.smard.de/app/chart_data/256/DE/index_hour.json     {"timestamps": [ms, ...]}
    a week  https://www.smard.de/app/chart_data/256/DE/256_DE_hour_<ms>.json  {"series": [[ms, value], ...]}

Credit: Bundesnetzagentur | SMARD.de. The prices are fetched to `data/prices.parquet`, a folder
git ignores: this repository holds no price data.

For another bidding zone change `SERIES` (4169 is Germany/Luxembourg, 4996 Belgium, 254 France).
For another source, write a function that returns the same two columns: `time_utc`, `price`.
"""

from __future__ import annotations

import hashlib
import os
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import polars as pl

from backtestlab.rule import UTC_US

SERIES = "256"  # the Netherlands
REGION = "DE"  # SMARD files every market series under this region
BASE = "https://www.smard.de/app/chart_data"
DEFAULT_START = date(2024, 11, 1)
DEFAULT_PATH = Path("data/prices.parquet")
PAUSE = 0.15  # seconds between two requests
WEEK_MS = 7 * 24 * 3600 * 1000
SCHEMA = {"time_utc": UTC_US, "price": pl.Float64}


def new_client() -> httpx.Client:
    return httpx.Client(timeout=30.0, headers={"User-Agent": "nl-backtest-lab"})


def parse(answer: dict) -> pl.DataFrame:
    """One week file as `time_utc`, `price`. An hour SMARD has no value for is left out."""
    rows = [(ms, value) for ms, value in answer["series"] if value is not None]
    frame = pl.DataFrame(rows, schema={"ms": pl.Int64, "price": pl.Float64}, orient="row")
    time_utc = pl.from_epoch("ms", time_unit="ms").dt.replace_time_zone("UTC").cast(UTC_US).alias("time_utc")
    return frame.select(time_utc, "price")


def fetch(start: date, client: httpx.Client, sleep=time.sleep) -> pl.DataFrame:
    """Every hour SMARD has from the week that holds `start` on."""
    start_ms = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp() * 1000)
    index = client.get(f"{BASE}/{SERIES}/{REGION}/index_hour.json")
    index.raise_for_status()
    weeks = [pl.DataFrame(schema=SCHEMA)]
    for ms in index.json()["timestamps"]:
        if ms + WEEK_MS <= start_ms:
            continue
        answer = client.get(f"{BASE}/{SERIES}/{REGION}/{SERIES}_{REGION}_hour_{ms}.json")
        answer.raise_for_status()
        weeks.append(parse(answer.json()))
        sleep(PAUSE)
    return pl.concat(weeks).unique("time_utc", keep="last").sort("time_utc")


def update(path: Path = DEFAULT_PATH, start: date = DEFAULT_START, client: httpx.Client | None = None,
           sleep=time.sleep) -> pl.DataFrame:
    """Fetch what is new and merge it into the file at `path`.

    With a file there, only the week it ends in and the later ones are asked; a fetched hour
    replaces the stored one (SMARD can revise a value). The file is written beside itself and
    renamed, so a fetch that fails half way leaves the old file whole.
    """
    cached = pl.read_parquet(path) if path.exists() else pl.DataFrame(schema=SCHEMA)
    since = start if cached.is_empty() else max(start, cached["time_utc"].max().date() - timedelta(days=1))
    own_client = client is None
    client = client or new_client()
    try:
        fresh = fetch(since, client, sleep)
    finally:
        if own_client:
            client.close()
    merged = pl.concat([cached, fresh]).unique("time_utc", keep="last").sort("time_utc")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    try:
        merged.write_parquet(part)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return merged


def load(path: Path = DEFAULT_PATH) -> pl.DataFrame:
    """The fetched prices: `time_utc`, `price`."""
    if not path.exists():
        raise FileNotFoundError(f'no prices yet at {path}: run "lab fetch" first')
    table = pl.read_parquet(path)
    return table.select(pl.col("time_utc").cast(UTC_US), pl.col("price").cast(pl.Float64)).sort("time_utc")


def table_hash(prices: pl.DataFrame) -> str:
    """A fingerprint of a price table: the same for the same hours and prices (to the cent), in any row order."""
    digest = hashlib.sha256()
    for t, price in prices.sort("time_utc").select("time_utc", "price").iter_rows():
        digest.update(f"{t.isoformat()} {price:.2f}\n".encode())
    return digest.hexdigest()
