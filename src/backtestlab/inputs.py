"""Your own inputs: extra tables for a model, under the same rule as the price.

Put a `.parquet` or `.csv` file in the `inputs` folder. Two columns are required:

    time_utc    the hour a value is about
    known_utc   the instant it was published

Every other column is yours. At each issue the harness keeps the rows published at or before the
issue instant, and of several rows about one hour the one published last (the newest weather run,
the latest revision). The model gets them as a dictionary by file name: `tables["weather"]`.

The backtest is as honest as your `known_utc`. A weather forecast stamped with the hour it is
about, not the hour its run came out, leaks the future as surely as reading tomorrow's price.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

from backtestlab.rule import UTC_US

REQUIRED = ("time_utc", "known_utc")
DEFAULT_FOLDER = Path("inputs")


def _read(file: Path) -> pl.DataFrame:
    table = pl.read_parquet(file) if file.suffix == ".parquet" else pl.read_csv(file, try_parse_dates=True)
    for col in REQUIRED:
        if col not in table.columns:
            raise ValueError(f"{file.name}: column '{col}' is missing")
        dtype = table.schema[col]
        if not isinstance(dtype, pl.Datetime) or dtype.time_zone is None:
            hint = "write times like 2026-01-15T00:00:00+00:00"
            raise ValueError(f"{file.name}: column '{col}' has no time zone ({hint})")
    return table.with_columns(pl.col(c).dt.convert_time_zone("UTC").cast(UTC_US) for c in REQUIRED)


def load(folder: Path = DEFAULT_FOLDER) -> dict[str, pl.DataFrame]:
    """Every table of the folder, by file name without its ending. No folder, no inputs."""
    if not folder.is_dir():
        return {}
    files = sorted(f for f in folder.iterdir() if f.suffix in (".parquet", ".csv"))
    return {f.stem: _read(f) for f in files}


def visible(tables: dict[str, pl.DataFrame], issue_utc: datetime) -> dict[str, pl.DataFrame]:
    """Each table as known at `issue_utc`: published by then, and per hour the row published last."""
    return {
        name: table.filter(pl.col("known_utc") <= issue_utc)
        .sort("known_utc")
        .unique("time_utc", keep="last")
        .sort("time_utc")
        for name, table in tables.items()
    }
