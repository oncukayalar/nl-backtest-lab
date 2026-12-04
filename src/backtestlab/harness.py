"""The harness: one forecast a day, and the model sees only what was known.

A model is one function:

    def forecast(history, hours, tables):
        ...
        return values

    history   the prices known at the issue instant: a polars table `time_utc`, `price`, one row
              an hour, a null price where the source has none
    hours     the hours of the delivery day to forecast, as UTC instants (24, or 23 / 25)
    tables    your own inputs, cut by the same rule: {file name: table}; empty when you have none
    values    one number per hour

`run` walks through the delivery days in order. For each it cuts the price table and the inputs
at that day's issue instant (`rule.visible`, `inputs.visible`) and calls the model with the
result. The model is never handed the full table or a path to it, so it does not see the future
by accident. (A model that opens the price file on disk itself can still cheat. The harness
prevents mistakes, not fraud.)

A day the model fails on is skipped and named; the run goes on. A model that fails on each of
the first days stops the run instead: that is a bug to fix, not a day to skip.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from backtestlab import inputs, rule

log = logging.getLogger(__name__)

Model = Callable[[pl.DataFrame, list[datetime], dict[str, pl.DataFrame]], Sequence[float]]

TARGET = "da_price"
COLUMNS = ("issue_time_utc", "target_time_utc", "target", "method", "value")
SCHEMA = {
    "issue_time_utc": rule.UTC_US, "target_time_utc": rule.UTC_US,
    "target": pl.String, "method": pl.String, "value": pl.Float64,
}


class ModelFailed(Exception):
    """The model failed on each of the first days of a run. Its own error, if any, is the cause."""


@dataclass
class Run:
    forecasts: pl.DataFrame  # COLUMNS
    skipped: list[tuple[date, str]]  # (delivery day, why)


def days_between(first: date, last: date) -> list[date]:
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def load_model(spec: str) -> Model:
    """A model function from `package.module:function` or `path/to/file.py:function`."""
    where, sep, name = spec.rpartition(":")
    if not sep or not where or not name:
        raise ValueError(f"model '{spec}': write it as module:function or path/to/file.py:function")
    if where.endswith(".py"):
        file = Path(where)
        if not file.is_file():
            raise ValueError(f"model '{spec}': no file {file}")
        module_spec = importlib.util.spec_from_file_location(file.stem, file)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(where)
        except ModuleNotFoundError as e:
            if e.name != where and not where.startswith(f"{e.name}."):
                raise  # the module exists and one of its own imports is missing: show that
            raise ValueError(f"model '{spec}': no module '{where}'") from None
    if not callable(getattr(module, name, None)):
        raise ValueError(f"model '{spec}': no function '{name}' in {where}")
    return getattr(module, name)


def _problem(values: list, hours: list[datetime]) -> str | None:
    if len(values) != len(hours):
        return f"returned {len(values)} values for {len(hours)} hours"
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return "returned a value that is not a finite number"
    return None


def run(model: Model, name: str, prices: pl.DataFrame, days: Sequence[date],
        tables: dict[str, pl.DataFrame] | None = None, progress: Callable[[date], None] | None = None,
        give_up_after: int = 0) -> Run:
    """Forecast every day of `days` with `model`, each from what was known at its issue instant.

    With `give_up_after`, a model that fails on each of the first that many days raises
    `ModelFailed` (from the model's own error) instead of going on to skip every day.
    """
    frames, skipped, first_error = [], [], None
    for day in days:
        hours, issue = rule.hours_of_day(day), rule.issue_instant(day)
        history = rule.visible(prices, issue)
        seen = inputs.visible(tables or {}, issue)
        try:
            values = [v.item() if hasattr(v, "item") else v for v in model(history, hours, seen)]
            problem = _problem(values, hours)
        except Exception as e:  # noqa: BLE001 - any failure of a model costs its day, not the run
            problem = f"{type(e).__name__}: {e}"
            first_error = first_error or e
        if problem:
            log.info("%s skipped: %s", day, problem)
            skipped.append((day, problem))
            if not frames and len(skipped) == give_up_after:
                why = skipped[0][1]
                raise ModelFailed(f"the model failed on each of the first {give_up_after} days: {why}") from first_error
        else:
            frames.append(pl.DataFrame(
                {"issue_time_utc": [issue] * len(hours), "target_time_utc": hours, "target": TARGET,
                 "method": name, "value": [float(v) for v in values]}, schema=SCHEMA))
        if progress:
            progress(day)
    forecasts = pl.concat(frames) if frames else pl.DataFrame(schema=SCHEMA)
    return Run(forecasts, skipped)


def write(run: Run, folder: Path, name: str, label: str) -> Path:
    """Save a run where the Lab finds it: `predictions-<name>.parquet`, and its plain name in `runs.json`."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"predictions-{name}.parquet"
    run.forecasts.write_parquet(path)
    described = folder / "runs.json"
    body = json.loads(described.read_text()) if described.exists() else {"experiment": "My runs", "runs": []}
    body["runs"] = [e for e in body["runs"] if e.get("match") != path.name] + [{"match": path.name, "name": label}]
    described.write_text(json.dumps(body, indent=1, ensure_ascii=False) + "\n")
    return path
