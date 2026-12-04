"""The command line: `lab fetch`, `lab run`, `lab score`, `lab ui`.

Everything is read from and written to the folder you run it in:

    data/prices.parquet   the fetched prices            (lab fetch)
    runs/                 your own runs                 (lab run)
    results/              the two examples' forecasts   (in the repository)
    inputs/               your own input tables         (optional)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import traceback
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from backtestlab import harness, inputs, prices, rule, scoring

RUNS, RESULTS = Path("runs"), Path("results")
FIRST_DAY = date(2025, 11, 1)
GIVE_UP_AFTER = 3  # a model that fails on each of the first days is stopped: a bug, not days to skip
APP = Path(__file__).resolve().parents[2] / "lab" / "app.py"


class Stop(Exception):
    """Something the reader can fix: said in one sentence, without a traceback."""


def _or_stop(load, *args):
    try:
        return load(*args)
    except (FileNotFoundError, ValueError) as e:
        raise Stop(str(e)) from None


def default_name(model: str) -> str:
    """`backtestlab.models.lgbm_lags:forecast` and `my/lgbm_lags.py:forecast` are both `lgbm-lags`."""
    module = model.rpartition(":")[0].removesuffix(".py").replace("/", ".")
    return module.rsplit(".", 1)[-1].replace("_", "-")


def last_day_allowed(table: pl.DataFrame) -> date:
    """The last delivery day whose forecast can be made: the day after the last whole day of prices."""
    last_hour = table.drop_nulls("price")["time_utc"].max()
    day = last_hour.astimezone(rule.ZONE).date()
    whole = last_hour == rule.hours_of_day(day)[-1]
    return day + timedelta(days=1) if whole else day


def stored_forecasts() -> pl.DataFrame:
    """Every forecast file of `results` and `runs`. A run of yours replaces an example of the same name."""
    files = [f for folder in (RESULTS, RUNS) if folder.is_dir() for f in sorted(folder.glob("predictions-*.parquet"))]
    frames = [pl.read_parquet(f).select(harness.COLUMNS).cast(harness.SCHEMA) for f in files]
    if not frames:
        return pl.DataFrame(schema=harness.SCHEMA)
    return pl.concat(frames).unique(["method", "target_time_utc"], keep="last", maintain_order=True)


def table_text(scores: pl.DataFrame) -> str:
    if scores.is_empty():
        return "  no day scored"
    width = max(len(m) for m in scores["method"]) + 2
    lines = [f"  {'run':<{width}}{'days':>6}{'MAE':>9}{'rMAE':>8}"]
    for r in scores.iter_rows(named=True):
        rmae = "" if r["rmae"] is None else f"{r['rmae']:.2f}"
        lines.append(f"  {r['method']:<{width}}{r['days']:>6}{r['mae']:>9.2f}{rmae:>8}")
    return "\n".join(lines)


def print_scores(forecasts: pl.DataFrame, table: pl.DataFrame, first: date | None, last: date | None,
                 common: bool) -> None:
    after = scoring.AFTER_WEIGHTS
    periods = [("All days", first), (f"From {after} (after the Timestral weights)", after)]
    for title, start in periods:
        start = max(filter(None, (first, start)), default=None)
        scores = scoring.score(forecasts, table, common=common, first=start, last=last)
        days = "" if scores.is_empty() or not common else f": {scores['days'].max()} days, the days every run has"
        print(f"\n{title}{days}\n{table_text(scores)}")
    print("\nMAE in EUR/MWh. rMAE: MAE over the MAE of the same hour a week earlier, on the same hours.")


def fetch(args) -> int:
    table = prices.update(prices.DEFAULT_PATH, args.start)
    first, last = table["time_utc"].min(), table["time_utc"].max()
    print(f"{table.height} hours of the Dutch day-ahead price, {first:%Y-%m-%d %H:%M} to {last:%Y-%m-%d %H:%M} UTC,"
          f" in {prices.DEFAULT_PATH}")
    print("Source: SMARD, series 256. Credit: Bundesnetzagentur | SMARD.de")
    return 0


def run(args) -> int:
    model = _or_stop(harness.load_model, args.model)
    table = _or_stop(prices.load)
    tables = _or_stop(inputs.load)
    name = args.name or default_name(args.model)
    if args.device:
        os.environ["LAB_DEVICE"] = args.device
    last = last_day_allowed(table)
    if args.end and args.end > last:
        print(f"{last} is the last day a day-ahead forecast can be made for with the fetched prices:"
              " the run ends there")
    days = harness.days_between(args.start, min(args.end or last, last))
    if not days:
        raise Stop(f"no delivery day from {args.start} to {min(args.end or last, last)}: the fetched prices allow"
                   f" forecasts through {last}")
    with_inputs = f", inputs: {', '.join(tables)}" if tables else ""
    print(f"{name}: {len(days)} delivery days, {days[0]} to {days[-1]}{with_inputs}")

    def progress(day: date) -> None:
        done = (day - days[0]).days + 1
        if done % 30 == 0 and done < len(days):
            print(f"  {done} of {len(days)} days", flush=True)

    try:
        result = harness.run(model, name, table, days, tables, progress, give_up_after=GIVE_UP_AFTER)
    except harness.ModelFailed as e:
        if e.__cause__ is not None:
            traceback.print_exception(e.__cause__)
        print(f"{e}. Nothing was saved.", file=sys.stderr)
        return 1
    path = harness.write(result, args.out, name, args.label or name)
    print(f"{len(days) - len(result.skipped)} days forecast, {len(result.skipped)} skipped, saved to {path}")
    reasons: dict[str, list[date]] = {}
    for day, why in result.skipped:
        reasons.setdefault(why, []).append(day)
    for why, skipped in reasons.items():
        span = f"{skipped[0]}" if len(skipped) == 1 else f"{len(skipped)} days, {skipped[0]} to {skipped[-1]}"
        print(f"  skipped {span}: {why}")
    print_scores(scoring.with_benchmarks(result.forecasts, table), table, None, None, common=True)
    return 0


def score(args) -> int:
    table = _or_stop(prices.load)
    forecasts = stored_forecasts()
    if forecasts.is_empty():
        print('no forecast files in results/ or runs/ yet: make one with "lab run"')
        return 0
    print_scores(scoring.with_benchmarks(forecasts, table), table, args.start, args.end, common=not args.own_days)
    return 0


def ui(args) -> int:
    command = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.address", "127.0.0.1",
               "--browser.gatherUsageStats", "false"]
    return subprocess.call(command, env={**os.environ, "LAB_ROOT": str(Path.cwd())})


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lab", description="A walk-forward backtest of the Dutch day-ahead price.")
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download the prices (no key needed)")
    f.add_argument("--from", dest="start", type=date.fromisoformat, default=prices.DEFAULT_START)
    f.set_defaults(do=fetch)

    r = sub.add_parser("run", help="backtest a model: module:function or path/to/file.py:function")
    r.add_argument("model")
    r.add_argument("--name", help="short name of the run (default: the module's name)")
    r.add_argument("--label", help="the name the Lab shows")
    r.add_argument("--from", dest="start", type=date.fromisoformat, default=FIRST_DAY, help="first delivery day")
    r.add_argument("--to", dest="end", type=date.fromisoformat, help="last delivery day (default: the last possible)")
    r.add_argument("--out", type=Path, default=RUNS, help="folder for the forecast file")
    r.add_argument("--device", choices=["cpu", "cuda"], help="for a model that can use a GPU")
    r.set_defaults(do=run)

    s = sub.add_parser("score", help="score every run in results/ and runs/")
    s.add_argument("--from", dest="start", type=date.fromisoformat)
    s.add_argument("--to", dest="end", type=date.fromisoformat)
    s.add_argument("--own-days", action="store_true", help="each run on its own days, not on the common days")
    s.set_defaults(do=score)

    u = sub.add_parser("ui", help="open the Lab in your browser (this machine only)")
    u.set_defaults(do=ui)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.do(args)
    except Stop as e:  # a missing price file, a bad input table, an unknown model
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
