"""Scores for the Lab. Pure functions on polars frames; no Streamlit here.

A scored frame has one row per (run, target hour): `run`, `target_time_utc`, `value` (the
forecast), `actual`, `lastweek` (the actual 168 hours earlier, null when the prices lack it).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl
from scipy import stats

from backtestlab import harness, scoring

AMS = "Europe/Amsterdam"
_ERR = pl.col("value") - pl.col("actual")
_DAY = pl.col("target_time_utc").dt.convert_time_zone(AMS).dt.date()

BENCH_LW, BENCH_Y = "Benchmark · same hour last week", "Benchmark · same hour yesterday"


def scored(forecasts: dict[str, pl.DataFrame], prices: pl.DataFrame, lastweek: bool, yesterday: bool,
           lo: date, hi: date, common: bool) -> pl.DataFrame:
    """The runs joined with the actual prices, on whole delivery days: the frame every view reads.

    `forecasts` is {run name: its forecast rows}. The two naive benchmarks are added over the same
    days when asked for. As on the command line (`backtestlab.scoring`), a day counts for a run
    only with a forecast and an actual for every hour of it; with `common`, only the days every
    run has.
    """
    if not forecasts:
        return pl.DataFrame()
    parts = [df.select("issue_time_utc", "target_time_utc", pl.lit(harness.TARGET).alias("target"),
                       pl.lit(name).alias("method"), "value").cast(harness.SCHEMA) for name, df in forecasts.items()]
    frame = pl.concat(parts).filter(_DAY.is_between(lo, hi))
    days = frame.select(_DAY.alias("day")).unique().sort("day")["day"].to_list()
    if lastweek:
        frame = pl.concat([frame, scoring.naive(prices, days, 168, BENCH_LW)])
    if yesterday:
        frame = pl.concat([frame, scoring.naive(prices, days, 24, BENCH_Y)])
    week_before = prices.select((pl.col("time_utc") + timedelta(hours=168)).alias("target_time_utc"),
                                pl.col("price").alias("lastweek"))
    rows = scoring.complete_days(frame, prices, common).join(week_before, on="target_time_utc", how="left")
    return rows.select(pl.col("method").alias("run"), "target_time_utc", "value", "actual", "lastweek")


def dedupe_latest(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """One forecast per (run, target hour): the one with the latest issue time."""
    keys = [c for c in ("run", "target_time_utc") if c in df.columns]
    out = df.sort("issue_time_utc", nulls_last=False).unique(subset=keys, keep="last", maintain_order=True)
    return out, df.height - out.height


def common_hours(df: pl.DataFrame) -> pl.DataFrame:
    """Only the target hours that every run of `df` has."""
    runs = df["run"].n_unique()
    keep = df.group_by("target_time_utc").agg(pl.col("run").n_unique().alias("_n")).filter(pl.col("_n") == runs)
    return df.join(keep.select("target_time_utc"), on="target_time_utc", how="semi")


def score(df: pl.DataFrame) -> pl.DataFrame:
    """MAE, RMSE, bias, rMAE (Lago et al. 2021: over the weekly naive, on the hours it exists)."""
    has_lw = pl.col("lastweek").is_not_null()
    return (
        df.group_by("run")
        .agg(
            _ERR.abs().mean().alias("mae"),
            (_ERR**2).mean().sqrt().alias("rmse"),
            _ERR.mean().alias("bias"),
            (_ERR.abs().filter(has_lw).mean() / (pl.col("lastweek") - pl.col("actual")).abs().filter(has_lw).mean()).alias("rmae"),
            pl.len().alias("hours"),
            _DAY.n_unique().alias("days"),
        )
        .sort("mae")
    )


def top_runs(scores: pl.DataFrame, n: int, coverage: float = 0.9) -> tuple[pl.DataFrame, int, int]:
    """The `n` best rows of `scores` (one row a run, with `mae` and `days`) by MAE, among the runs
    that have at least `coverage` of the days of the run with the most days: a run scored on a few
    days does not rank beside runs scored on the whole period. Returns (those rows, best first, equal
    scores in the order given; how many runs were left out for too few days; the most days)."""
    if scores.height == 0:
        return scores, 0, 0
    longest = int(scores["days"].max())
    enough = scores.filter(pl.col("days") >= coverage * longest)
    return enough.sort("mae", maintain_order=True).head(n), scores.height - enough.height, longest


def daily(df: pl.DataFrame) -> pl.DataFrame:
    """MAE per run and Amsterdam day of the target hour."""
    return df.group_by("run", _DAY.alias("day")).agg(_ERR.abs().mean().alias("mae"), pl.len().alias("hours")).sort("run", "day")


def rolling(daily_mae: pl.DataFrame, window: int) -> pl.DataFrame:
    """Mean of the daily MAE over the last `window` days with a score, per run."""
    return daily_mae.sort("run", "day").with_columns(
        pl.col("mae").rolling_mean(window_size=window, min_samples=max(1, window // 2)).over("run").alias("mae_roll"))


def profile(df: pl.DataFrame, by: str) -> pl.DataFrame:
    """MAE per run by `hour` (Amsterdam), `weekday` (1 = Monday) or `month`."""
    local = pl.col("target_time_utc").dt.convert_time_zone(AMS)
    key = {"hour": local.dt.hour(), "weekday": local.dt.weekday(), "month": local.dt.month()}[by]
    return df.group_by("run", key.alias(by)).agg(_ERR.abs().mean().alias("mae"), pl.len().alias("hours")).sort("run", by)


def regimes(df: pl.DataFrame) -> pl.DataFrame:
    """MAE per run in three price regimes: negative, normal, spike (above the 95th percentile)."""
    p95 = df["actual"].quantile(0.95, interpolation="linear")
    regime = (pl.when(pl.col("actual") < 0).then(pl.lit("negative"))
              .when(pl.col("actual") > p95).then(pl.lit("spike")).otherwise(pl.lit("normal")))
    return df.group_by("run", regime.alias("regime")).agg(_ERR.abs().mean().alias("mae"), pl.len().alias("hours"))


@dataclass(frozen=True)
class DMResult:
    statistic: float
    p_value: float
    days: int
    mean_diff: float  # mean daily MAE of A minus that of B, EUR/MWh
    better: str | None  # "A", "B" or None at the 5 % level


def diebold_mariano(loss_a, loss_b, lag: int = 7, level: float = 0.05) -> DMResult:
    """Two-sided DM test on daily losses: Newey-West variance (Bartlett, `lag`), HLN correction
    for a one-day horizon, Student t with T-1 degrees of freedom."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    t = d.size
    mean = float(d.mean()) if t else 0.0
    centred = d - mean
    gamma = [float(centred[k:] @ centred[: t - k]) / t for k in range(min(lag, t - 1) + 1)] if t else [0.0]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, len(gamma)))
    if t < 3 or var <= 0:
        return DMResult(0.0, 1.0, t, mean, None)
    stat = mean / np.sqrt(var / t) * np.sqrt((t - 1) / t)
    p = float(2 * stats.t.sf(abs(stat), df=t - 1))
    better = None if p >= level else ("A" if stat < 0 else "B")
    return DMResult(float(stat), p, t, mean, better)
