"""The committed results of the two examples: whole, honest, and the ones `snapshot.json` describes."""

import json
from pathlib import Path

import polars as pl
import pytest

from backtestlab import harness, rule

RESULTS = Path(__file__).resolve().parents[1] / "results"
EXAMPLES = ("lgbm-lags", "timestral-zero")


def test_the_snapshot_says_when_and_from_what_the_results_were_made():
    snap = json.loads((RESULTS / "snapshot.json").read_text())
    assert set(snap) >= {"fetched", "prices_hash", "first_day", "last_day", "scores"}
    assert len(snap["prices_hash"]) == 64
    for period in ("all_days", "after_weights"):
        assert snap["scores"][period]["days"] > 0
        assert set(snap["scores"][period]["runs"]) == {*EXAMPLES, "naive_lastweek", "naive_yesterday"}


@pytest.mark.parametrize("name", EXAMPLES)
def test_the_committed_results_are_whole(name):
    f = pl.read_parquet(RESULTS / f"predictions-{name}.parquet")
    assert f.columns == list(harness.COLUMNS) and f.schema == harness.SCHEMA
    assert f["method"].unique().to_list() == [name]
    assert f["value"].is_finite().all() and f["target_time_utc"].is_unique().all()
    assert f.height > 300 * 24
    # Every forecast was issued at 11:30 Amsterdam time on the day before its delivery day.
    local = f.with_columns(
        pl.col("target_time_utc").dt.convert_time_zone(rule.ZONE.key).dt.date().alias("day"),
        pl.col("issue_time_utc").dt.convert_time_zone(rule.ZONE.key).alias("issued"),
    )
    assert (local["issued"].dt.date() == local["day"].dt.offset_by("-1d")).all()
    assert (local["issued"].dt.strftime("%H:%M") == "11:30").all()


def test_the_runs_have_plain_names():
    body = json.loads((RESULTS / "runs.json").read_text())
    assert body["experiment"] == "The two examples"
    assert {e["match"] for e in body["runs"]} == {f"predictions-{n}.parquet" for n in EXAMPLES}
