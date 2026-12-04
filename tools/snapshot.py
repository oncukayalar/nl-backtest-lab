"""Write `results/snapshot.json`: when the examples' results were made, from which prices, and their scores.

Run it from the repository folder after `lab fetch` and the two `lab run ... --out results`:

    uv run python tools/snapshot.py
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from backtestlab import harness, prices, rule, scoring

RESULTS = Path("results")
PERIODS = {"all_days": None, "after_weights": scoring.AFTER_WEIGHTS}


def main() -> None:
    table = prices.load()
    files = sorted(RESULTS.glob("predictions-*.parquet"))
    forecasts = pl.concat([pl.read_parquet(f).cast(harness.SCHEMA) for f in files])
    days = forecasts.select(pl.col("target_time_utc").dt.convert_time_zone(rule.ZONE.key).dt.date().alias("day"))["day"]
    scores = {}
    for period, first in PERIODS.items():
        rows = scoring.score(scoring.with_benchmarks(forecasts, table), table, common=True, first=first)
        scores[period] = {
            "days": int(rows["days"].max()),
            "runs": {r["method"]: {"mae": round(r["mae"], 2), "rmae": round(r["rmae"], 2)}
                     for r in rows.iter_rows(named=True)},
        }
    snapshot = {
        "fetched": datetime.now(UTC).date().isoformat(),
        "source": "SMARD series 256 (Bundesnetzagentur | SMARD.de)",
        "prices_hash": prices.table_hash(table),
        "first_day": days.min().isoformat(),
        "last_day": days.max().isoformat(),
        "after_weights_from": scoring.AFTER_WEIGHTS.isoformat(),
        "scores": scores,
    }
    (RESULTS / "snapshot.json").write_text(json.dumps(snapshot, indent=1) + "\n")
    print(json.dumps(snapshot, indent=1))


if __name__ == "__main__":
    main()
