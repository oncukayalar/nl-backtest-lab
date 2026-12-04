"""Finds the runs the Lab can show: the forecast files of `results/` and `runs/`.

A forecast file is a parquet file `predictions-<name>.parquet` with the columns `issue_time_utc`,
`target_time_utc`, `target`, `method`, `value` (what `lab run` writes). A folder's `runs.json`
gives a file its plain name:

    {"experiment": "My runs", "runs": [{"match": "predictions-mine.parquet", "name": "My model"}]}
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path

import polars as pl

COLUMNS = ("issue_time_utc", "target_time_utc", "target", "method", "value")
FOLDERS = ("results", "runs")


@dataclass(frozen=True)
class Run:
    key: str  # folder/file · method
    name: str  # the plain name of runs.json, else the file's
    experiment: str
    path: str
    method: str
    rows: int


def _described(folder: Path, skipped: list[tuple[str, str]]) -> dict:
    path = folder / "runs.json"
    if not path.exists():
        return {}
    try:
        body = json.loads(path.read_text())
        if not isinstance(body, dict) or not isinstance(body.get("runs", []), list):
            raise TypeError("not an object with a list `runs`")
        return body
    except Exception as e:  # noqa: BLE001 - a broken description is reported, the runs stay listed
        skipped.append((str(path), f"unreadable runs.json: {type(e).__name__}"))
        return {}


def scan(root: Path) -> tuple[list[Run], list[tuple[str, str]]]:
    """Every run under `root/results` and `root/runs`, and the files that could not be read."""
    runs, skipped = [], []
    for folder in (root / f for f in FOLDERS):
        if not folder.is_dir():
            continue
        body = _described(folder, skipped)
        for path in sorted(folder.glob("predictions-*.parquet")):
            try:
                schema = pl.read_parquet_schema(path)
                missing = [c for c in COLUMNS if c not in schema]
                if missing:
                    raise ValueError(f"no column {', '.join(missing)}")
                counts = pl.scan_parquet(path).group_by("method").agg(pl.len().alias("rows")).collect().sort("method")
            except Exception as e:  # noqa: BLE001 - one bad file does not hide the others
                skipped.append((str(path), f"{type(e).__name__}: {e}"))
                continue
            entry = next((e for e in body.get("runs", []) if isinstance(e, dict)
                          and fnmatch.fnmatchcase(path.name, str(e.get("match", "")))), {})
            plain = str(entry.get("name") or path.stem.removeprefix("predictions-"))
            for method, rows in counts.iter_rows():
                name = plain if counts.height == 1 else f"{plain} · {method}"
                runs.append(Run(f"{folder.name}/{path.name} · {method}", name,
                                str(body.get("experiment") or folder.name), str(path), method, rows))
    names = [r.name for r in runs]
    return [r if names.count(r.name) == 1 else Run(r.key, f"{r.name} · {Path(r.path).parent.name}", r.experiment,
                                                   r.path, r.method, r.rows) for r in runs], skipped


def load(run: Run) -> pl.DataFrame:
    """A run's forecasts: one row per target hour, the latest issue when an hour has several."""
    df = pl.read_parquet(run.path).filter(pl.col("method") == run.method)
    return df.sort("issue_time_utc").unique("target_time_utc", keep="last").sort("target_time_utc")
