import sys
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from backtestlab import harness, scoring
from conftest import daily_pattern, make_hourly

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lab"))

import catalogue  # noqa: E402
import metrics  # noqa: E402

TABS = ["Leaderboard", "Over time", "Error profile", "Forecast vs actual", "Head-to-head"]


def noisy(i: int, t: datetime) -> float:
    return daily_pattern(i, t) + 7.0 * ((i * 37) % 11 - 5) / 5 + (15.0 if t.weekday() >= 5 else 0.0)


@pytest.fixture
def prices_table():
    return make_hourly(datetime(2025, 11, 1, tzinfo=UTC), datetime(2026, 1, 31, 22, tzinfo=UTC), noisy)


@pytest.fixture
def root(tmp_path, prices_table, monkeypatch):
    """A folder as a reader has it after `lab fetch`: prices, two committed examples, one run of their own."""
    (tmp_path / "data").mkdir()
    prices_table.write_parquet(tmp_path / "data" / "prices.parquet")
    days = harness.days_between(date(2025, 12, 1), date(2026, 1, 25))
    flat = harness.run(lambda h, hours, t: [60.0] * len(hours), "flat", prices_table, days)
    last = harness.run(lambda h, hours, t: [h["price"][-1]] * len(hours), "last", prices_table, days)
    harness.write(flat, tmp_path / "results", "flat", "A flat line at 60")
    harness.write(last, tmp_path / "results", "last", "The last known price")
    mine = harness.run(lambda h, hours, t: [70.0] * len(hours), "mine", prices_table, days[:20])
    harness.write(mine, tmp_path / "runs", "mine", "My own model")
    monkeypatch.setenv("LAB_ROOT", str(tmp_path))
    return tmp_path


def app() -> AppTest:
    return AppTest.from_file(str(ROOT / "lab" / "app.py"), default_timeout=120)


def test_the_lab_starts_on_the_fixture_without_an_exception(root):
    at = app().run()
    assert not at.exception, at.exception
    assert [t.label.split(": ")[-1] for t in at.tabs] == TABS


def test_without_prices_the_lab_says_to_fetch(root):
    (root / "data" / "prices.parquet").unlink()
    at = app().run()
    assert not at.exception
    assert any("lab fetch" in i.value for i in at.info)
    assert len(at.tabs) == 0


def test_without_any_run_the_lab_says_how_to_make_one(root):
    for f in [*root.glob("results/*"), *root.glob("runs/*")]:
        f.unlink()
    at = app().run()
    assert not at.exception
    assert any("lab run" in i.value for i in at.info)


def test_after_the_fetch_a_reload_shows_the_lab(root, prices_table):
    (root / "data" / "prices.parquet").unlink()
    assert any("lab fetch" in i.value for i in app().run().info)
    prices_table.write_parquet(root / "data" / "prices.parquet")
    at = app().run()  # a reload of the page
    assert not at.exception and len(at.tabs) == 5


def test_a_new_run_is_there_on_a_reload(root, prices_table):
    assert any(c.value.startswith("3 runs") for c in app().run().sidebar.caption)
    more = harness.run(lambda h, hours, t: [80.0] * len(hours), "more", prices_table, harness.days_between(date(2025, 12, 1), date(2025, 12, 5)))
    harness.write(more, root / "runs", "more", "One more")
    assert any(c.value.startswith("4 runs") for c in app().run().sidebar.caption)


def test_the_leaderboard_lists_the_runs_by_their_plain_names_and_both_benchmarks(root):
    at = app().run()
    benchmarks = {"Benchmark · same hour last week", "Benchmark · same hour yesterday"}
    # "Top runs of the period" is on: the run with 20 of the 56 days does not rank beside the whole ones.
    assert set(at.dataframe[0].value["run"].tolist()) == {"A flat line at 60", "The last known price"} | benchmarks
    assert any("1 left out" in c.value for c in at.sidebar.caption)
    at.sidebar.toggle(key="top").set_value(False).run()  # by hand: every run is offered and the first three are picked
    assert not at.exception
    assert set(at.dataframe[0].value["run"].tolist()) == {"A flat line at 60", "The last known price", "My own model"} | benchmarks


def test_a_benchmark_can_be_switched_off(root):
    at = app().run()
    at.sidebar.toggle(key="lastweek").set_value(False).run()
    assert not at.exception
    assert "Benchmark · same hour last week" not in at.dataframe[0].value["run"].tolist()


def test_the_catalogue_reads_names_from_runs_json_and_reports_a_bad_file(root):
    (root / "runs" / "predictions-broken.parquet").write_text("not parquet")
    pl.DataFrame({"a": [1]}).write_parquet(root / "runs" / "predictions-other.parquet")
    runs, skipped = catalogue.scan(root)
    assert sorted(r.name for r in runs) == ["A flat line at 60", "My own model", "The last known price"]
    assert {r.experiment for r in runs} == {"My runs"}
    assert sorted(Path(p).name for p, _ in skipped) == ["predictions-broken.parquet", "predictions-other.parquet"]
    assert any("no column" in why for _, why in skipped)


def test_the_labs_scores_equal_the_command_lines(root, prices_table):
    runs, _ = catalogue.scan(root)
    forecasts = {r.name: catalogue.load(r) for r in runs}
    scored = metrics.scored(forecasts, prices_table, lastweek=True, yesterday=True, lo=date(2000, 1, 1), hi=date(2100, 1, 1), common=True)
    lab = {r["run"]: r for r in metrics.score(scored).iter_rows(named=True)}

    stored = pl.concat([pl.read_parquet(f) for f in sorted(root.glob("r*/predictions-*.parquet"))])
    cli = {r["method"]: r for r in scoring.score(scoring.with_benchmarks(stored, prices_table), prices_table).iter_rows(named=True)}
    pairs = {"A flat line at 60": "flat", "The last known price": "last", "My own model": "mine",
             "Benchmark · same hour last week": "naive_lastweek", "Benchmark · same hour yesterday": "naive_yesterday"}
    for name, method in pairs.items():
        assert lab[name]["mae"] == pytest.approx(cli[method]["mae"], abs=1e-9)
        assert lab[name]["rmae"] == pytest.approx(cli[method]["rmae"], abs=1e-9)
        assert lab[name]["days"] == cli[method]["days"] == 20  # the days every run has


def test_the_lab_asks_nothing_outside_this_machine():
    """No web address and no absolute home path in the Lab's code or its settings: it loads nothing from outside."""
    words = ["http", "googleapis", "/home/"]
    files = [*ROOT.glob("lab/*.py"), ROOT / ".streamlit" / "config.toml"]
    text = "\n".join(p.read_text().lower() for p in files)
    assert [w for w in words if w in text] == []
