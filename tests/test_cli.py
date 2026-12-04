from datetime import UTC, date, datetime

import polars as pl
import pytest

from backtestlab import cli, harness, prices, rule
from conftest import daily_pattern, make_hourly

MODEL = "def forecast(history, hours, tables):\n    return [60.0] * len(hours)\n"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A working folder with fetched prices through 20 January 2026 (local) and a model file."""
    monkeypatch.chdir(tmp_path)
    table = make_hourly(datetime(2025, 11, 1, tzinfo=UTC), datetime(2026, 1, 20, 22, tzinfo=UTC), daily_pattern)
    (tmp_path / "data").mkdir()
    table.write_parquet(tmp_path / "data" / "prices.parquet")
    (tmp_path / "mine.py").write_text(MODEL)
    return tmp_path


def test_run_writes_the_forecast_file_and_prints_the_score(home, capsys):
    assert cli.main(["run", "mine.py:forecast", "--from", "2026-01-10", "--to", "2026-01-15"]) == 0
    f = pl.read_parquet(home / "runs" / "predictions-mine.parquet")
    assert f.height == 6 * 24 and f["method"].unique().to_list() == ["mine"]
    out = capsys.readouterr().out
    assert "mine" in out and "naive_lastweek" in out and "naive_yesterday" in out
    assert "6 days" in out


def test_run_ends_on_the_last_day_the_rule_allows(home, capsys):
    # Prices end with 20 January, so on the 20th at 11:30 the forecast of the 21st can be made; the 22nd cannot.
    assert cli.main(["run", "mine.py:forecast", "--from", "2026-01-18"]) == 0
    f = pl.read_parquet(home / "runs" / "predictions-mine.parquet")
    last = f["target_time_utc"].max().astimezone(rule.ZONE).date()
    assert last == date(2026, 1, 21)
    assert "4 days forecast" in capsys.readouterr().out


def test_run_takes_a_name_and_a_label(home):
    cli.main(["run", "mine.py:forecast", "--name", "flat60", "--label", "Flat at 60", "--from", "2026-01-15", "--to", "2026-01-15"])
    assert (home / "runs" / "predictions-flat60.parquet").exists()
    assert '"name": "Flat at 60"' in (home / "runs" / "runs.json").read_text()


def test_score_before_fetch_says_to_fetch_and_returns_2(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["score"]) == 2
    err = capsys.readouterr().err
    assert 'run "lab fetch" first' in err and "Traceback" not in err


def test_run_with_an_unknown_model_says_so_and_returns_2(home, capsys):
    assert cli.main(["run", "mine.py:nope"]) == 2
    assert "no function 'nope'" in capsys.readouterr().err


def test_a_bad_input_file_stops_the_run_before_the_first_day(home, capsys):
    (home / "inputs").mkdir()
    (home / "inputs" / "weather.csv").write_text("time_utc,wind\n2026-01-15T00:00:00+00:00,7.5\n")
    assert cli.main(["run", "mine.py:forecast", "--from", "2026-01-15", "--to", "2026-01-15"]) == 2
    assert "weather.csv: column 'known_utc' is missing" in capsys.readouterr().err
    assert not (home / "runs").exists()


def test_score_prints_both_periods_and_the_days_scored(home, capsys):
    cli.main(["run", "mine.py:forecast", "--from", "2026-01-10", "--to", "2026-01-15"])
    capsys.readouterr()
    assert cli.main(["score"]) == 0
    out = capsys.readouterr().out
    assert "All days" in out and "6 days" in out and "mine" in out
    assert "From 2026-10-16" in out and "no day scored" in out


def test_score_reads_results_and_runs(home, capsys):
    run = harness.run(lambda h, hours, t: [1.0] * len(hours), "committed", prices.load(), [date(2026, 1, 15)])
    harness.write(run, home / "results", "committed", "A committed example")
    cli.main(["run", "mine.py:forecast", "--from", "2026-01-15", "--to", "2026-01-15"])
    capsys.readouterr()
    cli.main(["score"])
    out = capsys.readouterr().out
    assert "committed" in out and "mine" in out


def test_fetch_prints_what_it_has(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    table = make_hourly(datetime(2025, 11, 1, tzinfo=UTC), datetime(2025, 11, 2, 22, tzinfo=UTC))
    asked = []
    monkeypatch.setattr(prices, "update", lambda path, start: asked.append((path, start)) or table)
    assert cli.main(["fetch", "--from", "2025-11-01"]) == 0
    assert asked == [(prices.DEFAULT_PATH, date(2025, 11, 1))]
    out = capsys.readouterr().out
    assert "47 hours" in out and "2025-11-01" in out and "SMARD" in out


def test_ui_starts_streamlit_on_this_machine_only(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.subprocess, "call", lambda args, **kw: calls.append(args) or 0)
    assert cli.main(["ui"]) == 0
    args = calls[0]
    assert "streamlit" in args and "run" in args and args[args.index("--server.address") + 1] == "127.0.0.1"
    assert args[args.index("--browser.gatherUsageStats") + 1] == "false"
    assert args[args.index("run") + 1].endswith("lab/app.py")


def test_run_does_not_go_past_the_last_day_the_rule_allows(home, capsys):
    # Prices end with 20 January: the 21st is the last day a day-ahead forecast can be made for.
    assert cli.main(["run", "mine.py:forecast", "--from", "2026-01-18", "--to", "2026-02-15"]) == 0
    f = pl.read_parquet(home / "runs" / "predictions-mine.parquet")
    assert f["target_time_utc"].max().astimezone(rule.ZONE).date() == date(2026, 1, 21)
    assert "2026-01-21 is the last day" in capsys.readouterr().out


def test_a_range_without_a_day_says_so(home, capsys):
    assert cli.main(["run", "mine.py:forecast", "--from", "2026-03-01"]) == 2
    assert "no delivery day" in capsys.readouterr().err
    assert cli.main(["run", "mine.py:forecast", "--from", "2026-01-15", "--to", "2026-01-10"]) == 2
    assert not (home / "runs").exists()


def test_a_model_that_fails_from_the_first_day_stops_with_its_traceback(home, capsys):
    (home / "broken.py").write_text("def forecast(history, hours, tables):\n    return [1 / 0 for _ in hours]\n")
    assert cli.main(["run", "broken.py:forecast", "--from", "2025-12-01", "--to", "2026-01-15"]) == 1
    err = capsys.readouterr().err
    assert "Traceback" in err and "ZeroDivisionError" in err and "broken.py" in err
    assert "each of the first 3 days" in err
    assert not (home / "runs").exists()


def test_skipped_days_are_summed_up_by_reason(home, capsys):
    (home / "moody.py").write_text(
        "def forecast(history, hours, tables):\n"
        "    if 5 <= hours[0].day <= 14:\n"
        "        raise RuntimeError('no coffee')\n"
        "    return [60.0] * len(hours)\n")
    assert cli.main(["run", "moody.py:forecast", "--from", "2026-01-01", "--to", "2026-01-20"]) == 0
    out, err = capsys.readouterr()
    assert out.count("no coffee") == 1 and "10 days" in out and "RuntimeError: no coffee" in out
    assert "no coffee" not in err  # and not a second time through the log
