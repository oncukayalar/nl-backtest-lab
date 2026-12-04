"""The README is part of the product: its pictures exist, its commands work, its numbers are the results'."""

import json
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from backtestlab import cli, harness, rule
from conftest import daily_pattern, make_hourly

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
PARTS = ["Quick start", "The rule", "The two examples", "The Lab", "Add your own model", "Use your own data",
         "What this is not", "Credits and licences"]


def part(title: str) -> str:
    """The text of one `## ` part of the README."""
    start = README.index(f"## {title}")
    following = README.find("\n## ", start + 1)
    return README[start: following if following != -1 else len(README)]


def python_block(text: str) -> str:
    return re.search(r"```python\n(.*?)```", text, re.S).group(1)


@pytest.fixture
def prices_table():
    return make_hourly(datetime(2025, 11, 1, tzinfo=UTC), datetime(2026, 3, 31, 22, tzinfo=UTC), daily_pattern)


def test_the_readme_has_its_parts_in_order():
    found = re.findall(r"^## (.+)$", README, re.M)
    assert found == PARTS


def test_every_picture_the_readme_shows_is_in_the_repository():
    pictures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", README)
    assert len(pictures) >= 7  # the overview, the rule, five tabs
    assert [p for p in pictures if not (ROOT / p).is_file()] == []
    assert all(p.startswith("docs/img/") for p in pictures)


def test_every_command_of_the_readme_is_a_command_of_the_cli():
    commands = set(re.findall(r"^(?:uv run )?lab (\w+)", "\n".join(re.findall(r"```(?:bash|sh)?\n(.*?)```", README, re.S)), re.M))
    known = set(cli.parser()._subparsers._group_actions[0].choices)
    assert commands and commands <= known
    assert commands >= {"fetch", "ui", "run", "score"}


def test_the_readme_numbers_are_the_snapshots():
    snap = json.loads((ROOT / "results" / "snapshot.json").read_text())
    table = part("The two examples")
    for period in ("all_days", "after_weights"):
        assert f"{snap['scores'][period]['days']} days" in table
        for scores in snap["scores"][period]["runs"].values():
            assert f"{scores['mae']:.2f}" in table and f"{scores['rmae']:.2f}" in table
    assert snap["first_day"] in table and snap["last_day"] in table


def test_the_readme_example_model_runs(prices_table, tmp_path):
    (tmp_path / "my_model.py").write_text(python_block(part("Add your own model")))
    model = harness.load_model(f"{tmp_path / 'my_model.py'}:forecast")
    days = harness.days_between(date(2026, 3, 27), date(2026, 3, 31))  # with the 23-hour day
    run = harness.run(model, "mine", prices_table, days)
    assert run.skipped == [] and run.forecasts.height == 4 * 24 + 23


def test_the_readme_example_with_own_data_runs(prices_table, tmp_path):
    (tmp_path / "wind_model.py").write_text(python_block(part("Use your own data")))
    model = harness.load_model(f"{tmp_path / 'wind_model.py'}:forecast")
    first = datetime(2026, 1, 1, tzinfo=UTC)
    weather = pl.DataFrame(
        [(first + timedelta(hours=h), first + timedelta(hours=h - 30), 6.0) for h in range(24 * 40)],
        schema={"time_utc": rule.UTC_US, "known_utc": rule.UTC_US, "wind_speed": pl.Float64}, orient="row")
    run = harness.run(model, "wind", prices_table, harness.days_between(date(2026, 1, 20), date(2026, 1, 22)),
                      tables={"weather": weather})
    assert run.skipped == [] and run.forecasts.height == 72


def test_the_readme_names_its_sources_and_the_leak_test():
    assert "Bundesnetzagentur | SMARD.de" in README and "Mistral AI" in README
    assert "tests/test_harness.py" in README and (ROOT / "tests" / "test_harness.py").is_file()
    assert "https://oncukayalar.github.io/nl-forecast/" in README
    assert "2026-10-15" in part("What this is not")


def test_the_repository_does_not_promise_more_than_it_does():
    """The harness prevents a leak by accident. A model that opens the price file itself can still cheat: say so."""
    assert "leak-proof" not in (ROOT / "pyproject.toml").read_text()
    assert "cannot read" not in (ROOT / "docs" / "img" / "rule.svg").read_text()
    assert "cannot read the future" not in (ROOT / "src" / "backtestlab" / "harness.py").read_text()
    honest = part("What this is not")
    assert "by accident" in honest and "data/prices.parquet" in honest
