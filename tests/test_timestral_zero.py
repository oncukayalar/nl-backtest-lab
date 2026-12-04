import builtins
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from backtestlab import rule
from backtestlab.models import timestral_zero
from conftest import make_hourly


class Stub:
    """Stands in for the model: records its call, answers with 0, 1, 2, ... as the median."""

    def __init__(self):
        self.calls = []

    def forecast(self, context, prediction_length, **options):
        self.calls.append((context, prediction_length, options))
        return SimpleNamespace(median=np.arange(prediction_length, dtype=np.float32).reshape(1, 1, -1))


@pytest.fixture
def history():
    full = make_hourly(datetime(2024, 11, 1, tzinfo=UTC), datetime(2026, 1, 20, tzinfo=UTC))
    return rule.visible(full, rule.issue_instant(date(2026, 1, 15)))


def test_the_context_is_the_last_8192_hours_with_nan_for_a_gap(history):
    hole = history["time_utc"][-10]
    holed = history.with_columns(pl.when(pl.col("time_utc") == hole).then(None).otherwise(pl.col("price")).alias("price"))
    context = timestral_zero.context(holed)
    assert context.dtype == np.float32 and context.shape == (8192,)
    assert np.isnan(context[-10]) and np.isnan(context).sum() == 1
    assert context[-1] == history["price"][-1]
    assert timestral_zero.context(history.tail(100)).shape == (100,)


def test_the_horizon_is_the_days_hours_and_the_call_does_not_clamp_at_zero(history):
    stub, hours = Stub(), rule.hours_of_day(date(2026, 1, 15))
    values = timestral_zero.forecast_with(stub, history, hours)
    context, horizon, options = stub.calls[0]
    assert horizon == 24 and options == {"clip_nonnegative": False}
    assert values == [float(i) for i in range(24)] and all(isinstance(v, float) for v in values)


def test_a_history_that_ends_a_day_early_gets_a_longer_horizon_and_the_last_hours_are_returned(history):
    stub, hours = Stub(), rule.hours_of_day(date(2026, 1, 15))
    short = history.filter(pl.col("time_utc") < hours[0] - timedelta(hours=24))
    values = timestral_zero.forecast_with(stub, short, hours)
    assert stub.calls[0][1] == 48
    assert values == [float(i) for i in range(24, 48)]


def test_a_history_with_no_known_price_is_refused():
    empty = pl.DataFrame(schema={"time_utc": rule.UTC_US, "price": pl.Float64})
    with pytest.raises(ValueError, match="no known price"):
        timestral_zero.forecast_with(Stub(), empty, rule.hours_of_day(date(2026, 1, 15)))


def test_without_the_extra_the_message_says_how_to_install_it(monkeypatch):
    real_import = builtins.__import__

    def no_timestral(name, *args, **kwargs):
        if name.split(".")[0] in ("timestral", "torch", "huggingface_hub"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_timestral)
    timestral_zero.load.cache_clear()
    with pytest.raises(RuntimeError, match='uv sync --extra timestral'):
        timestral_zero.load("cpu")


def test_the_device_comes_from_the_environment(history, monkeypatch):
    asked = []
    stub = Stub()
    monkeypatch.setattr(timestral_zero, "load", lambda device: asked.append(device) or stub)
    monkeypatch.delenv("LAB_DEVICE", raising=False)
    timestral_zero.forecast(history, rule.hours_of_day(date(2026, 1, 15)), {})
    monkeypatch.setenv("LAB_DEVICE", "cuda")
    timestral_zero.forecast(history, rule.hours_of_day(date(2026, 1, 15)), {})
    assert asked == ["cpu", "cuda"]


@pytest.mark.real_timestral
def test_the_real_model_gives_24_finite_values(history):
    timestral_zero.load.cache_clear()
    values = timestral_zero.forecast(history, rule.hours_of_day(date(2026, 1, 15)), {})
    assert len(values) == 24 and all(np.isfinite(values))
