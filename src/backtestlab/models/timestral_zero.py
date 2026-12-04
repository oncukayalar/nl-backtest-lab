"""Example 2: Timestral, zero-shot, on the price history alone.

Timestral (Mistral AI, Timestral-209M) is a pretrained time series model. Nothing is trained
here: the model is handed the known prices and asked for the next day. No weather, no calendar,
no other input.

It is an optional extra (PyTorch for the CPU and Mistral's package, about 1 GB):

    uv sync --extra timestral
    uv run lab run backtestlab.models.timestral_zero:forecast

The weights (about 0.8 GB) are downloaded from Hugging Face on the first run. A forecast takes
well under a second on a CPU. Read the model's own licence before you use it for more than a
look: https://huggingface.co/mistralai/Timestral-209M

One caveat for any pretrained model: its weights are of 2026-10-15. Delivery days before that
may have been in its training data. `lab score` therefore also prints the days after.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from functools import cache

import numpy as np
import polars as pl

REPO = "mistralai/Timestral-209M"
REVISION = "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"  # the weights of 2026-10-15
WEIGHT_FILES = ["config.json", "model.safetensors"]
CONTEXT_HOURS = 8192  # about eleven months of history
MAX_HORIZON_HOURS = 168
HOUR = timedelta(hours=1)


@cache
def load(device: str = "cpu"):
    """The model at the pinned revision. Downloaded once, then read from the local cache."""
    try:
        from huggingface_hub import snapshot_download
        from timestral import TimestralForecaster
    except ImportError:
        raise RuntimeError('Timestral is an optional extra: run "uv sync --extra timestral"') from None
    path = snapshot_download(REPO, revision=REVISION, allow_patterns=WEIGHT_FILES)
    return TimestralForecaster.from_pretrained(path, device=device)


def context(history: pl.DataFrame) -> np.ndarray:
    """The last `CONTEXT_HOURS` prices as float32. An hour without a price is NaN: "not known"."""
    return history["price"].tail(CONTEXT_HOURS).to_numpy().astype(np.float32)


def forecast_with(model, history: pl.DataFrame, hours: list[datetime]) -> list[float]:
    """The model's median for `hours`.

    The model forecasts from the hour after the last known price. Normally that is the first hour
    of the delivery day; after a gap in the data the horizon is longer and its last hours are the
    day's.
    """
    known = history.drop_nulls("price")
    if known.is_empty():
        raise ValueError("no known price to forecast from")
    history = history.filter(pl.col("time_utc") <= known["time_utc"][-1])
    horizon = int((hours[-1] - history["time_utc"][-1]) / HOUR)
    if not len(hours) <= horizon <= MAX_HORIZON_HOURS:
        raise ValueError(f"the last known price is {horizon - len(hours)} hours before the delivery day")
    out = model.forecast(context(history), prediction_length=horizon, clip_nonnegative=False)  # prices can be negative
    median = out.median.detach().cpu().numpy() if hasattr(out.median, "detach") else np.asarray(out.median)
    return [float(v) for v in median.reshape(-1)[-len(hours):]]


def forecast(history: pl.DataFrame, hours: list[datetime], tables: dict[str, pl.DataFrame]) -> list[float]:
    """One value per hour of the delivery day. `tables` is not used. `LAB_DEVICE=cuda` uses a GPU."""
    return forecast_with(load(os.environ.get("LAB_DEVICE", "cpu")), history, hours)
