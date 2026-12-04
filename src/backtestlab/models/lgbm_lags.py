"""Example 1: LightGBM on two columns, the price 24 and 48 hours before.

Deliberately plain, so it is easy to read and easy to beat. It is fitted again for every delivery
day, on every hour known at that day's issue instant.

Things to add first if you want to improve it: the hour of the day and the day of the week, the
price a week before (`lag_168`), the mean of the day before, a weather forecast from your own
`inputs` folder.

Run it:  uv run lab run backtestlab.models.lgbm_lags:forecast
"""

from __future__ import annotations

from datetime import datetime, timedelta

import lightgbm as lgb
import polars as pl

LAGS = (24, 48)  # hours
# The mean absolute error as the objective, LightGBM's defaults otherwise. One thread and a fixed
# seed, so two runs give the same forecasts.
PARAMS = {"objective": "l1", "seed": 0, "num_threads": 1, "deterministic": True, "force_row_wise": True,
          "verbosity": -1}
ROUNDS = 100


def features(history: pl.DataFrame, hours: list[datetime]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The training rows (`lag_24`, `lag_48`, `price`) and the rows to forecast (`lag_24`, `lag_48`).

    A lag is read by time, not by row, so the 23- and 25-hour days are right. A lag that is not
    known is null; LightGBM handles a null. A known hour without a price is not trained on.
    """
    ahead = pl.DataFrame({"time_utc": hours}, schema={"time_utc": history.schema["time_utc"]})
    rows = pl.concat([history.select("time_utc", "price"), ahead.with_columns(pl.lit(None, pl.Float64).alias("price"))])
    for lag in LAGS:
        lagged = history.select((pl.col("time_utc") + timedelta(hours=lag)).alias("time_utc"),
                                pl.col("price").alias(f"lag_{lag}"))
        rows = rows.join(lagged, on="time_utc", how="left")
    columns = [f"lag_{lag}" for lag in LAGS]
    train = rows.filter(pl.col("time_utc") < hours[0]).drop_nulls("price").select(*columns, "price")
    return train, rows.filter(pl.col("time_utc") >= hours[0]).sort("time_utc").select(columns)


def forecast(history: pl.DataFrame, hours: list[datetime], tables: dict[str, pl.DataFrame]) -> list[float]:
    """One value per hour of the delivery day. `tables` is not used."""
    train, ahead = features(history, hours)
    data = lgb.Dataset(train.drop("price").to_numpy(), label=train["price"].to_numpy())
    model = lgb.train(PARAMS, data, num_boost_round=ROUNDS)
    return model.predict(ahead.to_numpy()).tolist()
