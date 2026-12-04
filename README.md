# nl-backtest-lab

A small, honest backtest for forecasts of the Dutch day-ahead power price, and a local dashboard
(the Lab) to compare the results.

It answers one question: **how good would a model have been if it had made its forecast every day
before the auction, knowing only what was known at that moment?**

This is the testing ground behind my live forecast page,
[oncukayalar.github.io/nl-forecast](https://oncukayalar.github.io/nl-forecast/), where forecasts
are published before the auction and scored in public every day. The models of that page are not
in here. This repository is a cut-down, standalone version with two plain examples, so you can
read it in ten minutes and try a model of your own.

![The Lab: leaderboard of the two examples and two naive benchmarks](docs/img/lab-leaderboard.png)

## Quick start

You need [uv](https://docs.astral.sh/uv/). No account, no API key, no GPU.

```bash
git clone https://github.com/oncukayalar/nl-backtest-lab.git
cd nl-backtest-lab
uv sync              # Python 3.12 and the packages
uv run lab fetch     # the prices, about 20 seconds
uv run lab ui        # the Lab, in your browser
```

The Lab opens with both examples already scored: their forecasts are in `results/`. The prices
are not in the repository. `lab fetch` downloads them from SMARD to `data/` on your machine.

## The rule

![Timeline: the forecast of day D is made at 11:30 on the day before](docs/img/rule.svg)

A backtest is only worth something if the model could not see the future. Here that is not a
promise of the model, it is how the harness is built:

- A delivery day D is a calendar day in Amsterdam time: 24 hours, 23 or 25 on a clock change.
- The forecast of D is made at **11:30 on the day before**, half an hour before the auction closes.
- The price of a day is published at about 13:00 on the day before it. So at 11:30 the last
  known price is the last hour of D − 1.
- For every day, the harness cuts the price table at that moment and hands the model only the
  cut. The model is never handed the file.
- The same cut is made on any table you bring yourself, by the time each value was published.

One test runs a spy model over the days around both clock changes and checks everything it was
given: [`tests/test_harness.py`](tests/test_harness.py), the first test in the file. The three
settings of the rule are the first lines of [`src/backtestlab/rule.py`](src/backtestlab/rule.py).

## The two examples

Both are deliberately plain. They show how a model plugs in, not how to win.

**LightGBM on two columns** ([`lgbm_lags.py`](src/backtestlab/models/lgbm_lags.py), 50 lines).
The price 24 hours and 48 hours before the hour, nothing else. Fitted again for every day on all
known hours.

**Timestral, zero-shot** ([`timestral_zero.py`](src/backtestlab/models/timestral_zero.py)). A
pretrained time series model by Mistral AI. Nothing is trained: it gets the known prices and is
asked for the next day. No weather, no calendar, no other input.

Delivery days 2025-11-01 to 2026-12-04, mean absolute error in EUR/MWh:

| Run | MAE, all days | rMAE | MAE, from 2026-10-16 | rMAE |
|---|---:|---:|---:|---:|
| Timestral, zero-shot | 20.67 | 0.52 | 37.61 | 0.44 |
| Benchmark: same hour yesterday | 30.81 | 0.77 | 49.91 | 0.59 |
| LightGBM, 24 h and 48 h before | 30.87 | 0.77 | 58.19 | 0.68 |
| Benchmark: same hour last week | 40.07 | 1.00 | 85.22 | 1.00 |

All days: 396 days. From 2026-10-16: 47 days, too few for a verdict, and a period of much higher
prices, so every error is larger.

How to read it:

- **rMAE** is the MAE divided by the MAE of "the same hour a week earlier" on the same hours
  (Lago et al., 2021). Below 1 beats that benchmark.
- LightGBM with two lags is level with simply copying yesterday. That is the point of the
  example: it is the first thing to beat. The top of its file lists what to add first.
- A pretrained model with no inputs at all cuts a third off that error.
- The second period starts after the date of Timestral's weights. See
  [What this is not](#what-this-is-not).

Run them yourself:

```bash
uv run lab run backtestlab.models.lgbm_lags:forecast        # about 20 seconds
uv sync --extra timestral                                    # PyTorch for the CPU, about 1 GB
uv run lab run backtestlab.models.timestral_zero:forecast   # about 3 minutes on a CPU
uv run lab score                                             # the table above, in the terminal
```

The first Timestral run downloads the model's weights (0.8 GB) from Hugging Face. Your runs are
saved to `runs/` and appear in the Lab beside the examples.

## The Lab

`uv run lab ui` starts a dashboard on your own machine. It reads the files in `results/` and
`runs/`, writes nothing, and sends nothing anywhere.

In the sidebar you pick the period, the runs and the benchmarks. "Top runs of the period" ranks
every run it finds; switch it off to pick runs by hand. "Common days only" scores all chosen runs
on the same days, so the comparison is fair. Every chart zooms and shows exact values on hover.

**Leaderboard.** One row a run: MAE, rMAE, RMSE, bias, hours and days. The cards above it give the
best run, its gain over the weekly benchmark and the gap to the runner-up.

![Leaderboard](docs/img/lab-leaderboard.png)

**Over time.** The error as a rolling mean of 7 or 30 days, and a heat map with one cell a day. It
shows when a model is good, not only how good on average.

![Over time](docs/img/lab-over-time.png)

**Error profile.** The error by hour of the day, by weekday, by month, and in three price regimes:
negative prices, normal hours, and spikes (the top 5 % of prices).

![Error profile](docs/img/lab-error-profile.png)

**Forecast vs actual.** The forecasts of a day, a week or a month drawn against the actual price.
A break in the lines is a day that could not be scored.

![Forecast vs actual](docs/img/lab-forecast-vs-actual.png)

**Head-to-head.** Two runs, day by day: the difference of their daily errors, its distribution,
and a Diebold-Mariano test that says whether the difference is more than chance.

![Head-to-head](docs/img/lab-head-to-head.png)

## Add your own model

A model is one function. It gets the price history known at 11:30, the hours to forecast, and
your own tables (next part). It returns one number per hour.

```python
# my_model.py
import polars as pl


def forecast(history, hours, tables):
    """The mean price of the same hour over the last seven known days."""
    week = history.tail(7 * 24).with_columns(pl.col("time_utc").dt.hour().alias("hour"))
    mean_by_hour = dict(week.group_by("hour").agg(pl.col("price").mean()).iter_rows())
    return [mean_by_hour[h.hour] for h in hours]
```

```bash
uv run lab run my_model.py:forecast --label "Mean of the last seven days"
```

- `history` is a [polars](https://pola.rs) table with `time_utc` and `price`, one row an hour. An
  hour the source has no price for is a row with a null price.
- `hours` are the hours of the delivery day as UTC times: 24 of them, or 23 or 25.
- A day your model fails on is skipped and named at the end; the run goes on.
- `--from` and `--to` set the delivery days, `--name` the file name. `uv run lab run -h` lists all.

Then press "Rescan runs" in the Lab.

## Use your own data

**Extra inputs for your model.** Put a `.parquet` or `.csv` file in the `inputs/` folder. Two
columns are required, every other column is yours:

| column | meaning |
|---|---|
| `time_utc` | the hour the value is about |
| `known_utc` | the moment the value was published |

```csv
time_utc,known_utc,wind_speed
2026-01-15T00:00:00+00:00,2026-01-14T06:40:00+00:00,7.5
```

The harness cuts your table by `known_utc`, exactly as it cuts the prices. If several rows are
about the same hour, the model gets the one published last: the newest weather run, the latest
revision. A file named `weather.csv` arrives as `tables["weather"]`:

```python
# wind_model.py
def forecast(history, hours, tables):
    """Yesterday's price, a little higher when little wind is forecast. A toy, to show the table."""
    wind = dict(tables["weather"].select("time_utc", "wind_speed").iter_rows())
    yesterday = history["price"].tail(24).to_list()
    return [yesterday[i % 24] + 2.0 * (8.0 - wind.get(hour, 8.0)) for i, hour in enumerate(hours)]
```

The backtest is as honest as your `known_utc`. A weather forecast stamped with the hour it is
about, not the hour its run came out, leaks the future. A file without the column, or with times
that have no time zone, is refused before the run starts.

**Another bidding zone.** Change `SERIES` in
[`src/backtestlab/prices.py`](src/backtestlab/prices.py): 4169 is Germany/Luxembourg, 4996
Belgium, 254 France. Then fetch again into an empty `data/` folder.

**Another market or another source.** The fetch is one small module that returns two columns,
`time_utc` and `price`. The market's clock (time zone, issue time, publication time) is the three
settings at the top of [`src/backtestlab/rule.py`](src/backtestlab/rule.py).

## What this is not

- It is not the system behind the live forecast page, and not production code. It is a showcase
  and a starting point: one price series, one forecast a day, point forecasts only.
- It is not a guard against cheating. The harness prevents a leak by accident: a model sees only
  what it is handed. A model that opens `data/prices.parquet` itself can still read the future.
- A backtest is not a live record. Timestral's weights are of 2026-10-15, and a pretrained model
  may have seen earlier days in its training data. That is why every table also gives the days
  from 2026-10-16, and why the live page exists.
- Numbers can move a little. SMARD may revise a price after the day. Expect the table above to
  reproduce within 0.01 EUR/MWh; `results/snapshot.json` records the day the prices were fetched.
- A day is scored only when every hour has a forecast and an actual price. Of the 399 days in the
  results, 396 are scored: the source has no prices for one day, which also takes away the two
  days whose benchmarks would read it.

## Credits and licences

- Prices: SMARD, the electricity market portal of the German regulator. Credit:
  **Bundesnetzagentur | SMARD.de**. This repository holds no price data; it is downloaded to your
  machine.
- Timestral: Mistral AI, model `mistralai/Timestral-209M`. The weights are downloaded from Hugging
  Face on first use and have their own licence. Read it before you use the model for more than a
  look.
- [LightGBM](https://github.com/microsoft/LightGBM), [polars](https://pola.rs),
  [Streamlit](https://streamlit.io) and [Plotly](https://plotly.com/python/).
- rMAE: J. Lago, G. Marcjasz, B. De Schutter, R. Weron, "Forecasting day-ahead electricity prices:
  A review of state-of-the-art algorithms, best practices and an open-access benchmark", Applied
  Energy 293 (2021).
- The code of this repository: MIT, see [LICENSE](LICENSE).
