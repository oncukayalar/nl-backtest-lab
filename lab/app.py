"""The Lab: a local dashboard over every backtest run in `results/` and `runs/`.

Start it from the repository folder with `uv run lab ui`. It reads files and writes nothing,
listens on this machine only and sends no usage statistics (`.streamlit/config.toml`).
"""

from __future__ import annotations

import os
import sys
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import catalogue as C  # noqa: E402
import charts as K  # noqa: E402
import metrics as M  # noqa: E402
from backtestlab import prices, scoring  # noqa: E402, I001

AMS = "Europe/Amsterdam"
EVER = (date(2000, 1, 1), date(2100, 1, 1))
AFTER = f"From {scoring.AFTER_WEIGHTS:%d %b %Y}"
TOP_COVERAGE = 0.9  # a run ranks in the top of a period with at least this share of the longest run's days

CSS = """
<style>
footer, [data-testid="stAppDeployButton"], .stDeployButton {display: none !important;}
.block-container {padding-top: 3.2rem; padding-bottom: 3rem; max-width: 1680px;}
[data-testid="stSidebar"][data-collapsed="false"] {width: 360px !important; min-width: 360px !important;}
.hero {position: relative; overflow: hidden; border-radius: 22px; padding: 26px 30px; margin-bottom: 18px;
  background: radial-gradient(1200px 300px at 0% 0%, rgba(139,92,246,.35), transparent 60%),
              radial-gradient(900px 260px at 100% 0%, rgba(34,211,238,.25), transparent 55%),
              linear-gradient(135deg, rgba(15,23,42,.55), rgba(15,23,42,.15));
  border: 1px solid rgba(139,92,246,.28); box-shadow: 0 20px 60px rgba(15,23,42,.25);}
.hero h1 {font-weight: 800; font-size: 2.1rem; letter-spacing: -.02em; margin: 0;
  background: linear-gradient(90deg, #C4B5FD, #22D3EE 55%, #F472B6); -webkit-background-clip: text;
  background-clip: text; color: transparent;}
.hero p {margin: 6px 0 0 0; opacity: .8; font-size: .95rem;}
.hero .chips {margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap;}
.hero .chip {font-size: .74rem; padding: 4px 10px; border-radius: 999px; background: rgba(139,92,246,.16);
  border: 1px solid rgba(139,92,246,.35); letter-spacing: .02em;}
.kpis {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; margin: 4px 0 18px 0;}
@media (max-width: 1100px) {.kpis {grid-template-columns: repeat(2, minmax(0, 1fr));}}
.kpi {border-radius: 18px; padding: 16px 18px; position: relative; overflow: hidden;
  background: linear-gradient(145deg, rgba(139,92,246,.16), rgba(34,211,238,.06));
  border: 1px solid rgba(139,92,246,.24); box-shadow: 0 10px 30px rgba(2,6,23,.18);}
.kpi:after {content: ""; position: absolute; right: -40px; top: -40px; width: 120px; height: 120px; border-radius: 50%;
  background: radial-gradient(circle, rgba(34,211,238,.22), transparent 70%);}
.kpi .label {font-size: .72rem; text-transform: uppercase; letter-spacing: .1em; opacity: .7; font-weight: 600;}
.kpi .value {font-size: 1.85rem; font-weight: 800; letter-spacing: -.02em; font-variant-numeric: tabular-nums;
  margin-top: 4px;}
.kpi .sub {font-size: .8rem; opacity: .75; margin-top: 2px; white-space: nowrap; overflow: hidden;
  text-overflow: ellipsis;}
.verdict {border-radius: 18px; padding: 18px 20px; border: 1px solid rgba(34,211,238,.3);
  background: linear-gradient(135deg, rgba(34,211,238,.12), rgba(139,92,246,.08));}
.verdict .big {font-size: 1.25rem; font-weight: 700;}
[data-testid="stPlotlyChart"] {border-radius: 18px; border: 1px solid rgba(148,163,184,.16); padding: 6px 8px;
  background: linear-gradient(180deg, rgba(148,163,184,.05), rgba(148,163,184,.01));}
[data-testid="stTabs"] [role="tablist"] {gap: 6px; border-bottom: none;}
[data-testid="stTab"] {border-radius: 999px; padding: 6px 14px !important; border: 1px solid rgba(148,163,184,.18);
  transition: background .15s ease, border-color .15s ease;}
[data-testid="stTab"]:hover {border-color: rgba(139,92,246,.55);}
[data-testid="stTab"][aria-selected="true"] {background: linear-gradient(90deg, rgba(139,92,246,.35), rgba(34,211,238,.2));
  border-color: rgba(139,92,246,.6);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] {display: none;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(139,92,246,.18);}
</style>
"""


# ---------------------------------------------------------------- data

def _root() -> Path:
    """The folder with `data/`, `results/` and `runs/`: where `lab ui` was started."""
    return Path(os.environ.get("LAB_ROOT") or Path(__file__).resolve().parents[1])


def _day(col: str = "target_time_utc") -> pl.Expr:
    return pl.col(col).dt.convert_time_zone(AMS).dt.date()


def _stamp(root: Path) -> tuple:
    """What is on disk now: the price file and every run file, with the time each was written.

    Every cached result below is keyed by it, so a reload of the page shows a new fetch or a new
    run at once, and nothing is read again while the files stay as they are.
    """
    files = [root / prices.DEFAULT_PATH, *(f for folder in C.FOLDERS for f in sorted((root / folder).glob("*")))]
    return tuple((str(f), f.stat().st_mtime_ns) for f in files if f.is_file())


@st.cache_data(show_spinner="Looking for runs…")
def _scan(root: str, stamp: tuple) -> tuple[list[C.Run], list[tuple[str, str]]]:
    return C.scan(Path(root))


@st.cache_data(show_spinner=False)
def _prices(root: str, stamp: tuple) -> pl.DataFrame | None:
    try:
        return prices.load(Path(root) / prices.DEFAULT_PATH)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def _forecasts(run: C.Run, stamp: tuple) -> pl.DataFrame:
    return C.load(run)


@st.cache_data(show_spinner="Scoring…")
def _scored(runs: tuple[C.Run, ...], lastweek: bool, yesterday: bool, lo: date, hi: date, common: bool,
            root: str, stamp: tuple) -> pl.DataFrame:
    table = _prices(root, stamp)
    return M.scored({r.name: _forecasts(r, stamp) for r in runs}, table, lastweek, yesterday, lo, hi, common)


@st.cache_data(show_spinner="Ranking the runs of the period…")
def _ranked(runs: tuple[C.Run, ...], lo: date, hi: date, root: str, stamp: tuple) -> pl.DataFrame:
    """Every run's MAE on its own scored days of the period, for "Top runs of the period"."""
    table = _prices(root, stamp)
    rows = []
    for r in runs:
        scored = M.scored({r.name: _forecasts(r, stamp)}, table, False, False, lo, hi, common=False)
        if scored.height:
            rows.append({"key": r.key, "mae": float((scored["value"] - scored["actual"]).abs().mean()),
                         "hours": scored.height, "days": scored.select(_day().n_unique()).item()})
    return pl.DataFrame(rows, schema={"key": pl.String, "mae": pl.Float64, "hours": pl.Int64, "days": pl.Int64})


# ---------------------------------------------------------------- pieces

def _kpi(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


def _chart(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False, "scrollZoom": True,
                                                       "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def _is_dark() -> bool:
    try:
        return (st.context.theme.type or "dark") != "light"
    except Exception:  # noqa: BLE001
        return True


def main() -> None:
    st.set_page_config(page_title="Backtest Lab · NL day-ahead price", page_icon="⚡", layout="wide",
                       initial_sidebar_state="expanded")
    st.html(CSS)
    look = K.Look(_is_dark())
    root = _root()
    nonce = _stamp(root)
    if _prices(str(root), nonce) is None:
        st.info("No prices yet. Run `uv run lab fetch` in the repository folder, then reload this page.",
                icon=":material/download:")
        st.stop()
    runs, skipped = _scan(str(root), nonce)
    if not runs:
        st.info("No runs yet. Make one with `uv run lab run backtestlab.models.lgbm_lags:forecast`, "
                "then reload this page.", icon=":material/play_arrow:")
        st.stop()
    with st.sidebar:
        st.markdown("### ⚡ Backtest Lab")
        period = st.segmented_control("Period (delivery days)", ["All", AFTER, "Custom"], default="All",
                                      required=True, key="period",
                                      help=f"{AFTER}: the days after the weights of the pretrained example")
        if period == "All":
            lo, hi = EVER
        elif period == AFTER:
            lo, hi = scoring.AFTER_WEIGHTS, EVER[1]
        else:
            picked = st.date_input("Delivery days", (date(2026, 1, 1), date(2026, 6, 30)), key="custom")
            lo, hi = (picked[0], picked[-1]) if isinstance(picked, tuple | list) and picked else EVER
        by_key = {r.key: r for r in sorted(runs, key=lambda r: r.name)}
        top_on = st.toggle("Top runs of the period", value=True, key="top",
                           help="the best runs by MAE on the chosen period; off: pick the runs by hand")
        if top_on:
            top_n = st.slider("How many", 3, 30, 10, key="top-n")
            top, left_out, longest = M.top_runs(_ranked(tuple(by_key.values()), lo, hi, str(root), nonce), top_n,
                                                TOP_COVERAGE)
            chosen = top["key"].to_list()
            st.caption(f"Best {len(chosen)} of {len(by_key)} runs by MAE on the period, each on its own days. "
                       + (f"{left_out} left out: fewer than {TOP_COVERAGE:.0%} of the {longest} days of the longest run."
                          .replace("%", " %") if left_out else f"The longest run has {longest} days."))
        else:
            chosen = st.multiselect("Runs", list(by_key), default=list(by_key)[:3], format_func=lambda k: by_key[k].name,
                                    placeholder="Pick backtest runs…", key="runs")
        if chosen:
            with st.expander("Where these runs are"):
                for k in chosen:
                    st.caption(f"**{by_key[k].name}** — {by_key[k].experiment} · `{k}`")
        st.caption("Benchmarks")
        lastweek = st.toggle("Same hour last week", value=True, key="lastweek")
        yesterday = st.toggle("Same hour yesterday", value=True, key="yesterday")
        common = st.toggle("Common days only", value=True, key="common",
                           help="score every run on the delivery days all selected runs have")
        if st.button("Rescan runs", icon=":material/refresh:", width="stretch"):
            st.cache_data.clear()
            st.rerun()
        st.caption(f"{len(runs)} runs in `results/` and `runs/`")
        if skipped:
            with st.expander(f"{len(skipped)} files skipped"):
                for path, reason in skipped:
                    st.caption(f"`{Path(path).name}` — {reason}")

    picked_runs = tuple(by_key[k] for k in chosen)
    scored = _scored(picked_runs, lastweek, yesterday, lo, hi, common, str(root), nonce)
    days = scored.select(_day().min().alias("a"), _day().max().alias("b")) if scored.height else None
    span = f"{days['a'][0]:%d %b %Y} – {days['b'][0]:%d %b %Y}" if days is not None else "no days"
    st.html(f"""<div class="hero"><h1>Backtest Lab</h1>
      <p>Dutch day-ahead price · {period.lower()} · {span}</p>
      <div class="chips"><span class="chip">{len(picked_runs)} runs</span><span class="chip">{scored.height:,} scored hours</span>
      <span class="chip">{'common days' if common else 'each run on its own days'}</span><span class="chip">EUR/MWh</span></div></div>""")
    tabs = st.tabs([":material/leaderboard: Leaderboard", ":material/timeline: Over time",
                    ":material/radar: Error profile", ":material/query_stats: Forecast vs actual",
                    ":material/swords: Head-to-head"])
    labels = sorted(scored["run"].unique().to_list(), key=lambda r: (r.startswith("Benchmark"), r)) if scored.height else []
    cmap = K.colours(labels)
    with tabs[0]:
        _leaderboard(scored)
    with tabs[1]:
        _over_time(scored, cmap, labels, look)
    with tabs[2]:
        _profile(scored, cmap, look)
    with tabs[3]:
        _forecast(scored, cmap, look)
    with tabs[4]:
        _head_to_head(scored, labels, look)


def _empty(scored: pl.DataFrame) -> bool:
    if scored.height == 0:
        st.info("Pick at least one run with scored days in the period.", icon=":material/info:")
        return True
    return False


def _leaderboard(scored: pl.DataFrame) -> None:
    if _empty(scored):
        return
    scores = M.score(scored)
    models = scores.filter(~pl.col("run").str.starts_with("Benchmark"))
    best = (models if models.height else scores).row(0, named=True)
    bench = scores.filter(pl.col("run") == M.BENCH_LW)
    skill = f"{100 * (1 - best['mae'] / bench['mae'][0]):.1f} %" if bench.height else "—"
    skill_sub = f"MAE ratio {best['mae'] / bench['mae'][0]:.3f} to the naive week" if bench.height else "weekly benchmark off"
    if models.height > 1:
        second = models.row(1, named=True)
        gap = f"+{second['mae'] - best['mae']:.2f}"
        more = f'{100 * (second["mae"] / best["mae"] - 1):.1f} % higher MAE' if best["mae"] > 0 else "higher MAE"
        gap_sub = f'{more}: {K.short(second["run"], 34)}'
    else:
        gap, gap_sub = "—", "one model selected"
    st.html('<div class="kpis">'
            + _kpi("Best MAE · EUR/MWh", f"{best['mae']:.2f}", K.short(best["run"], 44))
            + _kpi("Skill vs naive week", skill, skill_sub)
            + _kpi("Gap to runner-up", gap, gap_sub)
            + _kpi("Scored", f"{best['hours']:,} h", f"{best['days']} delivery days · rMAE {best['rmae']:.3f}"
                   if best["rmae"] is not None else f"{best['days']} delivery days")
            + "</div>")
    st.dataframe(
        scores.select("run", "mae", "rmae", "rmse", "bias", "hours", "days"), hide_index=True,
        height=min(640, 35 * scores.height + 38),
        column_config={
            "run": st.column_config.TextColumn("Run", width="large"),
            "mae": st.column_config.ProgressColumn("MAE", format="%.2f", min_value=0,
                                                   max_value=float(scores["mae"].max()) * 1.05),
            "rmae": st.column_config.NumberColumn("rMAE", format="%.3f",
                                                  help="MAE over that of the same hour a week earlier"),
            "rmse": st.column_config.NumberColumn("RMSE", format="%.2f"),
            "bias": st.column_config.NumberColumn("Bias", format="%+.2f", help="mean of forecast − actual"),
            "hours": st.column_config.NumberColumn("Hours", format="%d"),
            "days": st.column_config.NumberColumn("Days", format="%d"),
        })


def _over_time(scored: pl.DataFrame, cmap: dict[str, str], labels: list[str], look: K.Look) -> None:
    if _empty(scored):
        return
    window = st.segmented_control("Window", [7, 30], default=30, format_func=lambda w: f"{w} days", required=True, key="win")
    daily = M.daily(scored)
    _chart(K.rolling_lines(M.rolling(daily, window), cmap, window, look), "roll")
    _chart(K.daily_heat(daily, labels, look), "heat")


def _profile(scored: pl.DataFrame, cmap: dict[str, str], look: K.Look) -> None:
    if _empty(scored):
        return
    a, b = st.columns(2, gap="medium")
    with a:
        _chart(K.hour_clock(M.profile(scored, "hour"), cmap, look), "clock")
    with b:
        reg = M.regimes(scored)
        _chart(K.grouped_bars(reg, "regime", ["negative", "normal", "spike"], cmap,
                              "MAE by price regime (spike: above P95)", look), "reg")
    c, d = st.columns(2, gap="medium")
    with c:
        names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        wd = M.profile(scored, "weekday").with_columns(
            pl.col("weekday").replace_strict(dict(enumerate(names, start=1))).alias("weekday"))
        _chart(K.grouped_bars(wd, "weekday", names, cmap, "MAE by weekday", look), "wd")
    with d:
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        mo = M.profile(scored, "month").with_columns(
            pl.col("month").replace_strict(dict(enumerate(months, start=1))).alias("month"))
        present = [m for m in months if m in set(mo["month"].to_list())]
        _chart(K.grouped_bars(mo, "month", present, cmap, "MAE by month", look), "mo")


def _forecast(scored: pl.DataFrame, cmap: dict[str, str], look: K.Look) -> None:
    if _empty(scored):
        return
    days = scored.select(_day().unique().sort())["target_time_utc"].to_list()
    c1, c2 = st.columns([2, 2])
    with c1:
        span = st.segmented_control("Span", ["Day", "Week", "Month"], default="Week", required=True, key="span")
    width = {"Day": 1, "Week": 7, "Month": 31}[span]
    with c2:
        start = st.date_input("From", days[max(0, len(days) - width)], min_value=days[0], max_value=days[-1], key="from")
    window = scored.filter(_day().is_between(start, start + timedelta(days=width - 1)))
    actual = window.select("target_time_utc", "actual").unique().sort("target_time_utc")
    _chart(K.forecast_lines(actual, window, cmap, look), "fc")
    if window.height:
        st.dataframe(M.score(window).select("run", "mae", "rmse", "bias", "hours"), hide_index=True,
                     column_config={"mae": st.column_config.NumberColumn("MAE", format="%.2f"),
                                    "rmse": st.column_config.NumberColumn("RMSE", format="%.2f"),
                                    "bias": st.column_config.NumberColumn("Bias", format="%+.2f")})


def _head_to_head(scored: pl.DataFrame, labels: list[str], look: K.Look) -> None:
    if _empty(scored) or len(labels) < 2:
        if scored.height:
            st.info("Pick two runs (benchmarks count).", icon=":material/info:")
        return
    c1, c2 = st.columns(2)
    a = c1.selectbox("Run A", labels, index=0, format_func=lambda r: K.short(r, 70), key="h2h-a")
    b = c2.selectbox("Run B", labels, index=min(1, len(labels) - 1), format_func=lambda r: K.short(r, 70), key="h2h-b")
    if a == b:
        st.warning("Pick two different runs.")
        return
    pair = M.common_hours(scored.filter(pl.col("run").is_in([a, b])))
    daily = M.daily(pair).pivot(on="run", index="day", values="mae").drop_nulls().sort("day")
    diff = daily.select("day", (pl.col(a) - pl.col(b)).alias("diff"))
    res = M.diebold_mariano(daily[a].to_numpy(), daily[b].to_numpy())
    winner = {"A": K.short(a, 60), "B": K.short(b, 60)}.get(res.better or "")
    sentence = (f"<b>{winner}</b> is better at the 5 % level" if winner else "No significant difference at the 5 % level")
    st.html(f"""<div class="verdict"><div class="big">{sentence}</div>
      <div>Diebold-Mariano (two-sided, Newey-West lag 7, HLN correction): statistic <b>{res.statistic:+.2f}</b>,
      p-value <b>{res.p_value:.4f}</b>, {res.days} days · mean daily MAE difference A − B <b>{res.mean_diff:+.2f}</b> EUR/MWh ·
      A better on <b>{int((diff['diff'] < 0).sum())}</b> of {diff.height} days</div></div>""")
    left, right = st.columns([3, 2], gap="medium")
    with left:
        _chart(K.diff_bars(diff, a, b, look), "diff")
    with right:
        _chart(K.diff_hist(diff, look), "hist")


main()
