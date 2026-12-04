"""Plotly figures and the shared look of the Lab."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import polars as pl

PALETTE = ["#8B5CF6", "#22D3EE", "#F472B6", "#34D399", "#FBBF24", "#60A5FA", "#FB7185", "#A3E635",
           "#F97316", "#2DD4BF", "#C084FC", "#E879F9"]
BENCH = "#94A3B8"
FONT = "Inter, ui-sans-serif, system-ui, sans-serif"
HEAT = [[0.0, "#0F172A"], [0.25, "#312E81"], [0.5, "#7C3AED"], [0.75, "#EC4899"], [1.0, "#FDE68A"]]
HEAT_LIGHT = [[0.0, "#EEF2FF"], [0.35, "#A5B4FC"], [0.65, "#8B5CF6"], [0.85, "#EC4899"], [1.0, "#9D174D"]]


class Look:
    """Colours that follow the app's light or dark theme."""

    def __init__(self, dark: bool = True) -> None:
        self.dark = dark
        self.text = "#E2E8F0" if dark else "#0F172A"
        self.muted = "#94A3B8" if dark else "#475569"
        self.grid = "rgba(148,163,184,0.12)" if dark else "rgba(15,23,42,0.08)"
        self.actual = "#F8FAFC" if dark else "#0F172A"
        self.panel = "rgba(15,23,42,0.92)" if dark else "rgba(255,255,255,0.96)"
        self.heat = HEAT if dark else HEAT_LIGHT

    def layout(self, fig: go.Figure, title: str | None = None, height: int = 420, unified: bool = False,
               legend: str = "none") -> go.Figure:
        """`legend`: "none" (the page's shared legend names the runs), "top" or "bottom"."""
        top = 64 if title else 18
        legend_cfg = {"orientation": "h", "bgcolor": "rgba(0,0,0,0)", "font": {"size": 11}, "x": 0, "xanchor": "left"}
        bottom = 10
        if legend == "top":
            legend_cfg.update({"y": 1.02, "yanchor": "bottom"})
            top += 26
        elif legend == "right":
            legend_cfg.update({"orientation": "v", "x": 1.01, "xanchor": "left", "y": 1, "yanchor": "top"})
        elif legend == "bottom":
            legend_cfg.update({"y": -0.16, "yanchor": "top"})
            bottom = 70
        fig.update_layout(
            template="plotly_dark" if self.dark else "plotly_white",
            title={"text": title, "font": {"size": 15, "color": self.text}, "x": 0.012, "xanchor": "left",
                   "y": 0.985, "yref": "container", "yanchor": "top"} if title else None,
            height=height, margin={"l": 10, "r": 46, "t": top, "b": bottom},
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font={"family": FONT, "size": 12, "color": self.text}, colorway=PALETTE,
            showlegend=legend != "none", legend=legend_cfg,
            modebar={"orientation": "v", "bgcolor": "rgba(0,0,0,0)", "color": self.muted, "activecolor": "#8B5CF6"},
            hoverlabel={"bgcolor": self.panel, "bordercolor": "rgba(139,92,246,0.6)", "font": {"family": FONT, "color": self.text}},
            hovermode="x unified" if unified else "closest",
        )
        fig.update_xaxes(gridcolor=self.grid, zeroline=False, showspikes=True, spikecolor=self.muted, spikethickness=1,
                         spikedash="dot", spikemode="across")
        fig.update_yaxes(gridcolor=self.grid, zeroline=False)
        return fig


def colours(labels: list[str]) -> dict[str, str]:
    """A fixed colour per run for every chart of the session; benchmarks are grey."""
    out, i = {}, 0
    for label in labels:
        if label.startswith("Benchmark"):
            out[label] = BENCH
        else:
            out[label] = PALETTE[i % len(PALETTE)]
            i += 1
    return out


def short(label: str, width: int = 46) -> str:
    """The start of a run name (plain names lead with the model)."""
    return label if len(label) <= width else label[:width - 1] + "…"


def _range_tools(fig: go.Figure, look: Look) -> go.Figure:
    fig.update_xaxes(
        rangeslider={"visible": True, "thickness": 0.06, "bgcolor": "rgba(139,92,246,0.06)"},
        rangeselector={"buttons": [
            {"count": 7, "label": "1w", "step": "day", "stepmode": "backward"},
            {"count": 1, "label": "1m", "step": "month", "stepmode": "backward"},
            {"count": 3, "label": "3m", "step": "month", "stepmode": "backward"},
            {"step": "all", "label": "all"}],
            "x": 1, "xanchor": "right", "y": 1.02, "yanchor": "bottom",
            "bgcolor": "rgba(139,92,246,0.12)", "activecolor": "rgba(139,92,246,0.45)", "font": {"color": look.text}},
    )
    if fig.layout.showlegend and fig.layout.legend.y is not None and fig.layout.legend.y < 0:
        fig.update_layout(legend={"y": -0.34})  # below the range slider
    return fig


def rolling_lines(roll: pl.DataFrame, cmap: dict[str, str], window: int, look: Look) -> go.Figure:
    fig = go.Figure()
    for run, colour in cmap.items():
        part = roll.filter(pl.col("run") == run)
        if part.height == 0:
            continue
        fig.add_trace(go.Scatter(
            x=part["day"], y=part["mae_roll"], name=run, mode="lines",
            line={"color": colour, "width": 2.4 if not run.startswith("Benchmark") else 1.6,
                  "dash": "dot" if run.startswith("Benchmark") else "solid", "shape": "spline", "smoothing": 0.6},
            hovertemplate=f"{run}: %{{y:.2f}}<extra></extra>"))
    fig.update_yaxes(title=f"{window}-day mean of daily MAE (EUR/MWh)")
    return _range_tools(look.layout(fig, f"Rolling {window}-day MAE", height=470, unified=True, legend="bottom"), look)


def daily_heat(daily_mae: pl.DataFrame, order: list[str], look: Look) -> go.Figure:
    wide = daily_mae.pivot(on="run", index="day", values="mae").sort("day")
    runs = [r for r in order if r in wide.columns]
    z = np.array([wide[r].to_numpy() for r in runs], dtype=float)
    models = [i for i, r in enumerate(runs) if not r.startswith("Benchmark")] or list(range(len(runs)))
    zmax = float(np.nanpercentile(z[models], 95)) if np.isfinite(z[models]).any() else None
    fig = go.Figure(go.Heatmap(
        z=z, x=wide["day"], y=[short(r, 36) for r in runs], colorscale=look.heat, zsmooth=False, zmin=0, zmax=zmax,
        colorbar={"title": {"text": "MAE", "side": "right"}, "thickness": 10, "outlinewidth": 0},
        customdata=np.array([[r] * wide.height for r in runs]),
        hovertemplate="<b>%{customdata}</b><br>%{x|%a %d %b %Y}<br>MAE %{z:.2f} EUR/MWh<extra></extra>", xgap=1, ygap=3))
    fig.update_xaxes(showspikes=False)
    fig.update_yaxes(autorange="reversed")
    return look.layout(fig, "Daily MAE (colour capped at the models' 95th percentile)", height=max(240, 34 * len(runs) + 110))


def hour_clock(prof: pl.DataFrame, cmap: dict[str, str], look: Look) -> go.Figure:
    fig = go.Figure()
    for run, colour in cmap.items():
        part = prof.filter(pl.col("run") == run).sort("hour")
        if part.height == 0:
            continue
        theta = [f"{h:02d}h" for h in part["hour"]]
        fig.add_trace(go.Scatterpolar(
            r=[*part["mae"], part["mae"][0]], theta=[*theta, theta[0]], name=run, mode="lines+markers",
            line={"color": colour, "width": 2}, marker={"size": 4},
            fill="toself" if len(cmap) <= 3 else None, opacity=0.9,
            hovertemplate=f"{run}<br>%{{theta}} %{{r:.2f}} EUR/MWh<extra></extra>"))
    fig.update_layout(polar={"bgcolor": "rgba(0,0,0,0)", "angularaxis": {"direction": "clockwise", "rotation": 90,
                                                                          "gridcolor": look.grid, "color": look.muted},
                             "radialaxis": {"gridcolor": look.grid, "color": look.muted, "angle": 90, "tickfont": {"size": 9}}})
    return look.layout(fig, "MAE by hour of day (Amsterdam)", height=440, legend="bottom")


def grouped_bars(df: pl.DataFrame, key: str, labels: list[str], cmap: dict[str, str], title: str, look: Look) -> go.Figure:
    fig = go.Figure()
    for run, colour in cmap.items():
        part = df.filter(pl.col("run") == run)
        if part.height == 0:
            continue
        values = dict(zip(part[key].cast(pl.String), part["mae"], strict=True))
        keys = labels if labels else list(values)
        fig.add_trace(go.Bar(x=keys, y=[values.get(k) for k in keys], name=run, marker={"color": colour, "cornerradius": 4},
                             hovertemplate=f"{run}<br>%{{x}}: %{{y:.2f}} EUR/MWh<extra></extra>"))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.06)
    fig.update_yaxes(title="MAE (EUR/MWh)")
    return look.layout(fig, title, height=380, legend="bottom")


def forecast_lines(actual: pl.DataFrame, runs: pl.DataFrame, cmap: dict[str, str], look: Look) -> go.Figure:
    fig = go.Figure()
    for run, colour in cmap.items():
        part = runs.filter(pl.col("run") == run).sort("target_time_utc")
        if part.height == 0:
            continue
        part = part.upsample("target_time_utc", every="1h")  # a day that is not scored is a break in the line
        bench = run.startswith("Benchmark")
        fig.add_trace(go.Scatter(x=part["target_time_utc"], y=part["value"], name=run, mode="lines",
                                 line={"color": colour, "width": 1.4 if bench else 2, "dash": "dot" if bench else "solid"},
                                 hovertemplate=f"{run}: %{{y:.2f}}<extra></extra>"))
    a = actual.sort("target_time_utc").upsample("target_time_utc", every="1h")
    fig.add_trace(go.Scatter(x=a["target_time_utc"], y=a["actual"], name="Actual", mode="lines",
                             line={"color": look.actual, "width": 3.2}, hovertemplate="Actual: %{y:.2f}<extra></extra>"))
    fig.update_yaxes(title="EUR/MWh")
    return look.layout(fig, "Forecast against actual", height=520, unified=True, legend="bottom")


def diff_bars(diff: pl.DataFrame, a: str, b: str, look: Look) -> go.Figure:
    d = diff.sort("day")
    colour = ["#22D3EE" if v < 0 else "#F472B6" for v in d["diff"]]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d["day"], y=d["diff"], marker={"color": colour, "line": {"width": 0}}, name="daily difference",
                         hovertemplate="%{x|%a %d %b}<br>A − B: %{y:+.2f} EUR/MWh<extra></extra>"))
    fig.add_trace(go.Scatter(x=d["day"], y=d["diff"].cum_sum(), name="cumulative", yaxis="y2", mode="lines",
                             line={"color": "#FBBF24", "width": 2.4}, hovertemplate="cumulative %{y:+.1f}<extra></extra>"))
    fig.update_layout(yaxis={"title": "daily MAE, A − B"},
                      yaxis2={"overlaying": "y", "side": "right", "showgrid": False, "title": "cumulative", "color": "#FBBF24"})
    return _range_tools(look.layout(fig, "Daily MAE difference A − B (cyan: A better)", height=460, unified=True), look)


def diff_hist(diff: pl.DataFrame, look: Look) -> go.Figure:
    fig = go.Figure(go.Histogram(x=diff["diff"], nbinsx=40, marker={"color": "#8B5CF6", "line": {"width": 0}}, opacity=0.9,
                                 hovertemplate="%{x}: %{y} days<extra></extra>"))
    fig.add_vline(x=0, line={"color": look.muted, "dash": "dot"})
    fig.update_xaxes(title="daily MAE of A − B (EUR/MWh)", showspikes=False)
    return look.layout(fig, "Distribution of daily differences", height=460)
