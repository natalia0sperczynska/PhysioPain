"""Plots of raw signals, group signals and extracted features (plotly).

All functions take DataFrames from the dataset loader or from feature extraction; they never load data.
Functions::

    Single recording   plot_eeg, plot_meditation_attention, plot_bvp, plot_eda, plot_temp, plot_acc
    Group              plot_group, plot_group_eeg, plot_group_markers, plot_group_eda, plot_group_temp,
                       plot_group_acc, plot_group_bvp
    Feature QC         plot_temp_features, plot_eda_features, plot_hr_subject, plot_window_usability,
                       plot_feature_strip, plot_feature_bars
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from signals.feature_extraction import (
    eda_feature_extraction,
    hr_from_peaks,
    hr_windows,
    temp_features,
)
from signals.signal_analysis import (
    bin_by_subject,
    describe_group,
    display_stats,
    group_stats,
    time_seconds,
)
from signals.signal_preprocessing import bvp_filter_and_peaks
from utilis.definitions import EEG_BANDS, EEG_MARKERS, SUBJECT_COL
from utilis.figure_save import save_fig

_TIME_COLS = frozenset({"Time_sec", "Time_min"})


def _show_plotly(fig: go.Figure, save: str | None = None) -> None:
    """Show a plotly figure; ``save`` = optional figure name for utilis.figure_save.save_fig
    (saved under results/figures, e.g. ``'eda_signals/S012_eeg'``)."""
    fig.show()
    if save is not None:
        save_fig(fig, save)


def _grid(n: int, ncols: int) -> tuple[int, int]:
    ncols = max(1, min(ncols, n))
    return math.ceil(n / ncols), ncols


def _vspace(nrows: int, want: float = 0.09) -> float:
    return min(want, 0.9 / max(nrows - 1, 1))


def _sorted_subject(g: pd.DataFrame) -> pd.DataFrame:
    return g.iloc[np.argsort(time_seconds(g).to_numpy(), kind="stable")]


def numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric column names, excluding time-axis columns.

    Useful for automatically selecting signal channels from a watch DataFrame.
    """
    return [c for c in df.select_dtypes("number").columns if c not in _TIME_COLS]


def _time_axis(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Return (time_series, x-axis label) for plotting.

    Uses ``Time_min`` when available, otherwise falls back to sample index.
    """
    if "Time_min" in df.columns:
        return df["Time_min"], "Time [min]"
    return pd.Series(range(len(df)), index=df.index), "Sample"


def plot_eeg(
    df: pd.DataFrame,
    title: str = "",
    save: str | None = None,
) -> None:
    """One panel per NeuroSky band power (Delta ... Gamma2) over time [min] of one recording."""
    bands = [b for b in EEG_BANDS if b in df.columns]
    fig = make_subplots(rows=len(bands), cols=1, shared_xaxes=True, vertical_spacing=0.03)
    for i, band in enumerate(bands, start=1):
        fig.add_trace(
            go.Scattergl(
                x=df["Time_min"],
                y=df[band],
                mode="lines",
                name=band,
                hovertemplate=f"{band}: %{{y:,.0f}}<extra></extra>",
            ),
            row=i,
            col=1,
        )
        # each row gets its own label (band name) instead of one shared label
        fig.update_yaxes(title_text=band, title_standoff=6, tickformat="~s", row=i, col=1)
    fig.update_xaxes(title_text="Time [min]", row=len(bands), col=1)
    fig.update_layout(
        title=dict(text=f"{title}<br><sup>EEG band power [a.u.]</sup>", x=0.01, xanchor="left"),
        height=max(520, 125 * len(bands) + 140),
        margin=dict(t=95, l=80, r=30, b=60),
        template="seaborn",
        hovermode="x",
        showlegend=False,
    )
    _show_plotly(fig, save)


def plot_meditation_attention(
    df: pd.DataFrame,
    title: str = "",
    save: str | None = None,
) -> None:
    """Attention and Meditation eSense values (0-100) over time [min]."""
    markers = [m for m in EEG_MARKERS if m in df.columns]
    fig = go.Figure()
    for marker in markers:
        fig.add_trace(
            go.Scattergl(
                x=df["Time_min"],
                y=df[marker],
                mode="lines",
                name=marker,
                line=dict(width=1.5),
                hovertemplate=f"{marker}: %{{y:.0f}}<extra></extra>",
            )
        )
    if markers and df[markers].max().max() <= 100:
        fig.update_yaxes(range=[0, 100])
    fig.update_layout(
        title=title,
        height=480,
        xaxis_title="Time [min]",
        yaxis_title="eSense value [0-100]",
        template="seaborn",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05))
    _show_plotly(fig, save)


def plot_bvp(
    df: pd.DataFrame,
    title: str = "",
    detail_window_sec: float = 30.0,
    save: str | None = None,
) -> None:
    """Raw BVP: the whole recording (top) and the first ``detail_window_sec`` seconds (bottom),
    where single pulse waves must be visible.
    """
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.12,
        row_heights=[0.45, 0.55],
        subplot_titles=(
            "Full Overview of BVP Signal",
            f"Detailed Pulse Waveform (Initial {int(detail_window_sec)} Seconds Window)",
        ),
    )
    fig.add_trace(
        go.Scattergl(
            x=df["Time_min"],
            y=df["bvp"],
            mode="lines",
            name="BVP (Full)",
            line=dict(color="#d62728", width=0.8),
            opacity=0.75,
        ),
        row=1,
        col=1,
    )
    detail_mask = df["Time_sec"] <= detail_window_sec
    fig.add_trace(
        go.Scattergl(
            x=df["Time_sec"][detail_mask],
            y=df["bvp"][detail_mask],
            mode="lines+markers",
            name="BVP (Detail)",
            line=dict(color="#d44254", width=1.5),
            marker=dict(size=3, color="#67001f"),
        ),
        row=2,
        col=1,
    )

    fig.update_xaxes(
        title_text="Time [s]",
        row=1,
        col=1,
        rangeslider=dict(visible=True, thickness=0.05),
        rangeselector=dict(
            buttons=[
                dict(count=15, label="15s", step="second", stepmode="backward"),
                dict(count=30, label="30s", step="second", stepmode="backward"),
                dict(count=60, label="1m", step="second", stepmode="backward"),
                dict(count=300, label="5m", step="second", stepmode="backward"),
                dict(step="all", label="All"),
            ]
        ),
    )
    fig.update_xaxes(title_text="Time [s]", row=2, col=1)
    fig.update_yaxes(title_text="Amplitude [a.u.]", row=1, col=1)
    fig.update_yaxes(title_text="Amplitude [a.u.]", row=2, col=1)
    fig.update_layout(title=title, height=750, template="seaborn", hovermode="x unified", showlegend=False)
    _show_plotly(fig, save)


def plot_eda(
    df: pd.DataFrame,
    title: str = "",
    save: str | None = None,
) -> None:
    """Electrodermal activity [uS] over time [min]."""
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=df["Time_min"], y=df["eda"], mode="lines", line=dict(color="#b4a31f", width=1.5)))
    fig.update_layout(
        title=title,
        xaxis_title="Time[min]",
        yaxis_title="Electrodermal Activity Activity [µS]",
        template="seaborn",
        hovermode="x",
    )
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.06), showspikes=True, spikemode="across")
    _show_plotly(fig, save)


def plot_temp(
    df: pd.DataFrame,
    title: str = "",
    save: str | None = None,
) -> None:
    """Skin temperature [C] over time [min]; values <= 25 C (watch off the wrist) are not drawn."""
    fig = go.Figure()
    df = df[df["temperature"] > 25]
    # go.Scatter (SVG, anti-aliased) instead of Scattergl (WebGL) - WebGL draws
    # the 0.02 °C sensor steps as jagged pixels
    fig.add_trace(
        go.Scatter(
            x=df["Time_min"],
            y=df["temperature"],
            mode="lines",
            line=dict(color="#18b832", width=1.5),
            name="Temperature",
            hovertemplate="%{y:.2f} °C<extra></extra>",
        )
    )
    fig.update_layout(
        title=title, xaxis_title="Time [min]", yaxis_title="Temperature [°C]", template="seaborn", hovermode="x"
    )
    fig.update_xaxes(rangeslider=dict(visible=True, thickness=0.05))
    fig.update_yaxes(tickformat=".2f")
    _show_plotly(fig, save)


def plot_acc(
    df: pd.DataFrame,
    title: str = "",
    save: str | None = None,
) -> None:
    """Accelerometer axes x, y, z (units of 1/64 g) and the magnitude sqrt(x^2 + y^2 + z^2)."""
    acc_mag = np.sqrt(df["x"] ** 2 + df["y"] ** 2 + df["z"] ** 2)
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=df["Time_min"], y=df["x"], name="X Axis", line=dict(dash="dot", width=1)))
    fig.add_trace(go.Scattergl(x=df["Time_min"], y=df["y"], name="Y Axis", line=dict(dash="dot", width=1)))
    fig.add_trace(go.Scattergl(x=df["Time_min"], y=df["z"], name="Z Axis", line=dict(dash="dot", width=1)))
    fig.add_trace(go.Scattergl(x=df["Time_min"], y=acc_mag, name="Magnitude", line=dict(color="black", width=1.5)))
    fig.update_layout(title=title, xaxis_title="Time [min]", yaxis_title="Acceleration [g]", template="seaborn")
    _show_plotly(fig, save)


# --------------------------------------------------------------------------- #
# GROUP PLOTS
# --------------------------------------------------------------------------- #
_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _group_subtitle(n_subjects: int, bin_sec: float, individual: bool = True) -> str:
    parts = [f"N = {n_subjects}", "bold line = group mean", "ribbon = ±1 SD"]
    if individual:
        parts.append("thin lines = individual subjects")
    parts.append(f"{bin_sec:g} s bins")
    return " · ".join(parts)


def _add_group_panel(
    fig: go.Figure,
    binned: pd.DataFrame,
    stats: pd.DataFrame,
    color: str,
    name: str,
    row: int | None = None,
    col: int | None = None,
    show_individual: bool = True,
    legend: bool = False,
    clip_low: float | None = None,
    ribbon_alpha: float = 0.25,
    hover_subject: bool = False,
) -> None:
    """Faint subjects + ±1 SD ribbon + bold mean on one axis.

    All subjects are ONE trace (fast, no per-subject legend/tooltip); subjects and
    ribbon have hover disabled, so the tooltip shows only the group mean.
    """
    kw = dict(row=row, col=col) if row else {}
    if show_individual and hover_subject:
        # one trace per subject: hovering a line shows only that subject's ID
        for k, (sid, g) in enumerate(binned.groupby("subject", sort=False)):
            fig.add_trace(
                go.Scattergl(
                    x=g["t_min"],
                    y=g["v"],
                    mode="lines",
                    line=dict(width=0.9, color=_rgba(color, 0.30)),
                    name="Individual subjects",
                    legendgroup=f"{name}-subjects",
                    showlegend=(legend and k == 0),
                    hovertemplate=f"<b>{sid}</b><br>%{{y:.3g}} at %{{x:.2f}} min<extra></extra>",
                ),
                **kw,
            )
    elif show_individual:
        xs, ys = [], []
        for _, g in binned.groupby("subject", sort=False):
            xs += [g["t_min"].to_numpy(), [np.nan]]
            ys += [g["v"].to_numpy(), [np.nan]]
        fig.add_trace(
            go.Scattergl(
                x=np.concatenate(xs),
                y=np.concatenate(ys),
                mode="lines",
                line=dict(width=0.7, color=_rgba(color, 0.18)),
                hoverinfo="skip",
                name="Individual subjects",
                legendgroup=name,
                showlegend=legend,
            ),
            **kw,
        )

    lower = stats["lower"].clip(lower=clip_low) if clip_low is not None else stats["lower"]
    fig.add_trace(
        go.Scatter(
            x=np.concatenate([stats["t_min"], stats["t_min"][::-1]]),
            y=np.concatenate([stats["upper"], lower[::-1]]),
            fill="toself",
            mode="lines",
            line=dict(width=0),
            fillcolor=_rgba(color, ribbon_alpha),
            hoverinfo="skip",
            legendgroup=name,
            showlegend=False,
        ),
        **kw,
    )

    fig.add_trace(
        go.Scatter(
            x=stats["t_min"],
            y=stats["mean"],
            mode="lines",
            name=name,
            legendgroup=name,
            showlegend=legend,
            line=dict(color=color, width=2.2),
            customdata=np.column_stack([stats["std"], stats["n"]]),
            hovertemplate=(f"{name}: %{{y:.3g}} ± %{{customdata[0]:.2g}} SD  (n=%{{customdata[1]}})<extra></extra>"),
        ),
        **kw,
    )


def _group_layout(
    fig: go.Figure, title: str, subtitle: str, height: int, hovermode: str = "x", showlegend: bool = True
) -> None:
    fig.update_layout(
        title=dict(text=f"{title}<br><sup>{subtitle}</sup>", x=0.01, xanchor="left"),
        height=height,
        template="seaborn",
        hovermode=hovermode,
        showlegend=showlegend,
        margin=dict(t=95, l=80, r=30, b=60),
        hoverlabel=dict(font_size=12, namelength=-1),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1),
    )
    fig.update_xaxes(hoverformat=".2f")


def _prep(
    df: pd.DataFrame, col: str, bin_sec: float, min_n: int, agg: str = "mean"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    binned = bin_by_subject(df, col, bin_sec=bin_sec, agg=agg)
    return binned, group_stats(binned, min_n=min_n)


def plot_group(
    df_group: pd.DataFrame,
    signal_col: str,
    title: str = "",
    save: str | None = None,
    bin_sec: float = 1.0,
    min_n: int = 3,
    show_individual: bool = True,
    show_stats: bool = True,
    ylabel: str | None = None,
    color: str = "#1f77b4",
    agg: str = "mean",
    hover_subject: bool = True,
) -> None:
    """One signal for a whole group: faint subjects, bold mean, ±1 SD ribbon.

    No smoothing - only aggregation into ``bin_sec`` bins. ``min_n`` hides the
    tail where fewer than min_n subjects still have data (use 1 to show all).
    A statistics table is shown under the plot (``show_stats``).
    """
    binned, stats = _prep(df_group, signal_col, bin_sec, min_n, agg)
    n = binned["subject"].nunique()
    if not title:
        title = f"Group Analysis: {signal_col.upper()} (N = {n})"
    fig = go.Figure()
    _add_group_panel(
        fig,
        binned,
        stats,
        color,
        "Group mean",
        show_individual=show_individual,
        legend=True,
        hover_subject=hover_subject,
    )
    fig.update_xaxes(title_text="Time [min]", rangeslider=dict(visible=True, thickness=0.06))
    fig.update_yaxes(title_text=ylabel or signal_col.upper())
    # "closest" = tooltip only for the line under the cursor (needed to identify subjects)
    _group_layout(
        fig,
        title,
        _group_subtitle(n, bin_sec, show_individual),
        520,
        hovermode="closest" if hover_subject else "x unified",
    )
    _show_plotly(fig, save)
    if show_stats:
        display_stats(
            describe_group(df_group, [signal_col], bin_sec=bin_sec, min_n=min_n), caption=f"{title} - summary"
        )


def _group_rows(
    df: pd.DataFrame,
    cols: Sequence[str],
    labels: Sequence[str],
    title: str,
    bin_sec: float,
    min_n: int,
    show_individual: bool,
    show_stats: bool,
    save: str | None,
    colors: Sequence[str] | None = None,
    clip_low: float | None = None,
    row_height: int = 170,
    hover_subject: bool = True,
) -> None:
    """Multi-row group figure (one row per column), like plot_eeg for one subject."""
    n = len(cols)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.03)
    for i, (c, lab) in enumerate(zip(cols, labels), start=1):
        binned, stats = _prep(df, c, bin_sec, min_n)
        _add_group_panel(
            fig,
            binned,
            stats,
            colors[i - 1] if colors else _PALETTE[(i - 1) % 8],
            lab,
            row=i,
            col=1,
            show_individual=show_individual,
            clip_low=clip_low,
            hover_subject=hover_subject,
        )
        fig.update_yaxes(title_text=lab, title_standoff=6, row=i, col=1)
    fig.update_xaxes(title_text="Time [min]", row=n, col=1)
    _group_layout(
        fig,
        title,
        _group_subtitle(df[SUBJECT_COL].nunique(), bin_sec, show_individual),
        max(520, row_height * n + 140),
        showlegend=False,
        hovermode="closest" if hover_subject else "x",
    )
    _show_plotly(fig, save)
    if show_stats:
        display_stats(describe_group(df, cols, bin_sec=bin_sec, min_n=min_n), caption=f"{title} - summary")


def plot_group_eeg(
    df_group: pd.DataFrame,
    title: str = "EEG - group",
    save: str | None = None,
    bin_sec: float = 1.0,
    min_n: int = 3,
    show_individual: bool = True,
    show_stats: bool = True,
) -> None:
    """EEG bands for a group, one row per band."""
    bands = [b for b in EEG_BANDS if b in df_group.columns]
    _group_rows(
        df_group, bands, bands, title, bin_sec, min_n, show_individual, show_stats, save, clip_low=0, row_height=125
    )


def plot_group_markers(
    df_group: pd.DataFrame,
    title: str = "Attention and Meditation - group",
    save: str | None = None,
    bin_sec: float = 1.0,
    min_n: int = 3,
    show_individual: bool = False,
    show_stats: bool = True,
) -> None:
    """Attention and Meditation for a group, overlaid on one axis."""
    markers = [m for m in EEG_MARKERS if m in df_group.columns]
    fig = go.Figure()
    for i, m in enumerate(markers):
        binned, stats = _prep(df_group, m, bin_sec, min_n)
        _add_group_panel(
            fig, binned, stats, _PALETTE[i], m, show_individual=show_individual, legend=True, ribbon_alpha=0.18
        )
    if markers and df_group[markers].max().max() <= 100:
        fig.update_yaxes(range=[0, 100])
    fig.update_xaxes(title_text="Time [min]", rangeslider=dict(visible=True, thickness=0.05))
    fig.update_yaxes(title_text="eSense value [0-100]")
    _group_layout(
        fig,
        title,
        _group_subtitle(df_group[SUBJECT_COL].nunique(), bin_sec, show_individual),
        500,
        hovermode="x unified",
    )
    _show_plotly(fig, save)
    if show_stats:
        display_stats(describe_group(df_group, markers, bin_sec=bin_sec, min_n=min_n), caption=f"{title} - summary")


def plot_group_eda(df_group: pd.DataFrame, title: str = "EDA - group", **kw: Any) -> None:
    """EDA of several participants (stacked group DataFrame), see :func:`plot_group`."""
    plot_group(df_group, "eda", title, ylabel="Electrodermal Activity [µS]", color="#b4a31f", **kw)


def plot_group_temp(df_group: pd.DataFrame, title: str = "Temperature - group", **kw: Any) -> None:
    """Skin temperature of several participants (values > 25 C), see :func:`plot_group`."""
    plot_group(
        df_group[df_group["temperature"] > 25], "temperature", title, ylabel="Temperature [°C]", color="#18b832", **kw
    )


def plot_group_acc(
    df_group: pd.DataFrame,
    title: str = "Accelerometer - group",
    save: str | None = None,
    bin_sec: float = 1.0,
    min_n: int = 3,
    show_individual: bool = True,
    show_stats: bool = True,
) -> None:
    """Accelerometer for a group: X, Y, Z and magnitude, one row each."""
    df = df_group.assign(magnitude=np.sqrt(df_group["x"] ** 2 + df_group["y"] ** 2 + df_group["z"] ** 2))
    _group_rows(
        df,
        ["x", "y", "z", "magnitude"],
        ["X [g]", "Y [g]", "Z [g]", "|a| [g]"],
        title,
        bin_sec,
        min_n,
        show_individual,
        show_stats,
        save,
        colors=["#1f77b4", "#ff7f0e", "#2ca02c", "#222222"],
    )


def plot_group_bvp(
    df_group: pd.DataFrame,
    title: str = "BVP - group",
    save: str | None = None,
    amp_bin_sec: float = 5.0,
    detail_window_sec: float = 10.0,
    n_detail: int = 6,
    min_n: int = 3,
    show_stats: bool = True,
) -> None:
    """BVP for a group.

    Averaging raw BVP across subjects is meaningless (pulses are out of phase and
    cancel), so the top row shows pulse amplitude (SD of BVP per ``amp_bin_sec``)
    as group mean ± SD, the bottom row the raw waveform of the first ``n_detail``
    subjects.
    """
    binned, stats = _prep(df_group, "bvp", amp_bin_sec, min_n, agg="std")
    fig = make_subplots(
        rows=2,
        cols=1,
        vertical_spacing=0.16,
        row_heights=[0.5, 0.5],
        subplot_titles=(
            f"Pulse amplitude (SD of BVP per {amp_bin_sec:g} s) - group",
            f"Raw pulse waveform - first {detail_window_sec:g} s, {n_detail} subjects",
        ),
    )
    _add_group_panel(fig, binned, stats, "#d62728", "Pulse amplitude", row=1, col=1)
    t = time_seconds(df_group)
    for i, sid in enumerate(list(dict.fromkeys(df_group[SUBJECT_COL]))[:n_detail]):
        m = (df_group[SUBJECT_COL] == sid) & (t <= detail_window_sec)
        fig.add_trace(
            go.Scattergl(
                x=t[m],
                y=df_group.loc[m, "bvp"],
                mode="lines",
                name=str(sid),
                line=dict(width=1.2, color=_PALETTE[i % 8]),
                hovertemplate=f"{sid}: %{{y:.1f}}<extra></extra>",
            ),
            row=2,
            col=1,
        )
    fig.update_xaxes(title_text="Time [min]", row=1, col=1)
    fig.update_xaxes(title_text="Time [s]", row=2, col=1)
    fig.update_yaxes(title_text="Amplitude [a.u.]", row=1, col=1)
    fig.update_yaxes(title_text="BVP [a.u.]", row=2, col=1)
    _group_layout(fig, title, _group_subtitle(binned["subject"].nunique(), amp_bin_sec, False), 800)
    fig.update_layout(legend=dict(orientation="v", y=0.2, x=1.01))
    _show_plotly(fig, save)
    if show_stats:
        amp = pd.DataFrame({SUBJECT_COL: binned["subject"], "Time_sec": binned["t"], "pulse_amplitude": binned["v"]})
        display_stats(
            describe_group(amp, ["pulse_amplitude"], bin_sec=amp_bin_sec, min_n=min_n),
            caption=f"{title} - summary (pulse amplitude)",
        )


def plot_temp_features(
    df: pd.DataFrame,
    column: str = "temperature",
    subject_col: str | None = None,
    trim_start_sec: float = 120.0,
    ncols: int = 4,
    max_subjects: int | None = None,
    step: int = 4,
    title: str = "Temperature - extracted features",
    save: str | None = None,
) -> None:
    """Check temp_mean / temp_slope visually: filtered signal, mean (dotted black),
    fitted slope (red), grey = trimmed start. subject_col=None -> one recording."""
    groups = [("", df)] if subject_col is None else list(df.groupby(subject_col, sort=False))
    if max_subjects:
        groups = groups[:max_subjects]
    items, titles = [], []
    for sid, g in groups:
        g = _sorted_subject(g)
        f = temp_features(g, column, trim_start_sec=trim_start_sec)
        t_sec = time_seconds(g).to_numpy()
        t_min, y = t_sec / 60.0, g[column].to_numpy(float)
        ok = np.isfinite(y) & (t_sec >= t_sec[0] + trim_start_sec)
        fit = np.polyfit(t_min[ok], y[ok], 1) if ok.sum() >= 10 else None
        items.append((t_min, y, ok, fit, f, t_min[0] + trim_start_sec / 60.0))
        titles.append(
            f"{sid}<br><sup>mean {f['temp_mean']:.2f} · slope {f['temp_slope']:+.3f} °C/min</sup>"
            if np.isfinite(f["temp_mean"])
            else f"{sid}<br><sup>no valid data</sup>"
        )
    nrows, ncols = _grid(len(items), ncols)
    fig = make_subplots(
        rows=nrows, cols=ncols, subplot_titles=titles, horizontal_spacing=0.05, vertical_spacing=_vspace(nrows)
    )
    for k, (t_min, y, ok, fit, f, trim_end) in enumerate(items):
        r, c = k // ncols + 1, k % ncols + 1
        fig.add_trace(
            go.Scattergl(
                x=t_min[::step], y=y[::step], mode="lines", line=dict(color="#18b832", width=1), showlegend=False
            ),
            row=r,
            col=c,
        )
        fig.add_vrect(x0=t_min[0], x1=trim_end, fillcolor="grey", opacity=0.18, line_width=0, row=r, col=c)
        if np.isfinite(f["temp_mean"]):
            fig.add_hline(y=f["temp_mean"], line_dash="dot", line_color="black", line_width=1, row=r, col=c)
        if fit is not None:
            xs = np.array([t_min[ok][0], t_min[ok][-1]])
            fig.add_trace(
                go.Scatter(
                    x=xs, y=np.polyval(fit, xs), mode="lines", line=dict(color="#d62728", width=2), showlegend=False
                ),
                row=r,
                col=c,
            )
    fig.update_annotations(font_size=11)
    fig.update_layout(title=title, height=nrows * 230 + 100, template="seaborn", margin=dict(t=90))
    _show_plotly(fig, save)


def plot_eda_features(
    df: pd.DataFrame,
    column: str = "eda",
    subject_col: str | None = None,
    sampling_rate: float = 4.0,
    ncols: int = 4,
    max_subjects: int | None = None,
    step: int = 2,
    min_amplitude: float = 0.01,
    title: str = "EDA - extracted features",
    save: str | None = None,
) -> None:
    """Check SCL / SCR: grey = signal, line = tonic (SCL), red dots = counted SCRs
    (amplitude >= min_amplitude uS), grey x = smaller peaks that are NOT counted."""
    groups = [("", df)] if subject_col is None else list(df.groupby(subject_col, sort=False))
    if max_subjects:
        groups = groups[:max_subjects]
    items, titles = [], []
    for sid, g in groups:
        g = _sorted_subject(g)
        t_min = (time_seconds(g) / 60.0).to_numpy()
        try:
            f = eda_feature_extraction(g, sampling_rate, column, min_amplitude=min_amplitude)
            items.append((t_min, f["signals"]))
            titles.append(
                f"{sid}<br><sup>SCL {f['SCL_mean']:.2f} µS · {f['SCR_peaks_count']} SCR "
                f"({f['SCR_peaks_per_min']:.1f}/min)</sup>"
            )
        except Exception as e:  # noqa: BLE001 - the failure is shown in the panel title, the grid goes on
            items.append((t_min, None))
            titles.append(f"{sid}<br><sup>FAILED: {type(e).__name__}</sup>")
    nrows, ncols = _grid(len(items), ncols)
    fig = make_subplots(
        rows=nrows, cols=ncols, subplot_titles=titles, horizontal_spacing=0.05, vertical_spacing=_vspace(nrows)
    )
    for k, (t_min, s) in enumerate(items):
        if s is None:
            continue
        r, c = k // ncols + 1, k % ncols + 1
        fig.add_trace(
            go.Scattergl(
                x=t_min[::step],
                y=s["EDA_Clean"].to_numpy()[::step],
                mode="lines",
                line=dict(color="#aaaaaa", width=1),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scattergl(
                x=t_min[::step],
                y=s["EDA_Tonic"].to_numpy()[::step],
                mode="lines",
                line=dict(color="#b4a31f", width=2),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        small = np.flatnonzero((s["SCR_Peaks"].to_numpy() == 1) & (s["SCR_Valid"].to_numpy() == 0))
        pk = np.flatnonzero(s["SCR_Valid"].to_numpy() == 1)
        fig.add_trace(
            go.Scatter(
                x=t_min[small],
                y=s["EDA_Clean"].to_numpy()[small],
                mode="markers",
                marker=dict(color="#888888", size=4, symbol="x"),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
        fig.add_trace(
            go.Scatter(
                x=t_min[pk],
                y=s["EDA_Clean"].to_numpy()[pk],
                mode="markers",
                marker=dict(color="#d62728", size=5),
                showlegend=False,
            ),
            row=r,
            col=c,
        )
    fig.update_annotations(font_size=11)
    fig.update_layout(title=title, height=nrows * 230 + 100, template="seaborn", margin=dict(t=90))
    _show_plotly(fig, save)


class _HrDiagnostics(NamedTuple):
    """Data behind :func:`plot_hr_subject` (peaks within the edges, IBIs and per-window HR)."""

    fs: float
    n: int
    filtered: np.ndarray
    p: np.ndarray
    ibi: np.ndarray
    valid: np.ndarray
    w: pd.DataFrame
    bad_w: pd.DataFrame
    t0: float
    why: str


def _hr_diagnostics(
    df: pd.DataFrame,
    bvp_col: str,
    fs: float | None,
    win_sec: float,
    step_sec: float,
    edge_sec: float,
    t0: float | None,
    **kw: Any,
) -> _HrDiagnostics:
    """Filters the BVP, detects beats, validates IBIs and windows, and picks the start of the shown segment."""
    t = time_seconds(df).to_numpy()
    order = np.argsort(t, kind="stable")
    x = df[bvp_col].to_numpy(float)[order]
    fs = fs if fs is not None else float(1.0 / np.median(np.diff(t[order])))
    n = len(x)
    filtered, peaks = bvp_filter_and_peaks(x, fs, edge_sec=edge_sec)
    r = hr_from_peaks(peaks, fs, edge_sec, n / fs - edge_sec, **kw)
    w = hr_windows(peaks, fs, n, win_sec, step_sec, edge_sec, **kw)
    p = peaks[(peaks >= edge_sec * fs) & (peaks < (n / fs - edge_sec) * fs)]
    ibi, valid = r["ibi"], r["valid"]
    bad_w = w[~w["ok"]] if len(w) else w
    if t0 is None:
        t0 = float(bad_w["t_start"].iloc[0]) if len(bad_w) else edge_sec
    why = "first rejected window" if (len(bad_w) and t0 == float(bad_w["t_start"].iloc[0])) else "start"
    return _HrDiagnostics(fs, n, filtered, p, ibi, valid, w, bad_w, t0, why)


def plot_hr_subject(
    df: pd.DataFrame,
    bvp_col: str = "bvp",
    fs: float | None = None,
    win_sec: float = 60.0,
    step_sec: float = 60.0,
    edge_sec: float = 3.0,
    t0: float | None = None,
    view_sec: float = 20.0,
    title: str = "",
    save: str | None = None,
    **kw: Any,
) -> None:
    """Diagnostics of HR for ONE subject (raw BVP DataFrame), three panels:

    1. filtered BVP + peaks (green = accepted IBI, red x = rejected); starts at the first
       REJECTED window if there is one, else at the beginning (override with ``t0``);
    2. beat-to-beat HR (accepted / rejected);
    3. HR per window, red = rejected window.

    ``**kw`` are passed to :func:`signals.feature_extraction.hr_from_peaks` (e.g. ``**FC['hr']``).
    """
    fs, n, filtered, p, ibi, valid, w, bad_w, t0, why = _hr_diagnostics(
        df, bvp_col, fs, win_sec, step_sec, edge_sec, t0, **kw
    )

    fig = make_subplots(
        rows=3,
        cols=1,
        vertical_spacing=0.11,
        row_heights=[0.38, 0.31, 0.31],
        subplot_titles=(
            f"Filtered BVP + peaks ({view_sec:g} s from {t0:g} s: {why})",
            "Beat-to-beat HR (60 / IBI)",
            f"HR per {win_sec:g} s window (red = rejected)",
        ),
    )
    ts = np.arange(n) / fs
    seg = (ts >= t0) & (ts < t0 + view_sec)
    fig.add_trace(
        go.Scattergl(x=ts[seg], y=filtered[seg], mode="lines", line=dict(width=1.2, color="#d62728"), showlegend=False),
        row=1,
        col=1,
    )
    if len(p) >= 2:
        status = np.r_[True, valid]
        pv = np.flatnonzero((p / fs >= t0) & (p / fs < t0 + view_sec))
        for flag, sym, col, name in [
            (True, "triangle-down", "#2ca02c", "accepted"),
            (False, "x", "#444444", "rejected"),
        ]:
            sel = pv[status[pv] == flag]
            fig.add_trace(
                go.Scatter(
                    x=p[sel] / fs,
                    y=filtered[p[sel]],
                    mode="markers",
                    name=name,
                    marker=dict(symbol=sym, size=9, color=col),
                ),
                row=1,
                col=1,
            )
        t_beat, hr_beat = p[1:] / fs / 60.0, 60.0 / ibi
        fig.add_trace(
            go.Scattergl(
                x=t_beat[valid],
                y=hr_beat[valid],
                mode="markers",
                name="accepted IBI",
                marker=dict(size=3, color="#1f77b4"),
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scattergl(
                x=t_beat[~valid],
                y=hr_beat[~valid],
                mode="markers",
                name="rejected IBI",
                marker=dict(symbol="x", size=5, color="#888888"),
                showlegend=False,
            ),
            row=2,
            col=1,
        )
    fig.update_yaxes(range=[30, 200], row=2, col=1)
    for _, b in bad_w.iterrows():
        fig.add_vrect(
            x0=b["t_start"] / 60, x1=b["t_end"] / 60, fillcolor="red", opacity=0.15, line_width=0, row=3, col=1
        )
    good = w[w["ok"]] if len(w) else w
    if len(good):
        fig.add_trace(
            go.Scatter(
                x=(good["t_start"] + good["t_end"]) / 120.0,
                y=good["hr_mean"],
                mode="lines+markers",
                customdata=good["coverage"],
                showlegend=False,
                hovertemplate="%{y:.1f} bpm<br>coverage %{customdata:.0%}<extra></extra>",
            ),
            row=3,
            col=1,
        )
    fig.update_xaxes(title_text="Time [s]", row=1, col=1)
    fig.update_xaxes(title_text="Time [min]", row=2, col=1)
    fig.update_xaxes(title_text="Time [min]", row=3, col=1)
    fig.update_yaxes(title_text="BVP [a.u.]", row=1, col=1)
    fig.update_yaxes(title_text="HR [bpm]", row=2, col=1)
    fig.update_yaxes(title_text="HR [bpm]", row=3, col=1)
    fig.update_layout(
        title=title or "HR diagnostics",
        height=820,
        template="seaborn",
        legend=dict(orientation="h", y=1.08, x=1, xanchor="right"),
    )
    _show_plotly(fig, save)


def plot_feature_strip(
    features: pd.DataFrame,
    columns: Sequence[str],
    group_col: str = "pain_type",
    id_col: str = SUBJECT_COL,
    ncols: int = 4,
    title: str = "Extracted features",
    save: str | None = None,
) -> None:
    """Distribution of every feature (box + one point per subject; hover = subject id)."""
    columns = list(columns)
    nrows, ncols = _grid(len(columns), ncols)
    fig = make_subplots(
        rows=nrows, cols=ncols, subplot_titles=columns, horizontal_spacing=0.06, vertical_spacing=_vspace(nrows, 0.12)
    )
    groups = list(features[group_col].dropna().unique()) if group_col in features.columns else [None]
    for i, c in enumerate(columns):
        r, cc = i // ncols + 1, i % ncols + 1
        for j, gname in enumerate(groups):
            sub = features if gname is None else features[features[group_col] == gname]
            col = _PALETTE[j % len(_PALETTE)]
            fig.add_trace(
                go.Box(
                    y=sub[c],
                    name=str(gname),
                    boxpoints="all",
                    jitter=0.4,
                    pointpos=0,
                    marker=dict(color=col, size=5),
                    line=dict(color=col),
                    text=sub[id_col].astype(str),
                    hovertemplate="%{text}<br>%{y:.3g}<extra></extra>",
                    showlegend=False,
                ),
                row=r,
                col=cc,
            )
    fig.update_annotations(font_size=12)
    fig.update_layout(title=title, height=nrows * 300 + 100, template="seaborn")
    _show_plotly(fig, save)


def plot_feature_bars(
    features: pd.DataFrame,
    column: str,
    id_col: str = SUBJECT_COL,
    threshold: float | None = None,
    higher_is_better: bool = True,
    title: str = "",
    save: str | None = None,
) -> None:
    """One bar per subject, sorted; bars beyond ``threshold`` (the bad side) are red."""
    d = features[[id_col, column]].dropna().sort_values(column)
    bad = np.zeros(len(d), bool)
    if threshold is not None:
        bad = (d[column] < threshold).to_numpy() if higher_is_better else (d[column] > threshold).to_numpy()
    fig = go.Figure(
        go.Bar(
            x=d[id_col].astype(str),
            y=d[column],
            marker_color=np.where(bad, "#d62728", "#1f77b4"),
            hovertemplate="%{x}<br>%{y:.3g}<extra></extra>",
        )
    )
    if threshold is not None:
        fig.add_hline(y=threshold, line_dash="dash", line_color="black")
    miss = int(features[column].isna().sum())
    fig.update_layout(
        title=f"{title or column}<br><sup>{len(d)} subjects"
        f"{f', {miss} with NaN (not shown)' if miss else ''}"
        f"{f', {int(bad.sum())} beyond threshold' if threshold is not None else ''}</sup>",
        yaxis_title=column,
        template="seaborn",
        height=450,
    )
    _show_plotly(fig, save)


def plot_window_usability(
    windows: pd.DataFrame, id_col: str = SUBJECT_COL, title: str = "Usable analysis windows", save: str | None = None
) -> None:
    """One heatmap per modality: rows = participants, columns = windows; dark = usable window.

    Participants are sorted by their number of usable windows (worst at the bottom), so
    recordings that lose most windows are easy to spot. Input: window table of feature_table().
    """
    mods = [m for m in ("eeg", "bvp", "eda") if m in set(windows["modality"])]
    fig = make_subplots(rows=1, cols=len(mods), subplot_titles=[m.upper() for m in mods], horizontal_spacing=0.08)
    for k, m in enumerate(mods, 1):
        d = windows[windows["modality"] == m].assign(t_min=lambda x: x["start_s"] / 60.0)
        z = d.pivot_table(index=id_col, columns="t_min", values="usable", aggfunc="first").astype(float)
        z = z.loc[z.sum(axis=1).sort_values().index]
        fig.add_trace(
            go.Heatmap(
                z=z.to_numpy(),
                x=z.columns,
                y=z.index.astype(str),
                zmin=0,
                zmax=1,
                colorscale=[[0, "#f4cccc"], [1, "#1f4e79"]],
                showscale=False,
                hovertemplate="%{y} @ %{x:.0f} min<br>usable = %{z}<extra></extra>",
            ),
            row=1,
            col=k,
        )
        fig.update_xaxes(title_text="Window start [min]", row=1, col=k)
    n = windows[id_col].nunique()
    fig.update_layout(
        title=f"{title}<br><sup>dark = usable, light = rejected, blank = no data</sup>",
        height=max(420, 14 * n + 170),
        template="seaborn",
    )
    _show_plotly(fig, save)
