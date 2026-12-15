"""Step 5 figures (plotly): forest plot, features by pain group / intensity, effect heatmap, CCA loadings,
every combination of features vs pain, pain types (box plots, eta^2), PERMANOVA.

All effect heatmaps use the full scale -1 ... 1 (EFFECT_RANGE), so the colour shows the real size of an
effect: ``|0.1|`` small, ``|0.3|`` medium, ``|0.5|`` large. Every heatmap cell also shows its p and FDR q (or p_max).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

RAW, ADJ = "#4c78a8", "#e45756"
EFFECT_RANGE = (-1.0, 1.0)  # colour scale of every effect heatmap (full range of delta and rho)
EFFECT_LABEL = {"pain_group": "Cliff's δ (pain vs no pain)", "pain_now": "Cliff's δ (current pain vs none)"}


def plot_forest(results: pd.DataFrame, title: str = "Pain vs physiology: effect sizes with 95% CI") -> go.Figure:
    """One panel per pain variable; per feature the unadjusted (circle) and adjusted (diamond) effect.

    Points right of 0: the feature is higher with (more) pain. A CI crossing 0 = not significant.
    """
    pvars = list(dict.fromkeys(results["pain_variable"]))
    fig = make_subplots(
        rows=1,
        cols=len(pvars),
        shared_yaxes=True,
        horizontal_spacing=0.04,
        subplot_titles=[EFFECT_LABEL.get(p, f"Spearman ρ with {p}") for p in pvars],
    )
    for j, pv in enumerate(pvars, start=1):
        r = results[results["pain_variable"] == pv]
        for label, cols, color, sym, off in [
            ("unadjusted", ("effect", "ci_low", "ci_high"), RAW, "circle", -0.15),
            ("adjusted", ("effect_adj", "ci_adj_low", "ci_adj_high"), ADJ, "diamond", 0.15),
        ]:
            e, lo, hi = (r[c].to_numpy(float) for c in cols)
            ypos = np.arange(len(r)) + off
            fig.add_trace(
                go.Scatter(
                    x=e,
                    y=ypos,
                    mode="markers",
                    marker=dict(color=color, symbol=sym, size=9),
                    name=label,
                    legendgroup=label,
                    showlegend=j == 1,
                    error_x=dict(type="data", symmetric=False, array=hi - e, arrayminus=e - lo, color=color),
                    customdata=np.column_stack(
                        [
                            r["feature"],
                            r["p" if label == "unadjusted" else "p_adj"],
                            r["q" if label == "unadjusted" else "q_adj"],
                        ]
                    ),
                    hovertemplate=(
                        "%{customdata[0]}<br>effect %{x:.2f}<br>p %{customdata[1]:.3f}, q %{customdata[2]:.3f}"
                    ),
                ),
                row=1,
                col=j,
            )
        fig.add_vline(x=0, line=dict(color="grey", dash="dot"), row=1, col=j)
        fig.update_xaxes(range=[-1, 1], row=1, col=j)
    feats = list(dict.fromkeys(results["feature"]))
    fig.update_yaxes(tickvals=list(range(len(feats))), ticktext=feats, autorange="reversed")
    fig.update_layout(title=title, height=120 + 45 * len(feats), legend=dict(orientation="h", y=-0.15))
    return fig


def plot_by_pain_group(df: pd.DataFrame, features: Sequence[str], group: str = "pain_group") -> go.Figure:
    """Box + points of every feature for no pain (0) vs pain (1)."""
    long = df[[group, *features]].melt(id_vars=group, var_name="feature").dropna()
    long[group] = long[group].map({0: "no pain", 1: "pain"}).fillna(long[group])
    fig = px.box(
        long,
        x=group,
        y="value",
        color=group,
        facet_col="feature",
        facet_col_wrap=3,
        points="all",
        category_orders={group: ["no pain", "pain"]},
        height=300 * int(np.ceil(len(features) / 3)),
    )
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(showlegend=False, title="Features in participants without and with pain")
    return fig


def plot_by_intensity(df: pd.DataFrame, features: Sequence[str], outcome: str = "PPI_Score") -> go.Figure:
    """Box + points of every feature per pain level."""
    long = df[[outcome, *features]].melt(id_vars=outcome, var_name="feature").dropna()
    fig = px.box(
        long,
        x=outcome,
        y="value",
        facet_col="feature",
        facet_col_wrap=3,
        points="all",
        height=300 * int(np.ceil(len(features) / 3)),
    )
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_xaxes(dtick=1)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(title=f"Features by pain level ({outcome})")
    return fig


def plot_effect_heatmap(
    results: pd.DataFrame,
    value: str = "effect",
    q: str = "q",
    title: str = "Exploratory associations (stars: q < 0.05)",
) -> go.Figure:
    """Features x pain variables; colour = effect (scale -1 ... 1), text = effect (* when q < 0.05) and
    the uncorrected p; hover = p and q."""
    p_col = "p_adj" if value == "effect_adj" else "p"
    piv = results.pivot(index="feature", columns="pain_variable", values=value)
    qv = results.pivot(index="feature", columns="pain_variable", values=q).reindex_like(piv)
    pv = results.pivot(index="feature", columns="pain_variable", values=p_col).reindex_like(piv)
    text = np.where(
        piv.notna(),
        "<b>" + piv.round(2).astype(str) + np.where(qv < 0.05, "*", "") + "</b><br>p=" + pv.round(3).astype(str),
        "",
    )
    fig = go.Figure(
        go.Heatmap(
            z=piv.to_numpy(),
            x=piv.columns,
            y=piv.index,
            zmin=EFFECT_RANGE[0],
            zmax=EFFECT_RANGE[1],
            colorscale="RdBu_r",
            text=text,
            texttemplate="%{text}",
            customdata=np.dstack([pv.to_numpy(), qv.to_numpy()]),
            hovertemplate="%{y} × %{x}<br>effect %{z:.2f}<br>p %{customdata[0]:.3f}, q %{customdata[1]:.3f}"
            "<extra></extra>",
            colorbar=dict(title="effect"),
            xgap=1,
            ygap=1,
        )
    )
    fig.update_layout(title=title, height=140 + 36 * len(piv), plot_bgcolor="white")
    return fig


def plot_cca_loadings(loadings: pd.DataFrame, r1: float, p: float) -> go.Figure:
    """Horizontal bars of the CCA loadings (correlation of each variable with its block's
    canonical variate), coloured by block; the title reports r and the permutation p.
    """
    fig = px.bar(
        loadings,
        x="loading",
        y="variable",
        color="block",
        orientation="h",
        title=f"First canonical dimension: r = {r1:.2f}, permutation p = {p:.3f}",
    )
    fig.update_xaxes(range=[-1, 1])
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_confirmatory_heatmap(
    results: pd.DataFrame, title: str = "Confirmatory tests: effect [95% CI], p and FDR q (* q < 0.05)"
) -> go.Figure:
    """6 features x 4 columns (pain vs no pain / intensity, each unadjusted and adjusted).

    Colour = effect on the full scale -1 ... 1 (red: higher with pain, blue: lower; pale = close to 0),
    text = effect, 95 % CI, p and q (FDR over the 12 tests), * = q < 0.05. The expected direction is
    shown next to each feature.
    """
    cols = [
        ("pain_group", "effect", "ci_low", "ci_high", "p", "q", "pain vs no pain<br>unadjusted"),
        ("pain_group", "effect_adj", "ci_adj_low", "ci_adj_high", "p_adj", "q_adj", "pain vs no pain<br>adjusted"),
        ("PPI_Score", "effect", "ci_low", "ci_high", "p", "q", "pain intensity<br>unadjusted"),
        ("PPI_Score", "effect_adj", "ci_adj_low", "ci_adj_high", "p_adj", "q_adj", "pain intensity<br>adjusted"),
    ]
    feats = list(dict.fromkeys(results["feature"]))
    arrow = {"higher": "↑", "lower": "↓"}
    exp = results.drop_duplicates("feature").set_index("feature").get("expected", pd.Series(dtype=str))
    ylab = [f"{f} (expected {arrow.get(exp.get(f), '?')})" for f in feats]
    z = np.full((len(feats), len(cols)), np.nan)
    text = np.full(z.shape, "", dtype=object)
    for j, (pv, e, lo, hi, p, q, _) in enumerate(cols):
        r = results[results["pain_variable"] == pv].set_index("feature")
        for i, f in enumerate(feats):
            if f in r.index and pd.notna(r.at[f, e]):
                z[i, j] = r.at[f, e]
                star = "*" if r.at[f, q] < 0.05 else ""
                text[i, j] = (
                    f"<b>{r.at[f, e]:.2f}{star}</b><br>[{r.at[f, lo]:.2f}, {r.at[f, hi]:.2f}]"
                    f"<br>p={r.at[f, p]:.2f}, q={r.at[f, q]:.2f}"
                )
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[c[6] for c in cols],
            y=ylab,
            zmin=EFFECT_RANGE[0],
            zmax=EFFECT_RANGE[1],
            colorscale="RdBu_r",
            text=text,
            texttemplate="%{text}",
            colorbar=dict(title="effect"),
            xgap=1,
            ygap=1,
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, height=160 + 75 * len(feats), plot_bgcolor="white")
    return fig


def plot_feature_combinations(
    results: pd.DataFrame, title: str = "Every combination of features vs pain", sig: str = "q"
) -> go.Figure:
    """One panel per pain variable: every combination as a point, x = number of features combined,
    y = effect (> 0: in the expected direction with pain). Filled red = ``sig`` < 0.05; hover = features, n, p.
    If the table has ``null_95`` (signs from the data), a grey dash marks the chance level of each combination.
    """
    pvars = list(dict.fromkeys(results["pain_variable"]))
    fig = make_subplots(
        rows=1,
        cols=len(pvars),
        shared_yaxes=True,
        horizontal_spacing=0.05,
        subplot_titles=[EFFECT_LABEL.get(p, f"Spearman ρ with {p}") for p in pvars],
    )
    rng = np.random.default_rng(0)
    for j, pv in enumerate(pvars, start=1):
        r = results[results["pain_variable"] == pv]
        jitter = r["k"] + rng.uniform(-0.15, 0.15, len(r))
        if "null_95" in r:
            fig.add_trace(
                go.Scatter(
                    x=jitter,
                    y=r["null_95"],
                    mode="markers",
                    name="chance level (95th pct.)",
                    marker=dict(symbol="line-ew-open", size=12, color="grey"),
                    showlegend=j == 1,
                    hoverinfo="skip",
                ),
                row=1,
                col=j,
            )
        fig.add_trace(
            go.Scatter(
                x=jitter,
                y=r["effect"],
                mode="markers",
                name="combination",
                showlegend=False,
                marker=dict(size=9, color=np.where(r[sig] < 0.05, ADJ, "white"), line=dict(color=RAW, width=1.5)),
                customdata=r[["features", "n", sig]].to_numpy(),
                hovertemplate="%{customdata[0]}<br>effect %{y:.2f}, n %{customdata[1]}"
                f"<br>{sig} %{{customdata[2]:.3f}}<extra></extra>",
            ),
            row=1,
            col=j,
        )
        fig.add_hline(y=0, line=dict(color="grey", dash="dot"), row=1, col=j)
        fig.update_xaxes(title="number of features combined", dtick=1, row=1, col=j)
    fig.update_yaxes(
        title="effect (> 0: as expected with pain)" if "null_95" not in results else "effect (signs from the data)",
        range=[-0.6, 0.8],
        row=1,
        col=1,
    )
    fig.update_layout(title=title, height=450, width=1000, plot_bgcolor="white", legend=dict(orientation="h", y=-0.2))
    return fig


SHORT = {
    "hr_mean": "HR",
    "hrv_rmssd": "RMSSD",
    "eda_scl": "SCL",
    "eda_scr_per_min": "SCR/min",
    "bvp_amplitude": "Pulse amp.",
    "eeg_rel_alpha": "Alpha",
}


def plot_combinations_heatmap(
    results: pd.DataFrame,
    top: int | None = None,
    title: str = "Every combination of features vs pain (* q < 0.05)",
    sig: str = "q",
    colorbar_title: str = "effect<br>(> 0: as<br>expected)",
) -> go.Figure:
    """Heatmap like the confirmatory one: rows = combinations (grouped by the number of features),
    columns = pain variables; colour and text = effect (> 0: in the expected direction), * = q < 0.05.

    top: show only the ``top`` combinations with the largest ``|effect|`` in any column (default: all).
    sig: column whose values < 0.05 get a * (``q`` for fixed signs, ``p_max`` for signs from the data).
    """
    eff = results.pivot(index="features", columns="pain_variable", values="effect")
    q = results.pivot(index="features", columns="pain_variable", values=sig).reindex_like(eff)
    k = results.drop_duplicates("features").set_index("features")["k"]
    order = results.drop_duplicates("features")["features"]  # k = 1, 2, ... in itertools order
    if top:
        order = eff.abs().max(axis=1).sort_values(ascending=False).index[:top]
        order = sorted(order, key=lambda f: (k[f], -eff.loc[f].abs().max()))
    eff, q = eff.loc[order], q.loc[order]
    cols = list(dict.fromkeys(results["pain_variable"]))
    eff, q = eff[cols], q[cols]
    labels = [f"({k[f]}) " + " + ".join(SHORT.get(x, x) for x in f.split(" + ")) for f in eff.index]
    # text: effect (* = sig < 0.05) and the value of `sig` (q or p_max) next to it
    text = np.where(
        eff.notna(),
        eff.round(2).astype(str) + np.where(q < 0.05, "*", "") + f"  ({sig} " + q.round(2).astype(str) + ")",
        "",
    )
    fig = go.Figure(
        go.Heatmap(
            z=eff.to_numpy(),
            x=[EFFECT_LABEL.get(c, f"Spearman ρ with {c}") for c in cols],
            y=labels,
            zmin=EFFECT_RANGE[0],
            zmax=EFFECT_RANGE[1],
            colorscale="RdBu_r",
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=10),
            colorbar=dict(title=colorbar_title),
            xgap=1,
            ygap=1,
        )
    )
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    fig.update_xaxes(side="top")
    fig.update_layout(title=title, height=160 + 22 * len(eff), width=880, plot_bgcolor="white")
    return fig


# --------------------------------------------------------------------------- #
# Pain types
# --------------------------------------------------------------------------- #
def plot_pain_types(
    df: pd.DataFrame,
    types: pd.DataFrame,
    features: Sequence[str],
    order: Sequence[str],
    title: str = "Features in the four pain groups (Kruskal–Wallis)",
) -> go.Figure:
    """Box + points of every feature in the four pain groups; each panel title gives the Kruskal-Wallis
    H, p and q (FDR over the features) from ``types`` (output of ``compare_pain_types``)."""
    features = list(features)
    long = df.melt(id_vars="pain_type", value_vars=features, var_name="feature", value_name="value").dropna()
    fig = px.box(
        long,
        x="pain_type",
        y="value",
        color="pain_type",
        points="all",
        facet_col="feature",
        facet_col_wrap=min(3, len(features)),
        facet_row_spacing=0.14,
        category_orders={"pain_type": list(order), "feature": features},
        height=330 * int(np.ceil(len(features) / 3)) + 60,
        template="plotly_white",
    )
    fig.update_yaxes(matches=None, showticklabels=True, title_text="")
    fig.update_xaxes(title_text="", tickangle=25)
    info = types.set_index("feature")

    def label(a: Any) -> None:
        f = a.text.split("=")[-1]
        if f in info.index and pd.notna(info.at[f, "p"]):
            a.update(
                text=f"<b>{f}</b><br>H = {info.at[f, 'H']:.1f}, p = {info.at[f, 'p']:.3f}, q = {info.at[f, 'q']:.2f}",
                font=dict(size=11),
            )
        else:
            a.update(text=f)

    fig.for_each_annotation(label)
    fig.update_layout(showlegend=False, title=title, margin=dict(t=110))
    return fig


def plot_pain_types_eta2(
    types: pd.DataFrame, title: str = "Differences between pain types: effect size η² (Kruskal–Wallis)"
) -> go.Figure:
    """One bar per feature: eta^2_H (share of the rank variance explained by the pain type), text = q.
    Dotted lines: conventional small (0.01), medium (0.06) and large (0.14) effects."""
    t = types.dropna(subset=["eta2_H"]).sort_values("eta2_H")
    fig = px.bar(
        t,
        x="eta2_H",
        y="feature",
        color="family" if "family" in t else None,
        orientation="h",
        text=[f"p = {p:.3f}, q = {q:.2f}" for p, q in zip(t["p"], t["q"])],
        template="plotly_white",
        labels={"eta2_H": "η² (share of rank variance explained by pain type)", "feature": ""},
        color_discrete_map={"confirmatory": ADJ, "exploratory": RAW},
    )
    for x, name in [(0.01, "small"), (0.06, "medium"), (0.14, "large")]:
        fig.add_vline(x=x, line=dict(color="grey", dash="dot"), annotation_text=name, annotation_position="top")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0, max(0.2, float(t["eta2_H"].max()) * 1.6)])
    fig.update_yaxes(categoryorder="array", categoryarray=list(t["feature"]))
    fig.update_layout(title=title, height=140 + 28 * len(t), legend_title="")
    return fig


# --------------------------------------------------------------------------- #
# PERMANOVA
# --------------------------------------------------------------------------- #
def plot_permanova(
    results: pd.DataFrame, title: str = "Whole feature profile vs pain (PERMANOVA): observed vs chance"
) -> go.Figure:
    """One row per test: the observed pseudo-F (dot) against the 95th percentile of the permutation
    distribution (grey bar = chance level); text = p. A profile differs only when the dot is right of the bar."""
    labels = [f"{s} | {g} (n={n})" for s, g, n in zip(results["features"], results["grouping"], results["n"])]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=results["F_null_95"], y=labels, orientation="h", name="chance level (95th pct.)", marker_color="lightgrey"
        )
    )
    fig.add_trace(
        go.Scatter(
            x=results["pseudo_F"],
            y=labels,
            mode="markers+text",
            name="observed",
            marker=dict(size=12, color=ADJ),
            text=[f"p = {p:.3f}" for p in results["p"]],
            textposition="middle right",
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="pseudo-F")
    fig.update_layout(
        title=title, height=160 + 50 * len(results), template="plotly_white", legend=dict(orientation="h", y=-0.25)
    )
    return fig


# --------------------------------------------------------------------------- #
# All multivariate methods: observed result vs results on shuffled data
# --------------------------------------------------------------------------- #
def plot_null_distributions(
    panels: Sequence[dict], ncols: int = 2, title: str = "Combined features: observed result vs shuffled pain labels"
) -> go.Figure:
    """One panel per method. Grey histogram = the statistic in every permutation (pain labels shuffled),
    dashed line = 95th percentile (chance level), red line = observed value; panel title gives p.
    A result is significant only if the red line lies right of the dashed line.

    panels: list of dicts with keys ``title``, ``observed``, ``null`` (array), ``p``, ``xlabel``.
    """
    nrows = int(np.ceil(len(panels) / ncols))
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        vertical_spacing=0.22,
        horizontal_spacing=0.10,
        subplot_titles=[
            f"{d['title']}<br><sup>observed {d['observed']:.2f}, "
            f"chance level {np.percentile(d['null'], 95):.2f}, p = {d['p']:.2f}</sup>"
            for d in panels
        ],
    )
    for i, d in enumerate(panels):
        r, c = i // ncols + 1, i % ncols + 1
        null = np.asarray(d["null"], float)
        null = null[np.isfinite(null)]
        fig.add_trace(
            go.Histogram(x=null, nbinsx=40, marker_color="lightgrey", showlegend=i == 0, name="shuffled pain labels"),
            row=r,
            col=c,
        )
        fig.add_vline(x=float(np.percentile(null, 95)), line=dict(color="grey", dash="dash", width=2), row=r, col=c)
        fig.add_vline(x=float(d["observed"]), line=dict(color=ADJ, width=3), row=r, col=c)
        fig.update_xaxes(title=d["xlabel"], row=r, col=c)
        fig.update_yaxes(title="number of shuffles" if c == 1 else None, row=r, col=c)
    # legend entries for the two lines
    fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            line=dict(color="grey", dash="dash", width=2),
            name="chance level (95th percentile)",
        )
    )
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", line=dict(color=ADJ, width=3), name="observed"))
    fig.update_layout(
        title=title,
        height=330 * nrows + 120,
        width=950,
        template="plotly_white",
        bargap=0.05,
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
    )
    return fig
