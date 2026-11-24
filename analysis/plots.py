"""Step 5 figures (plotly): forest plot, features by pain group / intensity, effect heatmap, CCA loadings,
every combination of features vs pain."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

RAW, ADJ = "#4c78a8", "#e45756"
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
    """Features x pain variables; colour = effect, text = effect with * when q < 0.05."""
    piv = results.pivot(index="feature", columns="pain_variable", values=value)
    qv = results.pivot(index="feature", columns="pain_variable", values=q).reindex_like(piv)
    text = piv.round(2).astype(str).where(piv.notna(), "") + np.where(qv < 0.05, "*", "")
    fig = go.Figure(
        go.Heatmap(
            z=piv.to_numpy(),
            x=piv.columns,
            y=piv.index,
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            text=text.to_numpy(),
            texttemplate="%{text}",
            colorbar=dict(title="effect"),
        )
    )
    fig.update_layout(title=title, height=120 + 28 * len(piv))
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


def plot_confirmatory_heatmap(results: pd.DataFrame, title: str = "Confirmatory tests: effect [95% CI]") -> go.Figure:
    """6 features x 4 columns (pain vs no pain / intensity, each unadjusted and adjusted).

    Colour = effect (red: higher with pain, blue: lower; pale = close to 0), text = effect and 95 % CI,
    * = q < 0.05 (FDR over the 12 tests). The expected direction is shown next to each feature.
    """
    cols = [
        ("pain_group", "effect", "ci_low", "ci_high", "q", "pain vs no pain<br>unadjusted"),
        ("pain_group", "effect_adj", "ci_adj_low", "ci_adj_high", "q_adj", "pain vs no pain<br>adjusted"),
        ("PPI_Score", "effect", "ci_low", "ci_high", "q", "pain intensity<br>unadjusted"),
        ("PPI_Score", "effect_adj", "ci_adj_low", "ci_adj_high", "q_adj", "pain intensity<br>adjusted"),
    ]
    feats = list(dict.fromkeys(results["feature"]))
    arrow = {"higher": "↑", "lower": "↓"}
    exp = results.drop_duplicates("feature").set_index("feature").get("expected", pd.Series(dtype=str))
    ylab = [f"{f} (expected {arrow.get(exp.get(f), '?')})" for f in feats]
    z = np.full((len(feats), len(cols)), np.nan)
    text = np.full(z.shape, "", dtype=object)
    for j, (pv, e, lo, hi, q, _) in enumerate(cols):
        r = results[results["pain_variable"] == pv].set_index("feature")
        for i, f in enumerate(feats):
            if f in r.index and pd.notna(r.at[f, e]):
                z[i, j] = r.at[f, e]
                star = "*" if r.at[f, q] < 0.05 else ""
                text[i, j] = f"<b>{r.at[f, e]:.2f}{star}</b><br>[{r.at[f, lo]:.2f}, {r.at[f, hi]:.2f}]"
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[c[5] for c in cols],
            y=ylab,
            zmin=-0.5,
            zmax=0.5,
            colorscale="RdBu_r",
            text=text,
            texttemplate="%{text}",
            colorbar=dict(title="effect"),
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title, height=140 + 60 * len(feats))
    return fig


def plot_feature_combinations(results: pd.DataFrame, title: str = "Every combination of features vs pain",
                              sig: str = "q") -> go.Figure:
    """One panel per pain variable: every combination as a point, x = number of features combined,
    y = effect (> 0: in the expected direction with pain). Filled red = ``sig`` < 0.05; hover = features, n, p.
    If the table has ``null_95`` (signs from the data), a grey dash marks the chance level of each combination.
    """
    pvars = list(dict.fromkeys(results["pain_variable"]))
    fig = make_subplots(rows=1, cols=len(pvars), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[EFFECT_LABEL.get(p, f"Spearman ρ with {p}") for p in pvars])
    rng = np.random.default_rng(0)
    for j, pv in enumerate(pvars, start=1):
        r = results[results["pain_variable"] == pv]
        jitter = r["k"] + rng.uniform(-0.15, 0.15, len(r))
        if "null_95" in r:
            fig.add_trace(go.Scatter(x=jitter, y=r["null_95"], mode="markers", name="chance level (95th pct.)",
                                     marker=dict(symbol="line-ew-open", size=12, color="grey"),
                                     showlegend=j == 1, hoverinfo="skip"), row=1, col=j)
        fig.add_trace(go.Scatter(
            x=jitter, y=r["effect"], mode="markers", name="combination", showlegend=False,
            marker=dict(size=9, color=np.where(r[sig] < 0.05, ADJ, "white"), line=dict(color=RAW, width=1.5)),
            customdata=r[["features", "n", sig]].to_numpy(),
            hovertemplate="%{customdata[0]}<br>effect %{y:.2f}, n %{customdata[1]}"
                          f"<br>{sig} %{{customdata[2]:.3f}}<extra></extra>"), row=1, col=j)
        fig.add_hline(y=0, line=dict(color="grey", dash="dot"), row=1, col=j)
        fig.update_xaxes(title="number of features combined", dtick=1, row=1, col=j)
    fig.update_yaxes(title="effect (> 0: as expected with pain)" if "null_95" not in results
                     else "effect (signs from the data)", range=[-0.6, 0.8], row=1, col=1)
    fig.update_layout(title=title, height=450, width=1000, plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.2))
    return fig


SHORT = {"hr_mean": "HR", "hrv_rmssd": "RMSSD", "eda_scl": "SCL", "eda_scr_per_min": "SCR/min",
         "bvp_amplitude": "Pulse amp.", "eeg_rel_alpha": "Alpha"}


def plot_combinations_heatmap(results: pd.DataFrame, top: int | None = None,
                              title: str = "Every combination of features vs pain (* q < 0.05)",
                              sig: str = "q", colorbar_title: str = "effect<br>(> 0: as<br>expected)") -> go.Figure:
    """Heatmap like the confirmatory one: rows = combinations (grouped by the number of features),
    columns = pain variables; colour and text = effect (> 0: in the expected direction), * = q < 0.05.

    top: show only the ``top`` combinations with the largest |effect| in any column (default: all).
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
    cols = [c for c in dict.fromkeys(results["pain_variable"])]
    eff, q = eff[cols], q[cols]
    labels = [f"({k[f]}) " + " + ".join(SHORT.get(x, x) for x in f.split(" + ")) for f in eff.index]
    text = eff.round(2).astype(str).where(eff.notna(), "") + np.where(q < 0.05, "*", "")
    fig = go.Figure(go.Heatmap(
        z=eff.to_numpy(), x=[EFFECT_LABEL.get(c, f"Spearman ρ with {c}") for c in cols], y=labels,
        zmin=-0.5, zmax=0.5, colorscale="RdBu_r", text=text.to_numpy(), texttemplate="%{text}",
        colorbar=dict(title=colorbar_title), xgap=1, ygap=1))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    fig.update_xaxes(side="top")
    fig.update_layout(title=title, height=160 + 22 * len(eff), width=820, plot_bgcolor="white")
    return fig
