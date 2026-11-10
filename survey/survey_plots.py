"""Plotly figures for McGill indices. Every function returns a Figure (call .show())."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

from survey.survey_analysis import Spec, cronbach_alpha

__all__ = [
    "plot_index_correlations",
    "plot_indices_by_pain",
    "plot_ppi_correlations",
    "plot_ppi_items",
    "plot_ppi_vs_pri",
    "plot_pri_categories",
]

TEMPLATE = "seaborn"
LABELS = {
    "PPI_Score": "PPI (0-4)",
    "PPI_Composite": "PPI composite (mean of 5 items)",
    "NWC": "NWC (number of words)",
    "PRI_Total": "PRI(R) total",
    "PRI_Sensory": "PRI(R) sensory",
    "PRI_Affective": "PRI(R) affective",
    "PRI_Evaluative": "PRI(R) evaluative",
    "PRI_Misc": "PRI(R) misc.",
}


def plot_indices_by_pain(
    df: pd.DataFrame, pain_col: str, order: Sequence[str], cols: Sequence[str] = ("PPI_Score", "NWC", "PRI_Total")
) -> go.Figure:
    """1) Distribution of each index per pain type (box + every participant as a point)."""
    fig = px.box(
        df.melt(id_vars=[pain_col], value_vars=list(cols), var_name="index", value_name="value").assign(
            index=lambda d: d["index"].map(LABELS)
        ),
        x=pain_col,
        y="value",
        facet_col="index",
        color=pain_col,
        points="all",
        category_orders={pain_col: order},
        template=TEMPLATE,
        title="Pain indices by pain type",
    )
    fig.update_yaxes(matches=None, showticklabels=True)  # each index has its own scale
    fig.update_xaxes(title=None, showticklabels=False)
    fig.update_traces(marker=dict(size=5, opacity=0.6), jitter=0.4)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(legend_title="Pain type")
    return fig


def plot_pri_categories(df: pd.DataFrame, spec: Spec, pain_col: str, order: Sequence[str]) -> go.Figure:
    """2) Mean PRI(R) split into sensory / affective / evaluative / misc (stacked, like Table IV)."""
    cats = list(spec.categories)
    m = df.groupby(pain_col)[cats].mean().reindex(order).reset_index()
    m = m.melt(id_vars=pain_col, var_name="category", value_name="mean PRI(R)")
    m["category"] = m["category"].map(LABELS)
    n = df.groupby(pain_col).size().reindex(order)
    m[pain_col] = m[pain_col].map(lambda t: f"{t}<br>(n={n[t]})")
    fig = px.bar(
        m,
        x=pain_col,
        y="mean PRI(R)",
        color="category",
        template=TEMPLATE,
        title="Mean PRI(R) by category and pain type",
    )
    return fig.update_layout(xaxis_title=None, legend_title="Category")


def plot_ppi_vs_pri(
    df: pd.DataFrame, pain_col: str, order: Sequence[str], y: str = "PRI_Total", ppi: str = "PPI_Score", seed: int = 0
) -> go.Figure:
    """3) PPI vs descriptor index. PPI is ordinal (0-4) so points get small horizontal jitter.
    ppi = "PPI_Score" (single item) or "PPI_Composite"."""
    rng = np.random.default_rng(seed)
    d = df.dropna(subset=[ppi, y]).copy()
    d["PPI_jitter"] = d[ppi] + rng.uniform(-0.12, 0.12, len(d))
    rho, p = stats.spearmanr(d[ppi], d[y])
    fig = px.scatter(
        d,
        x="PPI_jitter",
        y=y,
        color=pain_col,
        category_orders={pain_col: order},
        hover_data=["id", ppi] if "id" in d else None,
        template=TEMPLATE,
        title=f"{LABELS[ppi]} vs {LABELS[y]} (all pain types: Spearman rho = {rho:.2f}, p = {p:.3f}, n = {len(d)})",
    )
    if d[ppi].nunique() <= 5:
        fig.update_xaxes(tickvals=sorted(d[ppi].unique()))
    fig.update_xaxes(title=f"{LABELS[ppi]} (jittered)")
    return fig.update_yaxes(title=LABELS[y]).update_traces(marker=dict(size=9, opacity=0.75))


def plot_index_correlations(df: pd.DataFrame, spec: Spec, method: str = "spearman") -> go.Figure:
    """4) Correlation matrix between all indices (Table I / III in the paper, pooled)."""
    c = df[spec.index_cols].corr(method=method).rename(index=LABELS, columns=LABELS)
    fig = px.imshow(
        c,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        template=TEMPLATE,
        title=f"Correlation between indices ({method})",
    )
    return fig.update_xaxes(tickangle=-30)


def plot_ppi_correlations(t3: pd.DataFrame) -> go.Figure:
    """5) Per-pain-type r(PPI~NWC) and r(PPI~PRI total) from table_iii; hover shows p and n."""
    t = t3.dropna(subset=["PPI~NWC r"]).reset_index()
    fig = go.Figure()
    for x, name in (("NWC", "PPI ~ NWC"), ("PRI_Total", "PPI ~ PRI(R) total")):
        fig.add_bar(
            x=t["pain_type"],
            y=t[f"PPI~{x} r"],
            name=name,
            customdata=np.c_[t["N"], t[f"PPI~{x} p"]],
            hovertemplate="r=%{y}<br>n=%{customdata[0]}<br>p=%{customdata[1]}<extra>" + name + "</extra>",
        )
    fig.add_hline(y=0, line_color="grey")
    return fig.update_layout(
        template=TEMPLATE,
        barmode="group",
        yaxis=dict(range=[-1, 1], title="correlation r"),
        title="How well does the single PPI item agree with the descriptors?",
    )


def plot_ppi_items(df: pd.DataFrame, spec: Spec, method: str = "spearman") -> go.Figure:
    """6) Do the 5 Likert items measure the same thing? Correlation matrix + Cronbach's alpha."""
    cols = spec.ppi_item_cols
    c = df[cols].corr(method=method)
    c.index = c.columns = [x.replace("PPI_", "") for x in cols]
    alpha = cronbach_alpha(df, cols)
    return px.imshow(
        c,
        text_auto=".2f",
        zmin=0,
        zmax=1,
        color_continuous_scale="Blues",
        template=TEMPLATE,
        title=f"PPI items: {method} correlation (Cronbach's alpha = {alpha:.2f}, n = {len(df[cols].dropna())})",
    )
