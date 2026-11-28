"""Saving figures from the notebooks: plotly (HTML + PNG/PDF) and matplotlib (PNG/PDF/SVG)."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
from matplotlib.figure import Figure

from utilis.definitions import FIGURES_DIR

PLOTLY_FORMATS: tuple[str, ...] = ("html", "png")
MATPLOTLIB_FORMATS: tuple[str, ...] = ("png",)


GRID_COLOR = "#E5E5E5"


def white_background(fig: go.Figure) -> go.Figure:
    """Gives a plotly figure a white background, in place; data, trace colours and sizes are kept.

    The grid lines of the 'seaborn' and default templates are white, so they are redrawn in light grey.
    This is done in the figure's template: axis settings made explicitly in the figure still win.
    'plotly_dark' (which the IDE may set as the default) has near-white text, so it is replaced by
    'plotly_white', which has the same trace colours.
    Figures whose plot area is already white keep their axes as they are.
    """
    if fig.layout.template.layout.paper_bgcolor == pio.templates["plotly_dark"].layout.paper_bgcolor:
        fig.update_layout(template="plotly_white")
    template = fig.layout.template.layout
    if (fig.layout.plot_bgcolor or template.plot_bgcolor) != "white":
        axis = dict(gridcolor=GRID_COLOR, linecolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
        template.update(xaxis=axis, yaxis=axis)
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    return fig


def save_fig(
    fig: go.Figure | Figure,
    name: str,
    formats: tuple[str, ...] | None = None,
    width: int | None = None,
    height: int | None = None,
    scale: int = 3,
    dpi: int = 300,
    template: str | None = None,
    folder: Path = FIGURES_DIR,
) -> list[Path]:
    """Writes ``fig`` to ``folder/<name>.<format>`` (default results/figures) and returns the paths.

    The background is always white (plotly: see white_background).
    ``name`` may contain subfolders, e.g. ``'survey_overview/age'``; missing folders are created.

    plotly figures (default formats: html, png):
        html: interactive file that opens in any browser (plotly.js embedded, works offline).
        png / pdf / svg: static image; needs the ``kaleido`` package. scale=3 gives about 300 dpi.
        ``template`` (e.g. 'plotly_white') is applied before saving; None keeps the figure's own.
    matplotlib figures (default format: png): saved at ``dpi`` with a tight bounding box.
    """
    if formats is None:
        formats = PLOTLY_FORMATS if isinstance(fig, go.Figure) else MATPLOTLIB_FORMATS
    base = folder / name
    base.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(fig, go.Figure) and template is not None:
        fig.update_layout(template=template)
    if isinstance(fig, go.Figure):
        white_background(fig)
    paths = []
    for fmt in formats:
        path = base.with_name(f"{base.name}.{fmt}")
        if isinstance(fig, go.Figure):
            if fmt == "html":
                fig.write_html(path, include_plotlyjs=True)
            else:
                fig.write_image(path, width=width, height=height, scale=scale)
        else:
            fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        paths.append(path)
    return paths
