"""Thesis tables and smoke tests of every figure function.

Tables (``audit.summary``, ``thesis.figures.feature_selection_table``) are compared with
snapshots in ``tests/golden/`` written from the code before the refactoring. Figure functions
are only checked to run and return a figure: their pixels are not compared.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from tests.test_golden import assert_same_table
from utilis.definitions import PROJECT_ROOT

GOLDEN = Path(__file__).parent / "golden"
RESULTS = PROJECT_ROOT / "results"


@pytest.fixture(autouse=True)
def _no_windows(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No browser tabs (plotly) and no open matplotlib figures left behind."""
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: None)
    yield
    plt.close("all")


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name, encoding="utf-8-sig")


# --------------------------------------------------------------------------- #
# Tables from the saved results (no raw data needed)
# --------------------------------------------------------------------------- #
def test_sample_by_group() -> None:
    from audit.summary import sample_by_group

    assert_same_table(sample_by_group(_csv("audit/subjects.csv")).reset_index(), GOLDEN / "sample_by_group.csv")


def test_participant_flow() -> None:
    from audit.summary import participant_flow

    assert_same_table(participant_flow(_csv("audit/subjects.csv")), GOLDEN / "participant_flow.csv")


def test_feature_selection_table() -> None:
    from signals.feature_extraction import CONFIRMATORY
    from thesis.figures import feature_selection_table
    from utilis.dataset_loader import load_stats_config

    table = feature_selection_table(_csv("features.csv"), load_stats_config()["feature_catalogue"], CONFIRMATORY)
    assert_same_table(table.reset_index(), GOLDEN / "feature_selection.csv")


def test_to_latex() -> None:
    from audit.summary import sample_by_group, to_latex

    tex = to_latex(sample_by_group(_csv("audit/subjects.csv")), "Sample", "tab:sample")
    assert "\\toprule" in tex and "\\label{tab:sample}" in tex and "Back/neck/waist pain" in tex


# --------------------------------------------------------------------------- #
# Figures from the saved results
# --------------------------------------------------------------------------- #
def test_audit_and_analysis_plotly_figures() -> None:
    from analysis import plots
    from audit.summary import plot_sample_by_group

    conf = _csv("analysis/confirmatory.csv")
    expl = _csv("analysis/exploratory.csv")
    pain = _csv("pain_variables.csv")
    feats = _csv("features.csv")
    df = pain.merge(feats.drop(columns="pain_type"), on="subject_id")
    conf_feats = list(dict.fromkeys(conf["feature"]))
    cca = _csv("analysis/cca_loadings.csv")
    figs = [
        plot_sample_by_group(_csv("audit/subjects.csv")),
        plots.plot_forest(conf),
        plots.plot_by_pain_group(df, conf_feats),
        plots.plot_by_intensity(df, conf_feats),
        plots.plot_effect_heatmap(pd.concat([conf, expl])),
        plots.plot_cca_loadings(cca, 0.5, 0.1),
        plots.plot_confirmatory_heatmap(conf),
    ]
    assert all(isinstance(f, go.Figure) and len(f.data) for f in figs)


def test_survey_plotly_figures() -> None:
    from survey import survey_plots as sp
    from survey.survey_analysis import build_spec, table_iii
    from utilis.dataset_loader import load_survey_config
    from utilis.definitions import ALL_ORDER

    spec = build_spec(load_survey_config())
    pain = _csv("pain_variables.csv")
    order = [o for o in ALL_ORDER if o in set(pain["pain_type"])]
    pain_groups = [o for o in order if o != "No pain"]  # PPI is constant (0) in the no-pain group
    t3 = table_iii(pain, spec, "pain_type", pain_groups, corr_fn=lambda a, b: (np.corrcoef(a, b)[0, 1], 0.5), min_n=3)
    figs = [
        sp.plot_indices_by_pain(pain, "pain_type", order),
        sp.plot_pri_categories(pain, spec, "pain_type", order),
        sp.plot_ppi_vs_pri(pain, "pain_type", order),
        sp.plot_index_correlations(pain, spec),
        sp.plot_ppi_correlations(t3),
        sp.plot_ppi_items(pain, spec),
    ]
    assert all(isinstance(f, go.Figure) and len(f.data) for f in figs)


def test_thesis_figures_from_results() -> None:
    from signals.feature_extraction import CONFIRMATORY, feature_config
    from thesis import figures as tf
    from utilis.dataset_loader import load_stats_config

    pain = _csv("pain_variables.csv")
    feats = _csv("features.csv")
    windows = _csv("feature_windows.csv")
    fc = feature_config()
    df = pain.merge(feats.drop(columns="pain_type"), on="subject_id").merge(
        _csv("covariates.csv")[["subject_id", "female"]], on="subject_id"
    )
    catalogue = load_stats_config()["feature_catalogue"]
    by_group = pd.DataFrame(
        {"Headache": ["1 (10%)", "2.0 [1.0-3.0]"], "No pain": ["2 (20%)", "1.0 [0.0-2.0]"], "p": [0.03, np.nan]},
        index=["female", "stress"],
    )
    kept = pd.DataFrame(
        {f"{st} {k}": [5, 3] for st in ("All IDs", "EEG", "E4", "Both") for k in ("kept", "removed")},
        index=["Headache", "No pain"],
    )
    figs = [
        tf.fig_pain_variables(pain),
        tf.fig_window_usability(windows["subject_id"].iloc[0], windows, fc),
        tf.fig_feature_selection(feats, catalogue, CONFIRMATORY),
        tf.fig_feature_correlations(feats, CONFIRMATORY),
        tf.fig_adjustment_example(df, "temp_mean", "PPI_Score", "female", ("male", "female")),
        tf.fig_sample_with_removed(kept),
        tf.fig_covariates_by_group(by_group, pd.Series({"Headache": 10, "No pain": 10})),
    ]
    assert all(isinstance(f, plt.Figure) for f in figs)


def test_save(tmp_path: Path) -> None:
    from thesis.figures import save

    fig, _ = plt.subplots()
    assert save(fig, "x", tmp_path) == tmp_path / "x.png" and (tmp_path / "x.png").stat().st_size > 0


def test_save_fig(tmp_path: Path) -> None:
    import plotly.graph_objects as go

    from utilis.figure_save import save_fig

    fig, _ = plt.subplots()
    assert save_fig(fig, "sub/mpl", folder=tmp_path) == [tmp_path / "sub" / "mpl.png"]
    paths = save_fig(go.Figure(go.Scatter(y=[1, 2])), "sub/plotly", formats=("html",), folder=tmp_path)
    assert paths == [tmp_path / "sub" / "plotly.html"]
    assert all(p.stat().st_size > 0 for p in [tmp_path / "sub" / "mpl.png", *paths])


def test_white_background() -> None:
    import plotly.graph_objects as go

    from utilis.figure_save import GRID_COLOR, white_background

    fig = go.Figure(go.Scatter(y=[1, 2]), layout=dict(template="seaborn", yaxis_gridcolor="red"))
    colorway = fig.layout.template.layout.colorway
    white_background(fig)
    assert fig.layout.plot_bgcolor == fig.layout.paper_bgcolor == "white"
    assert fig.layout.template.layout.xaxis.gridcolor == GRID_COLOR
    assert fig.layout.yaxis.gridcolor == "red"  # explicit settings win
    assert fig.layout.template.layout.colorway == colorway

    dark = white_background(go.Figure(go.Scatter(y=[1, 2]), layout=dict(template="plotly_dark")))
    assert dark.layout.template.layout.font.color == "#2a3f5f"  # dark text, readable on white


# --------------------------------------------------------------------------- #
# Figures that read raw recordings
# --------------------------------------------------------------------------- #
@pytest.mark.dataset
@pytest.mark.slow
def test_thesis_signal_figures() -> None:
    from signals.feature_extraction import feature_config
    from thesis import figures as tf

    fc = feature_config()
    figs = [tf.fig_bvp_quality("S012", "S004", fc), tf.fig_eda_processing("S012", fc)]
    assert all(isinstance(f, plt.Figure) for f in figs)


@pytest.mark.dataset
@pytest.mark.slow
def test_signal_plots() -> None:
    from signals import signal_plots as sp
    from utilis.dataset_loader import load_eeg_raw, load_eeg_raw_group, load_watch_raw, load_watch_raw_group

    eeg = load_eeg_raw("S012")
    watch = load_watch_raw("S012")
    sp.plot_eeg(eeg)
    sp.plot_meditation_attention(eeg)
    sp.plot_bvp(watch["BVP"])
    sp.plot_eda(watch["EDA"])
    sp.plot_temp(watch["TEMP"])
    sp.plot_acc(watch["ACC"])
    assert sp.numeric_columns(watch["ACC"]) == ["x", "y", "z"]

    eeg_g = load_eeg_raw_group("menstrual_pain")
    sp.plot_group(eeg_g, "Alpha1", show_stats=False)
    sp.plot_group_eeg(eeg_g, show_stats=False)
    sp.plot_group_markers(eeg_g, show_stats=False)
    eda_g = load_watch_raw_group("menstrual_pain", signal="EDA")
    sp.plot_group_eda(eda_g, show_stats=False)
    sp.plot_group_temp(load_watch_raw_group("menstrual_pain", signal="TEMP"), show_stats=False)
    sp.plot_group_acc(load_watch_raw_group("menstrual_pain", signal="ACC"), show_stats=False)
    sp.plot_group_bvp(load_watch_raw_group("menstrual_pain", signal="BVP"), show_stats=False)

    feats = _csv("features.csv")
    windows = _csv("feature_windows.csv")
    sp.plot_temp_features(load_watch_raw_group("menstrual_pain", signal="TEMP"), subject_col="subject_id")
    sp.plot_eda_features(eda_g, subject_col="subject_id", max_subjects=2)
    sp.plot_hr_subject(watch["BVP"])
    sp.plot_window_usability(windows)
    sp.plot_feature_strip(feats, ["hr_mean", "eda_scl"])
    sp.plot_feature_bars(feats, "hr_mean")
