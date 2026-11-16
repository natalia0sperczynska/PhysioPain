"""Golden-master tests: every pipeline step reproduces the saved results in ``results/``.

Each test re-runs one step on the real data, reading its inputs from the saved results of the
previous steps (as the pipeline does), and compares the output with the saved CSV.
The snapshots in ``results/`` are read-only: when a test fails, the code changed behaviour.

Comparison: the new table is written and read back as CSV exactly like the pipeline saves it, so
both sides get the same dtypes; then non-float columns must be identical and float columns equal
within ``rtol=1e-9``.

Run only these::

    pytest -m dataset tests/test_golden.py
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utilis.definitions import PROJECT_ROOT

pytestmark = [pytest.mark.dataset, pytest.mark.slow]

RESULTS = PROJECT_ROOT / "results"
RTOL = 1e-9
ATOL = 1e-12  # for values that are 0 in one table and ~1e-16 in the other


def _roundtrip(df: pd.DataFrame) -> pd.DataFrame:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf)


def _snapshot(relpath: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / relpath, encoding="utf-8-sig")


def assert_same_table(new: pd.DataFrame, snapshot: pd.DataFrame | str | Path) -> None:
    """``new`` equals the snapshot: non-float columns exactly, float columns within RTOL."""
    expected = _snapshot(snapshot) if isinstance(snapshot, (str, Path)) else snapshot
    actual = _roundtrip(new)
    assert list(actual.columns) == list(expected.columns)
    floats = [c for c in expected.columns if pd.api.types.is_float_dtype(expected[c])]
    others = [c for c in expected.columns if c not in floats]
    pd.testing.assert_frame_equal(actual[others], expected[others], check_exact=True)
    pd.testing.assert_frame_equal(actual[floats], expected[floats], check_exact=False, rtol=RTOL, atol=ATOL)


# --------------------------------------------------------------------------- #
# Step 1: audit
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def audit_output(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from audit.run import run

    out = tmp_path_factory.mktemp("audit")
    run("en", out, copies=True)
    return out


def test_audit_subjects(audit_output: Path) -> None:
    assert_same_table(pd.read_csv(audit_output / "subjects.csv", encoding="utf-8-sig"), "audit/subjects.csv")


def test_audit_findings(audit_output: Path) -> None:
    assert_same_table(pd.read_csv(audit_output / "findings.csv", encoding="utf-8-sig"), "audit/findings.csv")


# --------------------------------------------------------------------------- #
# Step 2: pain variables
# --------------------------------------------------------------------------- #
def test_pain_variables() -> None:
    from survey.pain_variables import build_pain_table

    assert_same_table(build_pain_table(), "pain_variables.csv")


# --------------------------------------------------------------------------- #
# Step 3: features
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def features() -> tuple[pd.DataFrame, pd.DataFrame]:
    from signals.feature_extraction import feature_table

    return feature_table(verbose=False)


def test_features(features: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    assert_same_table(features[0], "features.csv")


def test_feature_windows(features: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    assert_same_table(features[1], "feature_windows.csv")


# --------------------------------------------------------------------------- #
# Step 4: covariates
# --------------------------------------------------------------------------- #
def test_covariates() -> None:
    from survey.covariates import build_covariate_table

    table, _ = build_covariate_table()
    assert_same_table(table, "covariates.csv")


# --------------------------------------------------------------------------- #
# Step 5: statistical analysis (same calls as notebooks/Statistical_Analysis.ipynb)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def analysis() -> dict:
    from analysis.association import analysis_table, stats_config

    cfg = stats_config()
    return {"cfg": cfg, "df": analysis_table()}


@pytest.fixture(scope="module")
def confirmatory_results(analysis: dict) -> pd.DataFrame:
    from analysis.association import confirmatory

    return confirmatory(analysis["df"], analysis["cfg"])


def test_confirmatory(confirmatory_results: pd.DataFrame) -> None:
    assert_same_table(confirmatory_results, "analysis/confirmatory.csv")


def test_confirmatory_summary(confirmatory_results: pd.DataFrame) -> None:
    from analysis.association import summary_table

    assert_same_table(summary_table(confirmatory_results), "analysis/confirmatory_summary.csv")


def test_exploratory(analysis: dict) -> None:
    from analysis.association import exploratory

    assert_same_table(exploratory(analysis["df"], analysis["cfg"]), "analysis/exploratory.csv")


def test_pain_types(analysis: dict) -> None:
    from analysis.association import compare_pain_types, feature_sets

    cfg = analysis["cfg"]
    feats = feature_sets(cfg)
    conf = feats["confirmatory"]
    types = compare_pain_types(analysis["df"], conf + feats["exploratory"], min_group_n=cfg["min_group_n"])
    types["family"] = np.where(types["feature"].isin(conf), "confirmatory", "exploratory")
    assert_same_table(types, "analysis/pain_types.csv")


def test_ordinal(analysis: dict) -> None:
    from analysis.association import covariates_for, feature_sets
    from analysis.models import ordinal_model

    cfg = analysis["cfg"]
    oc = cfg["ordinal"]
    rows = [
        ordinal_model(analysis["df"], f, oc["outcome"], covariates_for(f, cfg), oc["min_category_n"])
        for f in feature_sets(cfg)["confirmatory"]
    ]
    assert_same_table(pd.DataFrame(rows), "analysis/ordinal.csv")


def test_cca_loadings(analysis: dict) -> None:
    from analysis.models import cca_permutation

    cfg = analysis["cfg"]
    mv = cfg["multivariate"]
    cca = cca_permutation(analysis["df"], mv["physiology"], mv["pain"], cfg["n_perm"], cfg["seed"])
    assert_same_table(cca["loadings"], "analysis/cca_loadings.csv")


def test_moderation(analysis: dict) -> None:
    from analysis.association import feature_sets
    from analysis.models import moderation

    cfg = analysis["cfg"]
    rows = [moderation(analysis["df"], f, cfg["moderation"]["outcome"]) for f in feature_sets(cfg)["confirmatory"]]
    assert_same_table(pd.DataFrame(rows), "analysis/moderation.csv")


def test_sensitivity(analysis: dict) -> None:
    from analysis.association import sensitivity

    assert_same_table(sensitivity(analysis["df"], analysis["cfg"]), "analysis/sensitivity.csv")
