"""Characterization tests of pure helpers on synthetic data (no dataset needed).

Covers utilis.definitions, signals.windows, audit (helpers, findings, survey parsing,
exclusions, copy search) and the McGill scoring in survey.survey_analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from audit.copies import find_copies
from audit.exclusions import add_exclusions, copied_subjects
from audit.findings import COLUMNS, SEVERITY_ORDER, Findings, Severity
from audit.recordings import check_columns, esense_valid, gap_lengths, run_lengths
from audit.survey import normalize_id, parse_pain_types
from signals.windows import bad_fraction, below_seconds, make_windows, motion_seconds, per_second
from survey.survey_analysis import Spec, add_scores, build_spec, cronbach_alpha, extract_ranks
from utilis.dataset_loader import add_time_columns, load_survey_config
from utilis.definitions import ALL_ORDER, NO_PAIN, ON_DISK, PAIN_ORDER, PainType


# --------------------------------------------------------------------------- #
# utilis.definitions
# --------------------------------------------------------------------------- #
class TestPainType:
    @pytest.mark.parametrize(
        ("pain", "folder"),
        [
            (PainType.HEADACHE, "headache"),
            (PainType.BACK, "back_pain"),
            (PainType.MENSTRUAL, "menstrual_pain"),
            (PainType.ABDOMINAL, "abdominal_pain"),
            (PainType.NO_PAIN, "no_pain"),
        ],
    )
    def test_folder(self, pain: PainType, folder: str) -> None:
        assert pain.folder == folder

    @pytest.mark.parametrize("text", ["Headache", "headache", " headache ", PainType.HEADACHE])
    def test_parse_headache(self, text: str | PainType) -> None:
        assert PainType.parse(text) is PainType.HEADACHE

    @pytest.mark.parametrize("text", ["Back/neck/waist pain", "back_pain", "back_neck_waist_pain"])
    def test_parse_back(self, text: str) -> None:
        assert PainType.parse(text) is PainType.BACK

    def test_parse_unknown(self) -> None:
        with pytest.raises(ValueError, match="Unknown pain type 'migraine'"):
            PainType.parse("migraine")

    def test_orders(self) -> None:
        assert PAIN_ORDER == ["Headache", "Back/neck/waist pain", "Menstrual pain", "Abdominal pain"]
        assert ALL_ORDER[:-1] == PAIN_ORDER
        assert ALL_ORDER[-1] == "No pain"
        assert NO_PAIN == "No pain"
        assert [p.value for p in ON_DISK] == ["Headache", "Back/neck/waist pain", "Menstrual pain", "No pain"]

    def test_recorded_categories_shown_no_pain_first_everywhere(self) -> None:
        import inspect

        from analysis.association import PAIN_TYPES
        from audit.summary import PAIN_ORDER as SUMMARY_ORDER
        from thesis.figures import PAIN_ORDER as THESIS_ORDER
        from thesis.figures import fig_covariates_by_group
        from utilis.definitions import NO_PAIN_FIRST_ORDER

        assert NO_PAIN_FIRST_ORDER == ["No pain", "Headache", "Back/neck/waist pain", "Menstrual pain"]
        assert SUMMARY_ORDER == PAIN_TYPES == THESIS_ORDER == NO_PAIN_FIRST_ORDER
        default = inspect.signature(fig_covariates_by_group).parameters["groups"].default
        assert list(default) == NO_PAIN_FIRST_ORDER


def test_add_time_columns_seconds_col_coerces() -> None:
    out = add_time_columns(pd.DataFrame({"t": ["0", "x", "120"]}), seconds_col="t")
    assert out["Time_sec"].tolist()[0::2] == [0.0, 120.0]
    assert np.isnan(out["Time_sec"].iloc[1])
    assert out["Time_min"].iloc[2] == 2.0


# --------------------------------------------------------------------------- #
# signals.windows
# --------------------------------------------------------------------------- #
class TestWindows:
    def test_per_second_truncates(self) -> None:
        out = per_second(np.arange(10), fs=4.0, n_sec=2)
        assert out.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]]

    def test_motion_seconds(self) -> None:
        still = np.tile([0, 0, 64], (4, 1))  # |a| = 1 g in every sample
        moving = np.array([[0, 0, 64], [0, 0, 128], [0, 0, 0], [0, 0, 64]])
        acc = pd.DataFrame(np.vstack([still, moving]), columns=["x", "y", "z"])
        acc.attrs["fs"] = 4.0
        assert motion_seconds(acc, 2, counts_per_g=64, threshold_g=0.05).tolist() == [False, True]

    def test_below_seconds(self) -> None:
        eda = pd.Series([0.5, 0.5, 0.005, 0.5, 0.5, 0.5])
        assert below_seconds(eda, fs=2.0, n_sec=3, floor=0.01).tolist() == [False, True, False]

    def test_make_windows(self) -> None:
        assert make_windows(300, 120, 60) == [(120.0, 180.0), (180.0, 240.0), (240.0, 300.0)]
        assert make_windows(299.5, 120, 60) == [(120.0, 180.0), (180.0, 240.0)]
        assert make_windows(100, 120, 60) == []

    def test_bad_fraction(self) -> None:
        bad = np.array([True, False, False, True])
        assert bad_fraction(bad, 0, 4) == 0.5
        assert bad_fraction(bad, 2, 6) == 0.75  # 2 seconds beyond the mask count as bad


# --------------------------------------------------------------------------- #
# audit helpers
# --------------------------------------------------------------------------- #
class TestAuditHelpers:
    def test_run_lengths(self) -> None:
        assert run_lengths(np.array([1, 1, 2, np.nan, np.nan, 3, 3, 3])).tolist() == [2, 2, 1, 1, 1, 3, 3, 3]

    def test_gap_lengths(self) -> None:
        assert gap_lengths(np.array([0, 1, 1, 0, 1, 0, 1, 1, 1], bool)).tolist() == [2, 1, 3]
        assert gap_lengths(np.zeros(3, bool)).tolist() == []

    def test_esense_valid(self) -> None:
        df = pd.DataFrame({"Attention": [0, 50, 50, 50, 60, 61], "Meditation": [40, 40, 40, 40, 41, np.nan]})
        assert esense_valid(df, stale_s=3).tolist() == [False, False, False, False, True, False]
        assert esense_valid(df, stale_s=0).tolist() == [False, True, True, True, True, False]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("S012", "S012"),
            ("s12", "S012"),
            (" S 007 ", "S007"),
            (12, "S012"),
            (12.0, "S012"),
            ("12.0", "S012"),
            (np.int64(5), "S005"),
            ("abc", None),
            (None, None),
            (np.nan, None),
        ],
    )
    def test_normalize_id(self, raw: object, expected: str | None) -> None:
        assert normalize_id(raw) == expected

    def test_parse_pain_types(self) -> None:
        assert parse_pain_types("Headache, back_pain") == "Headache; Back/neck/waist pain"
        assert parse_pain_types("Headache, Toothache") == "Headache; Toothache"
        assert parse_pain_types(np.nan) == ""
        assert parse_pain_types("  ") == ""


class TestFindings:
    def test_sorted_frame(self) -> None:
        f = Findings()
        f.add("INFO", "B_CHECK", "S002")
        f.add("ERROR", "Z_CHECK", "S003", modality="eeg", columns="Delta", detail="x")
        f.add("WARN", "A_CHECK", None)
        f.add("ERROR", "A_CHECK", "S001", other="S009")
        df = f.frame()
        assert list(df.columns) == COLUMNS
        assert df[["severity", "check", "subject_id"]].to_numpy().tolist() == [
            ["ERROR", "A_CHECK", "S001"],
            ["ERROR", "Z_CHECK", "S003"],
            ["WARN", "A_CHECK", ""],
            ["INFO", "B_CHECK", "S002"],
        ]
        assert df.loc[0, "other_subject"] == "S009"

    def test_severity_enum_stored_as_plain_str(self) -> None:
        f = Findings()
        f.add(Severity.WARN, "X")
        f.add("ERROR", "Y")
        df = f.frame()
        assert df["severity"].tolist() == ["ERROR", "WARN"]
        assert all(type(v) is str for v in df["severity"])
        assert SEVERITY_ORDER == {"ERROR": 0, "WARN": 1, "INFO": 2}

    def test_empty(self) -> None:
        df = Findings().frame()
        assert df.empty and list(df.columns) == COLUMNS

    def test_unknown_severity_rejected(self) -> None:
        with pytest.raises(ValueError, match="Unknown severity 'FATAL'"):
            Findings().add("FATAL", "X")


def test_check_columns() -> None:
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "c": [7.0] * 6,
            "d": [np.nan] * 6,
            "e": [1.0, 1.0, 1.0, 1.0, 2.0, 200.0],
        }
    )
    f = Findings()
    check_columns(
        df, list(df.columns), hz=1, sid="S001", mod="eeg", F=f, frozen_run_s=4, ranges={"e": (0, 100, "ERROR")}
    )
    got = f.frame()[["severity", "check", "columns"]].to_numpy().tolist()
    assert got == [
        ["ERROR", "ALL_NAN_COLUMN", "d"],
        ["ERROR", "IDENTICAL_COLUMNS", "a = b"],
        ["ERROR", "OUT_OF_RANGE", "e"],
        ["WARN", "CONSTANT_COLUMN", "c"],
        ["WARN", "FROZEN_RUN", "e"],
    ]


# --------------------------------------------------------------------------- #
# audit.exclusions
# --------------------------------------------------------------------------- #
def _findings(*rows: tuple[str, str, str, str, str]) -> pd.DataFrame:
    f = Findings()
    for sev, check, sid, mod, other in rows:
        f.add(sev, check, sid, modality=mod, other=other)
    return f.frame()


def test_copied_subjects() -> None:
    fnd = _findings(
        ("ERROR", "EXACT_COPY", "S001", "eeg", "S002"),
        ("ERROR", "IDENTICAL_FILE_ACROSS_SUBJECTS", "S002", "watch", "S003"),
        ("ERROR", "PARTIAL_COPY", "S004", "eeg", "S005"),
    )
    assert copied_subjects(fnd) == {"S001": "S002", "S002": "S001, S003", "S003": "S002"}


def test_add_exclusions() -> None:
    table = pd.DataFrame(
        {
            "subject_id": ["S001", "S002", "S003", "S004", "S005"],
            "in_survey": [True, True, False, True, True],
            "age": [20, 40, 22, 25, np.nan],
            "has_eeg": [True, True, True, False, True],
            "has_watch": [True, True, True, True, False],
            "eeg_clean_min": [10.0, 10.0, 10.0, np.nan, 2.0],
            "eeg_missing_pct": [0.0, 0.0, 0.0, np.nan, 30.0],
            "watch_clean_min": [10.0, 10.0, 10.0, 1.0, np.nan],
        }
    )
    fnd = _findings(
        ("ERROR", "EXACT_COPY", "S001", "eeg", "S002"),
        ("WARN", "FROZEN_RUN", "S004", "watch", ""),
        ("ERROR", "LOAD_FAILED", "S005", "watch", ""),
        ("ERROR", "TIME", "S004", "watch", ""),
    )
    out = add_exclusions(table, fnd, {"min_clean_min": 5}, {"eeg_max_missing_pct": 20, "manual": {"S004": "why"}}, 35)
    assert out["exclude"].tolist() == [True, True, True, True, False]
    assert out["exclude_eeg"].tolist() == [True, True, True, True, True]
    assert out["exclude_watch"].tolist() == [True, True, True, True, True]
    assert out["exclusion_reason"].tolist() == [
        "recording identical to: S002",
        "recording identical to: S001; age > 35",
        "not in the survey",
        "manual: why; no EEG file; watch: < 5 min of clean signal",
        "EEG: < 5 min of valid eSense; EEG: > 20% missing seconds; no watch file; watch file cannot be read",
    ]
    assert out["n_error"].tolist() == [1, 1, 0, 1, 1]
    assert out["n_warn"].tolist() == [0, 0, 0, 1, 0]
    assert not out["needs_review"].any()


# --------------------------------------------------------------------------- #
# audit.copies
# --------------------------------------------------------------------------- #
def _rec(x: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"v": x.astype(float)})


def _run_copies(recs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    chk = {
        "copy_window": 30,
        "copy_min_shared": 10,
        "copy_min_coverage": 0.10,
        "copy_error_coverage": 0.50,
        "near_copy_r": 0.999,
    }
    f = Findings()
    find_copies(recs, ["v"], hz=1.0, label="EEG", F=f, chk=chk)
    return f.frame()


def test_find_copies_exact_and_unrelated() -> None:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 1000, 600)
    out = _run_copies({"S001": _rec(a), "S002": _rec(a.copy()), "S003": _rec(rng.integers(0, 1000, 600))})
    assert out[["severity", "check", "subject_id", "other_subject"]].to_numpy().tolist() == [
        ["ERROR", "EXACT_COPY", "S001", "S002"]
    ]
    assert out.loc[0, "columns"] == "EEG: v" and out.loc[0, "detail"] == "v: identical"


def test_find_copies_partial_and_repeat() -> None:
    rng = np.random.default_rng(1)
    a = rng.integers(0, 1000, 600)
    b = np.r_[rng.integers(0, 1000, 300), a[100:400]]  # 300 s of a, 200 s later in b
    c = np.r_[rng.integers(0, 1000, 300)]
    c = np.r_[c, c]  # looped recording
    out = _run_copies({"S001": _rec(a), "S002": _rec(b), "S003": _rec(c)})
    rows = out[["severity", "check", "subject_id", "other_subject"]].to_numpy().tolist()
    # 300 of the 600 s shared -> 47 % of the eligible windows: below copy_error_coverage -> WARN
    assert rows == [["WARN", "PARTIAL_COPY", "S001", "S002"], ["WARN", "REPEATED_SEGMENT", "S003", ""]]
    assert out["detail"].tolist() == [
        "v: 47% of windows, offset +200 s, at 100-400 s in S001",
        "v: 47% of windows repeated 300 s later, at 0-300 s",
    ]


def test_find_copies_near_copy() -> None:
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 600).cumsum()
    out = _run_copies({"S001": _rec(a), "S002": _rec(2 * a + 5 + rng.normal(0, 1e-4, 600))})
    assert out[["severity", "check"]].to_numpy().tolist() == [["ERROR", "NEAR_COPY"]]
    assert out.loc[0, "detail"].startswith("v: almost identical, r = ")


# --------------------------------------------------------------------------- #
# survey.survey_analysis (McGill scoring)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def spec() -> Spec:
    return build_spec(load_survey_config())


def _answers(spec: Spec) -> pd.DataFrame:
    df = pd.DataFrame(np.nan, index=range(3), columns=spec.group_cols, dtype=object)
    df.loc[0, "Group 1"] = "4-Throbbing"  # sensory
    df.loc[0, "Group 5"] = " 2-Frightful"  # affective
    df.loc[0, "Group 19"] = "5-Unbearable"  # evaluative
    df.loc[1, "Group 2"] = "3-Penetrating"  # misc
    levels = list(spec.ppi_levels)
    for k, col in enumerate(spec.ppi_items.values()):
        df[col] = [levels[k % 5], levels[0], np.nan]
    return df


def test_build_spec(spec: Spec) -> None:
    assert spec.group_cols[0] == "Group 1" and len(spec.group_cols) == 20
    assert list(spec.categories) == ["PRI_Sensory", "PRI_Affective", "PRI_Evaluative", "PRI_Misc"]
    assert spec.categories["PRI_Evaluative"] == [19]
    assert spec.index_cols == ["PPI_Score", "PPI_Composite", "NWC", *spec.pri_cols]
    assert spec.ppi_item_cols == [
        "PPI_severe",
        "PPI_bothersome",
        "PPI_interference",
        "PPI_unbearable",
        "PPI_widespread",
    ]


def test_add_scores(spec: Spec) -> None:
    out = add_scores(_answers(spec), spec)
    assert out[
        ["PRI_Sensory", "PRI_Affective", "PRI_Evaluative", "PRI_Misc", "PRI_Total", "NWC"]
    ].to_numpy().tolist() == [[4, 2, 5, 0, 11, 3], [0, 0, 0, 3, 3, 1], [0, 0, 0, 0, 0, 0]]
    assert out["PPI_Score"].tolist()[:2] == [0, 0] and np.isnan(out["PPI_Score"].iloc[2])
    assert out["PPI_Composite"].tolist()[:2] == [2.0, 0.0] and np.isnan(out["PPI_Composite"].iloc[2])


def test_extract_ranks_rejects_answer_without_rank(spec: Spec) -> None:
    df = _answers(spec)
    df.loc[2, "Group 3"] = "Tugging"
    with pytest.raises(ValueError, match="Answers without leading rank"):
        extract_ranks(df, spec)


def test_calculate_ppi_rejects_unknown_label(spec: Spec) -> None:
    df = _answers(spec)
    df.loc[2, spec.ppi_col] = "Terrible"
    with pytest.raises(ValueError, match="PPI labels missing in ppi_levels"):
        add_scores(df, spec)


def test_cronbach_alpha() -> None:
    df = pd.DataFrame({"a": [1, 2, 3, 4, 5], "b": [2, 2, 3, 5, 5], "c": [1, 3, 3, 4, 6], "d": [np.nan, 1, 1, 1, 1]})
    k, items = 3, df[["a", "b", "c"]]
    expected = k / (k - 1) * (1 - items.var().sum() / items.sum(axis=1).var())
    assert cronbach_alpha(df, ["a", "b", "c"]) == pytest.approx(expected, rel=1e-12)
    assert cronbach_alpha(df, ["a", "b", "c"]) == pytest.approx(0.9647577092511013, rel=1e-12)


def test_calculate_pri_r_rejects_incomplete_categories(spec: Spec) -> None:
    from dataclasses import replace

    from survey.survey_analysis import calculate_pri_r

    broken = replace(spec, categories={**spec.categories, "PRI_Sensory": spec.categories["PRI_Sensory"][1:]})
    with pytest.raises(ValueError, match="do not add up to PRI_Total"):
        calculate_pri_r(_answers(spec), broken)  # "4-Throbbing" (group 1) is then in no category
