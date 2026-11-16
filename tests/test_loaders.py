"""Tests of the PhysioPain dataset loaders (``utilis.dataset_loader``).

Run from the project root::

    pytest tests/test_loaders.py -v

Pure helpers are tested on synthetic data; the classes marked ``dataset`` read
the real files on disk (no mocking) and are skipped when the dataset is missing.
"""

from __future__ import annotations

import pandas as pd
import pytest

from utilis.dataset_loader import (
    _normalize_signal,
    _resolve_args,
    add_time_columns,
    load_eeg_raw,
    load_eeg_raw_all,
    load_eeg_raw_group,
    load_signals_config,
    load_survey,
    load_survey_config,
    load_watch_raw,
    load_watch_raw_all,
    load_watch_raw_group,
)
from utilis.definitions import EEG_BANDS, ON_DISK, PainType

# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

# A subject that exists in all pain categories (always present in "All/")
SUBJECT_NO_PAIN = "S012"
SUBJECT_HEADACHE = "S004"
SUBJECT_BACK = "S006"
SUBJECT_MENSTRUAL = "S016"


# ---------------------------------------------------------------------------
# Unit tests: pure-Python helpers
# ---------------------------------------------------------------------------


class TestNormalizeSignal:
    def test_canonical_names(self):
        for name in ("ACC", "BVP", "EDA", "TEMP"):
            assert _normalize_signal(name) == name

    def test_lowercase(self):
        assert _normalize_signal("eda") == "EDA"
        assert _normalize_signal("temp") == "TEMP"

    def test_aliases(self):
        assert _normalize_signal("gsr") == "EDA"
        assert _normalize_signal("accelerometer") == "ACC"
        assert _normalize_signal("temperature") == "TEMP"

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="Unknown signal"):
            _normalize_signal("HR")


class TestResolveArgs:
    def test_subject_only(self):
        sid, pain = _resolve_args("S012", None)
        assert sid == "S012" and pain is None

    def test_pain_only(self):
        sid, pain = _resolve_args("no_pain", None)
        assert sid is None and pain == PainType.NO_PAIN

    def test_subject_then_pain(self):
        sid, pain = _resolve_args("S012", "headache")
        assert sid == "S012" and pain == PainType.HEADACHE

    def test_pain_then_subject(self):
        sid, pain = _resolve_args("headache", "S004")
        assert sid == "S004" and pain == PainType.HEADACHE

    def test_enum_pain(self):
        sid, pain = _resolve_args(PainType.BACK, "S006")
        assert sid == "S006" and pain == PainType.BACK

    def test_both_none(self):
        sid, pain = _resolve_args(None, None)
        assert sid is None and pain is None


class TestAddTimeColumns:
    def test_from_frequency(self):
        df = pd.DataFrame({"v": [1, 2, 3, 4]})
        out = add_time_columns(df, frequency=4.0)
        assert "Time_sec" in out.columns
        assert "Time_min" in out.columns
        assert pytest.approx(out["Time_sec"].iloc[1]) == 0.25

    def test_from_seconds_col(self):
        df = pd.DataFrame({"t": [0.0, 1.0, 2.0], "v": [10, 20, 30]})
        out = add_time_columns(df, seconds_col="t")
        assert pytest.approx(out["Time_min"].iloc[2]) == 2 / 60

    def test_no_args_returns_unchanged(self):
        df = pd.DataFrame({"v": [1, 2]})
        out = add_time_columns(df)
        assert "Time_sec" not in out.columns


# ---------------------------------------------------------------------------
# Config loaders
# ---------------------------------------------------------------------------


class TestConfigLoaders:
    def test_signals_config_keys(self):
        cfg = load_signals_config()
        assert "watch_signals" in cfg
        assert set(cfg["watch_signals"].keys()) == {"ACC", "BVP", "EDA", "TEMP"}

    def test_survey_config_keys(self):
        cfg = load_survey_config()
        for key in ("columns", "ppi_levels", "cleaning", "stats", "category_order", "group_info"):
            assert key in cfg


# ---------------------------------------------------------------------------
# Survey loader
# ---------------------------------------------------------------------------


@pytest.mark.dataset
class TestLoadSurvey:
    def test_returns_dataframe(self):
        df = load_survey("en")
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_columns_stripped(self):
        df = load_survey("en")
        assert all(c == c.strip() for c in df.columns)

    def test_turkish_version(self):
        df = load_survey("tr")
        assert isinstance(df, pd.DataFrame) and len(df) > 0


# ---------------------------------------------------------------------------
# Watch RAW — single subject
# ---------------------------------------------------------------------------


@pytest.mark.dataset
class TestWatchRawSingleSubject:
    @pytest.mark.parametrize("signal", ["ACC", "BVP", "EDA", "TEMP"])
    def test_single_signal_returns_dataframe(self, signal):
        df = load_watch_raw(SUBJECT_NO_PAIN, signal=signal)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0
        assert "Time_sec" in df.columns and "Time_min" in df.columns

    @pytest.mark.parametrize(
        "signal,cols",
        [
            ("ACC", ["x", "y", "z"]),
            ("BVP", ["bvp"]),
            ("EDA", ["eda"]),
            ("TEMP", ["temperature"]),
        ],
    )
    def test_signal_columns_correct(self, signal, cols):
        df = load_watch_raw(SUBJECT_NO_PAIN, signal=signal)
        for col in cols:
            assert col in df.columns

    def test_sampling_rate_stored_in_attrs(self):
        df = load_watch_raw(SUBJECT_NO_PAIN, signal="EDA")
        assert df.attrs.get("fs") == 4.0

    def test_all_signals_returns_dict(self):
        result = load_watch_raw(SUBJECT_NO_PAIN)
        assert isinstance(result, dict)
        assert set(result.keys()) == {"ACC", "BVP", "EDA", "TEMP"}

    def test_dict_values_have_time_cols(self):
        result = load_watch_raw(SUBJECT_NO_PAIN)
        for df in result.values():
            assert "Time_sec" in df.columns

    def test_no_meta_by_default(self):
        df = load_watch_raw(SUBJECT_NO_PAIN, signal="EDA")
        assert "subject_id" not in df.columns

    def test_add_meta_true(self):
        df = load_watch_raw(SUBJECT_NO_PAIN, signal="EDA", add_meta=True)
        assert df["subject_id"].iloc[0] == SUBJECT_NO_PAIN

    def test_argument_order_invariant(self):
        df_a = load_watch_raw(SUBJECT_NO_PAIN, "no_pain", signal="EDA")
        df_b = load_watch_raw("no_pain", SUBJECT_NO_PAIN, signal="EDA")
        assert len(df_a) == len(df_b)

    def test_signal_aliases(self):
        df_gsr = load_watch_raw(SUBJECT_NO_PAIN, signal="gsr")
        df_eda = load_watch_raw(SUBJECT_NO_PAIN, signal="EDA")
        pd.testing.assert_frame_equal(df_gsr, df_eda)

    def test_invalid_signal_raises(self):
        with pytest.raises(ValueError, match="Unknown signal"):
            load_watch_raw(SUBJECT_NO_PAIN, signal="HR")

    def test_unknown_subject_raises(self):
        with pytest.raises(FileNotFoundError):
            load_watch_raw("S999", signal="EDA")


# ---------------------------------------------------------------------------
# Watch RAW — group / all
# ---------------------------------------------------------------------------


@pytest.mark.dataset
class TestWatchRawGroup:
    def test_group_signal_returns_dataframe(self):
        df = load_watch_raw_group("no_pain", signal="EDA")
        assert isinstance(df, pd.DataFrame)
        assert df["subject_id"].nunique() > 1

    def test_group_meta_columns_present(self):
        df = load_watch_raw_group("headache", signal="BVP")
        assert "subject_id" in df.columns
        assert "pain_type" in df.columns
        assert df["pain_type"].unique().tolist() == ["Headache"]

    def test_group_all_signals_returns_dict(self):
        result = load_watch_raw_group("menstrual_pain")
        assert isinstance(result, dict)
        assert set(result.keys()) == {"ACC", "BVP", "EDA", "TEMP"}
        for df in result.values():
            assert df["subject_id"].nunique() > 1

    @pytest.mark.parametrize("pt", ON_DISK)
    def test_each_pain_group_has_data(self, pt):
        df = load_watch_raw_group(pt, signal="EDA")
        assert len(df) > 0

    def test_all_subjects_total_count(self):
        df = load_watch_raw_all(signal="EDA")
        assert df["subject_id"].nunique() == 86

    def test_all_subjects_all_pains_represented(self):
        df = load_watch_raw_all(signal="EDA")
        pain_folders = {pt.value for pt in ON_DISK}
        present = set(df["pain_type"].unique())
        assert present == pain_folders


# ---------------------------------------------------------------------------
# EEG RAW
# ---------------------------------------------------------------------------


@pytest.mark.dataset
class TestEegRaw:
    def test_single_subject_headache(self):
        df = load_eeg_raw(SUBJECT_HEADACHE)
        assert isinstance(df, pd.DataFrame) and len(df) > 0

    def test_has_eeg_band_columns(self):
        df = load_eeg_raw(SUBJECT_HEADACHE)
        for band in EEG_BANDS:
            assert band in df.columns

    def test_time_columns_added(self):
        df = load_eeg_raw(SUBJECT_HEADACHE)
        assert "Time_sec" in df.columns or "Time_min" in df.columns

    def test_group_loading(self):
        df = load_eeg_raw_group("headache")
        assert df["subject_id"].nunique() > 1

    def test_all_subjects(self):
        df = load_eeg_raw_all()
        assert len(df) > 0 and "subject_id" in df.columns

    def test_argument_order_flexible(self):
        df_a = load_eeg_raw(SUBJECT_HEADACHE, "headache")
        df_b = load_eeg_raw("headache", SUBJECT_HEADACHE)
        assert len(df_a) == len(df_b)

    def test_unknown_subject_raises(self):
        with pytest.raises(FileNotFoundError):
            load_eeg_raw("S999")


# ---------------------------------------------------------------------------
# Cross-subject consistency checks
# ---------------------------------------------------------------------------


@pytest.mark.dataset
class TestCrossSubjectConsistency:
    @pytest.mark.parametrize("subject", [SUBJECT_HEADACHE, SUBJECT_BACK, SUBJECT_MENSTRUAL])
    def test_watch_raw_eda_is_float(self, subject):
        df = load_watch_raw(subject, signal="EDA")
        assert pd.api.types.is_float_dtype(df["eda"])

    def test_no_pain_group_pain_type_uniform(self):
        df = load_watch_raw_group("no_pain", signal="EDA")
        assert (df["pain_type"] == PainType.NO_PAIN.value).all()

    def test_concat_group_index_reset(self):
        df = load_watch_raw_group("no_pain", signal="EDA")
        assert df.index.tolist() == list(range(len(df)))


# ---------------------------------------------------------------------------
# pain_type labels
# ---------------------------------------------------------------------------


@pytest.mark.dataset
class TestPainLabels:
    @pytest.mark.parametrize(
        "loader,kwargs",
        [
            (load_watch_raw_group, {"signal": "EDA"}),
            (load_eeg_raw_group, {}),
        ],
    )
    @pytest.mark.parametrize("pt", ON_DISK)
    def test_same_label_from_every_source(self, loader, kwargs, pt):
        df = loader(pt.folder, **kwargs)
        assert df["pain_type"].unique().tolist() == [pt.value]

    def test_single_subject_label(self):
        df = load_eeg_raw(SUBJECT_NO_PAIN, add_meta=True)
        assert df["pain_type"].unique().tolist() == [PainType.NO_PAIN.value]

    def test_watch_raw_single_subject_gets_label(self):
        df = load_watch_raw(SUBJECT_NO_PAIN, signal="EDA", add_meta=True)
        assert df["pain_type"].unique().tolist() == [PainType.NO_PAIN.value]


# ---------------------------------------------------------------------------
# Invalid pain arguments
# ---------------------------------------------------------------------------


@pytest.mark.dataset
class TestInvalidPain:
    @pytest.mark.parametrize(
        "call",
        [
            lambda: load_watch_raw(SUBJECT_NO_PAIN, "headche", signal="EDA"),
            lambda: load_eeg_raw(SUBJECT_NO_PAIN, "headche"),
            lambda: load_eeg_raw("headche"),
            lambda: load_watch_raw_group("headche", signal="EDA"),
        ],
    )
    def test_typo_raises(self, call):
        with pytest.raises(ValueError, match="Unknown pain type"):
            call()

    @pytest.mark.parametrize(
        "call",
        [
            lambda: load_watch_raw(SUBJECT_NO_PAIN, "headache", signal="EDA"),
            lambda: load_eeg_raw(SUBJECT_NO_PAIN, "headache"),
        ],
    )
    def test_wrong_category_raises(self, call):
        with pytest.raises(FileNotFoundError, match="their recording is in 'No pain'"):
            call()

    @pytest.mark.parametrize(
        "call",
        [
            lambda: load_watch_raw(SUBJECT_NO_PAIN, ["headache", "no_pain"], signal="EDA"),
            lambda: load_eeg_raw(SUBJECT_NO_PAIN, ["headache", "no_pain"]),
            lambda: load_eeg_raw(["no_pain"], SUBJECT_NO_PAIN),
        ],
    )
    def test_subject_with_several_categories_raises(self, call):
        with pytest.raises(ValueError, match="at most one pain category"):
            call()

    def test_group_load_with_several_categories_still_works(self):
        df = load_eeg_raw_group(["headache", "no_pain"])
        assert set(df["pain_type"]) == {PainType.HEADACHE.value, PainType.NO_PAIN.value}

    def test_category_without_recordings_raises(self):
        with pytest.raises(FileNotFoundError, match="No EEG files for category"):
            load_eeg_raw("Abdominal pain")

    def test_non_string_argument_raises(self):
        with pytest.raises(TypeError, match="subject ID"):
            load_eeg_raw(12)
