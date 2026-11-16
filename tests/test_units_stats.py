"""Characterization tests of signal features and statistics on synthetic data (no dataset needed).

Also checks that the duplicated implementations (two Benjamini-Hochberg FDR functions, two
``is_binary`` helpers, own partial Spearman vs pingouin) agree, before any of them is merged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pingouin as pg
import pytest

from analysis.association import _rowcorr, boot_cliffs_delta, boot_partial, boot_spearman, cliffs_delta, fdr_bh
from analysis.association import is_binary as is_binary_analysis
from analysis.models import collapse_sparse
from signals.feature_extraction import _summary, hr_from_peaks, hrv_from_ibi, pulse_amplitudes, temp_features
from signals.signal_analysis import (
    _bh_fdr,
    bin_by_subject,
    compare_groups,
    describe_signal,
    flag_outliers,
    group_stats,
    time_seconds,
)
from signals.signal_preprocessing import bvp_filter_and_peaks, esense_filter, temp_filter, trim_edges
from survey.covariates import _is_binary as is_binary_covariates
from survey.covariates import partial_spearman, resolve_column, session_hour, spearman_table


# --------------------------------------------------------------------------- #
# Heart rate / HRV / pulse amplitude
# --------------------------------------------------------------------------- #
class TestHeartRate:
    def test_regular_beats(self) -> None:
        fs = 10.0
        peaks = np.arange(0, 61 * fs, 0.8 * fs).astype(int)  # 75 bpm, 8 samples per beat
        r = hr_from_peaks(peaks, fs, 0, 60)
        assert r["segment_ok"] and r["n_valid"] == len(r["ibi"]) == 74
        assert r["hr_mean"] == pytest.approx(75.0) and r["hr_median"] == pytest.approx(75.0)
        assert r["coverage"] == pytest.approx(74 * 0.8 / 60)
        assert r["bad_ratio"] == 0.0

    def test_too_few_peaks(self) -> None:
        r = hr_from_peaks(np.array([10]), 64.0, 0, 60)
        assert not r["segment_ok"] and np.isnan(r["hr_mean"]) and r["coverage"] == 0.0 and r["bad_ratio"] == 1.0

    def test_outlier_ibis_rejected(self) -> None:
        fs = 10.0
        t = np.r_[np.arange(0, 30, 1.0), 29.5, np.arange(31, 61, 1.0)]  # extra beat at 29.5 s
        t.sort()
        r = hr_from_peaks((t * fs).astype(int), fs, 0, 61, succ_tol=0.2)
        assert r["valid"].sum() == len(r["ibi"]) - 2  # 0.5 s and 1.5 s IBIs: outside +-30 %
        assert r["hr_mean"] == pytest.approx(60.0)
        assert r["hrv_valid"].sum() == r["valid"].sum() - 1  # the 1.0 s IBI after the 1.5 s one

    def test_low_coverage_not_ok(self) -> None:
        fs = 10.0
        peaks = (np.arange(0, 20, 1.0) * fs).astype(int)  # beats only in the first 20 s
        r = hr_from_peaks(peaks, fs, 0, 60, min_coverage=0.7)
        assert not r["segment_ok"] and np.isnan(r["hr_mean"])

    def test_hrv(self) -> None:
        ibi = np.array([0.8, 0.9, 0.7, 0.8, 1.6, 0.8])
        valid = np.array([True, True, True, True, False, True])
        out = hrv_from_ibi(ibi, valid)
        assert out["hrv_rmssd"] == pytest.approx(np.sqrt(np.mean(np.array([100.0, -200.0, 100.0]) ** 2)))
        assert out["hrv_sdnn"] == pytest.approx(np.std([0.8, 0.9, 0.7, 0.8, 0.8], ddof=1) * 1000)
        assert np.isnan(hrv_from_ibi(ibi[:2], valid[:2])["hrv_rmssd"])

    def test_pulse_amplitudes(self) -> None:
        sig = np.array([0, 5, 1, -2, 6, 3, 0, 4.0])
        assert pulse_amplitudes(sig, np.array([1, 4, 7])).tolist() == [8.0, 4.0]
        assert pulse_amplitudes(sig, np.array([1])).tolist() == []

    def test_bvp_filter_and_peaks_findpeaks(self) -> None:
        fs = 64.0
        t = np.arange(0, 60, 1 / fs)
        x = np.sin(2 * np.pi * 1.25 * t)  # 75 bpm
        x[1000:1010] = np.nan
        filtered, peaks = bvp_filter_and_peaks(x, fs, peak_method="findpeaks")
        assert len(filtered) == len(x)
        assert peaks.min() >= 3 * fs and peaks.max() < len(x) - 3 * fs
        assert not np.isin(np.arange(1000, 1010), peaks).any()
        assert np.median(np.diff(peaks)) / fs == pytest.approx(0.8, abs=0.02)

    def test_bvp_filter_rejects_bad_options(self) -> None:
        with pytest.raises(ValueError, match="all NaN"):
            bvp_filter_and_peaks(np.full(100, np.nan), 64.0)
        with pytest.raises(ValueError, match="filter_method"):
            bvp_filter_and_peaks(np.zeros(1000), 64.0, filter_method="butter")


def test_summary_median_of_usable_windows() -> None:
    win = pd.DataFrame({"usable": [True, False, True, True], "f": [1.0, 100.0, 3.0, 2.0]})
    assert _summary(win, ["f"], 3, "x") == {"x_n_windows": 3, "f": 2.0}
    out = _summary(win, ["f"], 4, "x")
    assert out["x_n_windows"] == 3 and np.isnan(out["f"])


def test_temp_features() -> None:
    t = np.arange(0, 600, 0.25)
    df = pd.DataFrame({"Time_sec": t, "temperature": 33 + t / 60 * 0.1})
    out = temp_features(df)
    assert out["temp_slope"] == pytest.approx(0.1)
    assert out["temp_mean"] == pytest.approx(33 + (120 + 599.75) / 2 / 60 * 0.1)
    assert out["temp_n"] == (t >= 120).sum()


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def test_esense_filter_and_trim() -> None:
    df = pd.DataFrame({"time": np.arange(6.0), "Attention": [0, 50, 101, 40, 30, 20], "Meditation": [1, 2, 3, 0, 5, 6]})
    out = esense_filter(df)
    assert out["Attention"].isna().tolist() == [True, False, True, False, False, False]
    assert out["Meditation"].isna().tolist() == [False, False, False, True, False, False]
    assert trim_edges(df, 1, 2)["time"].tolist() == [1.0, 2.0, 3.0]


def test_temp_filter_removes_range_and_jumps() -> None:
    temp = np.r_[np.full(20, 33.0), 20.0, np.full(20, 33.0), 35.0, np.full(20, 33.0)]
    out = temp_filter(pd.DataFrame({"temperature": temp}), sigma_sec=0.0, fs=4.0)
    nan = out["temperature"].isna().to_numpy()
    assert nan[20] and nan[41] and nan[42]  # out of range, jump up, jump back
    assert nan.sum() == 3


# --------------------------------------------------------------------------- #
# signals.signal_analysis
# --------------------------------------------------------------------------- #
def test_time_seconds_priority() -> None:
    assert time_seconds(pd.DataFrame({"Time_min": [1.0], "time": [5.0]})).tolist() == [60.0]
    assert time_seconds(pd.DataFrame({"Time_sec": [2.0], "Time_min": [1.0]})).tolist() == [2.0]
    assert time_seconds(pd.DataFrame({"v": [7, 8]})).tolist() == [0.0, 1.0]


def test_bin_and_group_stats() -> None:
    df = pd.DataFrame(
        {"subject_id": ["A"] * 4 + ["B"] * 2, "Time_sec": [0, 0.5, 1, 1.5, 0, 1], "v": [1.0, 3.0, 5.0, 7.0, 10.0, 20.0]}
    )
    binned = bin_by_subject(df, "v")
    assert binned.to_numpy().tolist() == [
        ["A", 0.0, 0.0, 2.0],
        ["A", 1.0, 1 / 60, 6.0],
        ["B", 0.0, 0.0, 10.0],
        ["B", 1.0, 1 / 60, 20.0],
    ]
    gs = group_stats(binned, min_n=2)
    assert gs["mean"].tolist() == [6.0, 13.0] and gs["n"].tolist() == [2, 2]
    assert gs["std"].tolist() == pytest.approx([np.std([2, 10], ddof=1), np.std([6, 20], ddof=1)])


def test_describe_signal() -> None:
    out = describe_signal(pd.DataFrame({"v": [1.0, 2.0, 3.0, np.nan, 4.0]}), ["v"])
    assert out.loc["v", "mean"] == 2.5 and out.loc["v", "median"] == 2.5 and out.loc["v", "max"] == 4.0


def test_flag_outliers() -> None:
    feats = pd.DataFrame({"subject_id": list("ABCDEF"), "f": [1.0, 2.0, 2.0, 3.0, 2.0, 50.0]})
    out = flag_outliers(feats, ["f"])
    assert out["subject_id"].tolist() == ["F"] and out["value"].tolist() == [50.0]


def test_compare_groups() -> None:
    feats = pd.DataFrame(
        {
            "pain_type": ["a"] * 5 + ["b"] * 5,
            "f": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0],
            "g": [5, 3, 1, 4, 2, 2, 5, 1, 3, 4.0],
        }
    )
    out = compare_groups(feats, ["f", "g"])
    assert out.loc["f", "test"] == "Mann-Whitney U" and out.loc["f", "statistic"] == 0.0
    assert out.loc["f", "effect size"] == -1.0
    assert out.loc["f", "p"] == pytest.approx(0.007936507936507936)
    assert out.loc["g", "effect size"] == 0.0


# --------------------------------------------------------------------------- #
# Duplicated implementations must agree
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seed", range(5))
def test_two_fdr_implementations_agree(seed: int) -> None:
    rng = np.random.default_rng(seed)
    p = np.r_[rng.uniform(0, 1, 40), rng.uniform(0, 0.01, 10), [0.05, 0.05, 1.0, np.nan, np.nan]]
    rng.shuffle(p)
    a, b = _bh_fdr(p), fdr_bh(p)
    np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
    np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=1e-12, atol=0)


def test_fdr_all_nan() -> None:
    p = np.array([np.nan, np.nan])
    assert np.isnan(_bh_fdr(p)).all() and np.isnan(fdr_bh(p)).all()


@pytest.mark.parametrize(
    "values",
    [
        [0, 1, 1, 0],
        [0.0, 1.0, np.nan],
        [True, False],
        [1, 1, 1],
        [0, 1, 2],
        [0.5, 1.0],
        [np.nan, np.nan],
        [],
        ["0", "1"],
    ],
)
def test_two_is_binary_implementations_agree(values: list) -> None:
    s = pd.Series(values, dtype=object if values and isinstance(values[0], str) else None)
    assert is_binary_analysis(s) == is_binary_covariates(s)


def test_partial_spearman_matches_pingouin() -> None:
    rng = np.random.default_rng(3)
    n = 40
    z1, z2 = rng.normal(size=n), rng.integers(0, 2, n)
    df = pd.DataFrame({"x": z1 + rng.normal(size=n), "y": z1 + z2 + rng.normal(size=n), "z1": z1, "z2": z2})
    ours = partial_spearman(df, "x", "y", ["z1", "z2"])
    ref = pg.partial_corr(df, x="x", y="y", covar=["z1", "z2"], method="spearman")
    assert ours["n"] == 40 and ours["k"] == 2
    assert ours["rho"] == pytest.approx(float(ref["r"].iloc[0]), rel=1e-10)
    p_col = "p_val" if "p_val" in ref else "p-val"
    assert ours["p"] == pytest.approx(float(ref[p_col].iloc[0]), rel=1e-8)
    assert np.isnan(partial_spearman(df.head(5), "x", "y", ["z1", "z2"])["rho"])


# --------------------------------------------------------------------------- #
# analysis.association helpers
# --------------------------------------------------------------------------- #
def test_cliffs_delta() -> None:
    assert cliffs_delta(np.array([3.0, 4.0]), np.array([1.0, 2.0])) == 1.0
    assert cliffs_delta(np.array([1.0, 3.0]), np.array([2.0, 2.0])) == 0.0
    assert cliffs_delta(np.array([1.0]), np.array([1.0, 2.0])) == -0.5


def test_rowcorr() -> None:
    a = np.array([[1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
    b = np.array([[2.0, 4.0, 7.0], [1.0, 2.0, 3.0]])
    out = _rowcorr(a, b)
    assert out[0] == pytest.approx(np.corrcoef(a[0], b[0])[0, 1]) and np.isnan(out[1])


def test_bootstraps_are_seeded_and_bracket_the_estimate() -> None:
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=30), rng.normal(size=30)
    z = rng.normal(size=(30, 2))
    y = y + x
    lo, hi = boot_spearman(x, y, 500, np.random.default_rng(0))
    assert (lo, hi) == boot_spearman(x, y, 500, np.random.default_rng(0))
    assert lo < 0.6 < hi
    a, b = boot_partial(x, y, z, 500, np.random.default_rng(0))
    assert (a, b) == boot_partial(x, y, z, 500, np.random.default_rng(0)) and a < b
    c, d = boot_cliffs_delta(x[:15] + 2, x[15:], 500, np.random.default_rng(0))
    assert (c, d) == boot_cliffs_delta(x[:15] + 2, x[15:], 500, np.random.default_rng(0)) and c <= d <= 1


def test_collapse_sparse() -> None:
    y = pd.Series([0] * 10 + [1] * 6 + [2] * 2 + [3] * 1 + [4] * 7)
    out = collapse_sparse(y, 5)
    assert out.value_counts().sort_index().to_dict() == {0: 10, 1: 9, 4: 7}
    assert collapse_sparse(pd.Series([0, 0, 1]), 5).tolist() == [0, 0, 1]  # two levels are kept


# --------------------------------------------------------------------------- #
# survey.covariates
# --------------------------------------------------------------------------- #
def test_resolve_column() -> None:
    df = pd.DataFrame(columns=["How  many\nhours?", "Other"])
    assert resolve_column(df, "How many hours?") == "How  many\nhours?"
    with pytest.raises(KeyError, match="not found"):
        resolve_column(df, "Missing")


def test_session_hour() -> None:
    subjects = pd.DataFrame({"subject_id": ["S1", "S2"], "session_start_unix": [1_700_000_000.0, np.nan]})
    out = session_hour(subjects, 3)
    assert out.index.tolist() == ["S1", "S2"] and out.name == "session_hour"
    assert out["S1"] == pytest.approx(1 + 13 / 60) and np.isnan(out["S2"])  # 22:13 UTC -> 01:13 local


def test_spearman_table() -> None:
    df = pd.DataFrame({"a": np.arange(12.0), "b": np.arange(12.0) ** 2, "c": [1.0] * 12})
    out = spearman_table(df, ["a"], ["a", "b", "c"])
    assert out[["variable_1", "variable_2", "n"]].to_numpy().tolist() == [["a", "b", 12], ["a", "c", 12]]
    assert out["rho"].iloc[0] == pytest.approx(1.0) and np.isnan(out["rho"].iloc[1])


@pytest.mark.parametrize("table", ["confirmatory", "exploratory", "sensitivity", "pain_types"])
def test_two_fdr_implementations_agree_on_thesis_p_values(table: str) -> None:
    from utilis.definitions import PROJECT_ROOT

    res = pd.read_csv(PROJECT_ROOT / "results" / "analysis" / f"{table}.csv")
    for col in [c for c in ("p", "p_adj") if c in res]:
        p = res[col].to_numpy(float)
        a, b = _bh_fdr(p), fdr_bh(p)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_allclose(a[~np.isnan(a)], b[~np.isnan(b)], rtol=1e-12, atol=0)
