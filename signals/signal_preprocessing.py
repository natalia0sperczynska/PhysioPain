"""Cleaning of the raw signals (step 3 of the analysis plan).

Every function works on ONE recording or, with ``subject_col``, on a stacked group
DataFrame processed subject by subject (filters never run across two recordings)::

    EEG eSense    esense_filter      values outside 1-100 -> NaN (0 = no reliable value), optional smoothing
    EDA           eda_filter         values outside 0.01-100 uS -> NaN, Gaussian low-pass (sigma 1 s)
    TEMP          temp_filter        values outside the skin range -> NaN, jumps -> NaN, Gaussian smoothing
    BVP           bvp_filter_and_peaks   Chebyshev II band-pass 0.5-5 Hz + pulse peak detection (NeuroKit2)

EEG band powers are NOT smoothed for feature extraction: features are medians over
windows, which are already robust to single-second spikes. ``gaussian_filter_df`` is
kept for plotting smoothed EEG.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import neurokit2 as nk
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.ndimage import gaussian_filter1d
from scipy.signal import cheby2, find_peaks, sosfiltfilt

from signals.signal_analysis import time_seconds
from utilis.definitions import EEG_MARKERS


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def trim_edges(
    df: pd.DataFrame, start_sec: float = 0.0, end_sec: float = 0.0, subject_col: str | None = None
) -> pd.DataFrame:
    """Cuts the first ``start_sec`` and last ``end_sec`` seconds of every recording.

    Call it AFTER filtering (filters need the edge samples). Rows keep their index.
    """
    t = time_seconds(df)
    if subject_col is None:
        t0, t1 = t.min(), t.max()
    else:
        g = t.groupby(df[subject_col])
        t0, t1 = g.transform("min"), g.transform("max")
    keep = (t >= t0 + start_sec) & (t <= t1 - end_sec)
    return df.loc[keep].copy()


def _gaussian_1d(values: pd.Series, sigma: float, mode: str = "nearest") -> np.ndarray:
    """Gaussian filter of one series; NaNs are bridged for filtering and kept as NaN."""
    s = values.astype(float)
    nan_mask = s.isna().to_numpy()
    if nan_mask.all() or sigma <= 0:
        return s.to_numpy()
    out = gaussian_filter1d(s.interpolate(limit_direction="both").to_numpy(), sigma=sigma, mode=mode)
    out[nan_mask] = np.nan
    return out


def gaussian_filter_df(
    df: pd.DataFrame, columns: Sequence[str], sigma: float = 2.0, subject_col: str | None = None, mode: str = "nearest"
) -> pd.DataFrame:
    """Gaussian-filters ``columns`` (sigma in SAMPLES); returns a copy.

    With ``subject_col`` every subject is filtered separately, in time order.
    """
    out = df.copy()
    columns = list(columns)
    out[columns] = out[columns].astype(float)
    groups = [(None, out)] if subject_col is None else out.groupby(subject_col, sort=False)
    for _, g in groups:
        idx = g.index[np.argsort(time_seconds(g).to_numpy(), kind="stable")]
        for c in columns:
            out.loc[idx, c] = _gaussian_1d(g.loc[idx, c], sigma, mode)
    return out


def _range_to_nan(df: pd.DataFrame, columns: Sequence[str], lo: float, hi: float) -> pd.DataFrame:
    out = df.copy()
    for c in columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out.loc[~out[c].between(lo, hi), c] = np.nan
    return out


# --------------------------------------------------------------------------- #
# EEG eSense
# --------------------------------------------------------------------------- #
def esense_filter(
    df: pd.DataFrame,
    columns: Sequence[str] = EEG_MARKERS,
    min_val: float = 1.0,
    max_val: float = 100.0,
    sigma: float = 0.0,
    subject_col: str | None = None,
) -> pd.DataFrame:
    """Attention / Meditation outside [1, 100] -> NaN (0 = the device could not compute a value).

    sigma > 0 additionally smooths (in samples; 1 sample = 1 s) - for plots only.
    """
    out = _range_to_nan(df, columns, min_val, max_val)
    return gaussian_filter_df(out, columns, sigma=sigma, subject_col=subject_col) if sigma > 0 else out


# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
def eda_filter(
    df: pd.DataFrame,
    column: str = "eda",
    min_val: float = 0.01,
    max_val: float = 100.0,
    sigma_sec: float = 1.0,
    fs: float = 4.0,
    subject_col: str | None = None,
) -> pd.DataFrame:
    """EDA outside the E4 range [0.01, 100] uS -> NaN, then Gaussian low-pass (sigma in SECONDS).

    NeuroKit2 skips its own low-pass filter at 4 Hz ("sampled at very low frequency"),
    so this smoothing is the only low-pass step for EDA.
    """
    out = _range_to_nan(df, [column], min_val, max_val)
    return gaussian_filter_df(out, [column], sigma=sigma_sec * fs, subject_col=subject_col)


# --------------------------------------------------------------------------- #
# Skin temperature
# --------------------------------------------------------------------------- #
def _temp_remove_jumps(
    df: pd.DataFrame, column: str, fs: float, max_jump_per_s: float, subject_col: str | None = None
) -> pd.DataFrame:
    """Sample-to-sample changes faster than max_jump_per_s (C/s) -> NaN (contact loss)."""
    out = df.copy()
    groups = [(None, out)] if subject_col is None else out.groupby(subject_col, sort=False)
    for _, g in groups:
        step = g[column].diff().abs() * fs
        out.loc[step.index[step > max_jump_per_s], column] = np.nan
    return out


def temp_filter(
    df: pd.DataFrame,
    column: str = "temperature",
    min_temp: float = 25.0,
    max_temp: float = 40.0,
    sigma_sec: float = 2.0,
    fs: float = 4.0,
    max_jump_per_s: float | None = 0.5,
    subject_col: str | None = None,
) -> pd.DataFrame:
    """Range -> NaN, jumps -> NaN, then Gaussian smoothing (sigma in SECONDS; E4 TEMP 4 Hz)."""
    out = _range_to_nan(df, [column], min_temp, max_temp)
    if max_jump_per_s is not None:
        out = _temp_remove_jumps(out, column, fs, max_jump_per_s, subject_col)
    return gaussian_filter_df(out, [column], sigma=sigma_sec * fs, subject_col=subject_col)


# --------------------------------------------------------------------------- #
# BVP
# --------------------------------------------------------------------------- #
def bvp_filter_and_peaks(
    bvp_raw: ArrayLike,
    fs: float,
    filter_method: str = "cheby2",
    peak_method: str = "neurokit",
    min_peak_distance: float = 0.4,
    edge_sec: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Band-pass filter of the whole recording and pulse peak detection, done once.

    Returns (filtered signal, peak sample indices). NaN gaps are bridged for filtering;
    peaks inside gaps and within ``edge_sec`` of the ends (filter transient) are dropped.
    """
    x = np.asarray(bvp_raw, dtype=float)
    bad = ~np.isfinite(x)
    if bad.all():
        raise ValueError("BVP is all NaN")
    if bad.any():
        x = pd.Series(x).interpolate(limit_direction="both").to_numpy()

    if filter_method == "cheby2":
        filtered = sosfiltfilt(cheby2(4, 20, [0.5, 5], btype="bandpass", fs=fs, output="sos"), x)
    elif filter_method == "elgendi":
        filtered = nk.ppg_clean(x, sampling_rate=fs, method="elgendi")
    else:
        raise ValueError("filter_method must be 'cheby2' or 'elgendi'")

    if peak_method == "neurokit":
        _, info = nk.ppg_peaks(filtered, sampling_rate=fs)
        peaks = np.asarray(info["PPG_Peaks"], dtype=int)
    elif peak_method == "findpeaks":
        peaks, _ = find_peaks(filtered, height=0, distance=int(min_peak_distance * fs))
    else:
        raise ValueError("peak_method must be 'neurokit' or 'findpeaks'")

    peaks = peaks[~bad[peaks]]
    edge = int(edge_sec * fs)
    return filtered, peaks[(peaks >= edge) & (peaks < len(x) - edge)]


def bvp_filter_group(
    df: pd.DataFrame,
    bvp_col: str = "bvp",
    fs: float | None = None,
    subject_col: str | None = None,
    edge_sec: float = 3.0,
    **kw: Any,
) -> pd.DataFrame:
    """Band-pass BVP per subject; adds a bool column ``bvp_peak`` (for plots)."""
    out = df.copy()
    out["bvp_peak"] = False
    groups = [(None, out)] if subject_col is None else out.groupby(subject_col, sort=False)
    for _, g in groups:
        t = time_seconds(g).to_numpy()
        idx = g.index[np.argsort(t, kind="stable")]
        f = fs if fs is not None else float(1.0 / np.median(np.diff(np.sort(t))))
        try:
            filtered, peaks = bvp_filter_and_peaks(g.loc[idx, bvp_col].to_numpy(float), f, edge_sec=edge_sec, **kw)
        except ValueError:  # whole recording NaN
            out.loc[idx, bvp_col] = np.nan
            continue
        out.loc[idx, bvp_col] = filtered
        out.loc[idx[peaks], "bvp_peak"] = True
    return out
