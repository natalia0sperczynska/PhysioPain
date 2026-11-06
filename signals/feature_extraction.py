"""Feature extraction: one value per participant and feature (step 3 of the analysis plan).

Pipeline for every participant (parameters: ``config_signals.yaml``, section ``features``):

1. clean each raw signal (signals.signal_preprocessing),
2. cut the recording into non-overlapping windows of ``window_s`` seconds after ``trim_start_s``
   (signals.windows),
3. compute the features in every window and mark the window usable or not,
4. summarise: the participant's value = median over usable windows; NaN if fewer than
   ``min_windows`` windows are usable.

Features (definitions and rationale: docs/FEATURES.md)::

    EEG    eeg_rel_delta                                  delta / all bands (artefact indicator)
           eeg_rel_theta, eeg_rel_alpha, eeg_rel_beta, eeg_rel_gamma   band / (theta+alpha+beta+gamma)
           eeg_theta_beta, eeg_alpha_beta                 band power ratios
           eeg_attention, eeg_meditation                  eSense
    BVP    hr_mean, hrv_rmssd, hrv_sdnn, bvp_amplitude
    EDA    eda_scl, eda_scr_per_min, eda_scr_amplitude
    TEMP   temp_mean, temp_slope
    ACC    acc_motion_pct (covariate)

Quality columns ``*_n_windows`` give the number of usable windows behind each modality.

Entry points
    subject_features(subject_id)      -> (features dict, window table) for one participant
    feature_table()                   -> (features, windows) for the whole analysis sample
    save_features / load_features     -> results/features.csv, results/feature_windows.csv
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypedDict, cast

import neurokit2 as nk
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from audit.recordings import esense_valid
from signals.signal_analysis import time_seconds
from signals.signal_preprocessing import bvp_filter_and_peaks, eda_filter, temp_filter
from signals.windows import bad_fraction, make_windows, watch_quality_seconds
from utilis import dataset_loader as dl
from utilis.config_types import FeatureConfig
from utilis.definitions import EEG_MARKERS, FEATURE_WINDOWS_FILE, FEATURES_FILE, SUBJECT_COL, SUBJECTS_FILE

WINDOWS_FILE = FEATURE_WINDOWS_FILE  # old name, kept for existing imports (FEATURES_FILE is re-exported)

EEG_BAND_GROUPS = {
    "delta": ["Delta"],
    "theta": ["Theta"],
    "alpha": ["Alpha1", "Alpha2"],
    "beta": ["Beta1", "Beta2"],
    "gamma": ["Gamma1", "Gamma2"],
}
#: Bands whose relative power is computed WITHOUT delta: on a single frontal dry electrode delta is
#: dominated by eye blinks and movement, so it would drive every other relative power.
NON_DELTA = ["theta", "alpha", "beta", "gamma"]
EEG_FEATURES = [
    *(f"eeg_rel_{b}" for b in EEG_BAND_GROUPS),
    "eeg_theta_beta",
    "eeg_alpha_beta",
    "eeg_attention",
    "eeg_meditation",
]
BVP_FEATURES = ["hr_mean", "hrv_rmssd", "hrv_sdnn", "bvp_amplitude"]
EDA_FEATURES = ["eda_scl", "eda_scr_per_min", "eda_scr_amplitude"]
TEMP_FEATURES = ["temp_mean", "temp_slope"]
ACC_FEATURES = ["acc_motion_pct"]
ALL_FEATURES = EEG_FEATURES + BVP_FEATURES + EDA_FEATURES + TEMP_FEATURES + ACC_FEATURES
#: Confirmatory features of the analysis plan (step 5); the others are exploratory.
CONFIRMATORY = ["hr_mean", "hrv_rmssd", "eda_scl", "eda_scr_per_min", "bvp_amplitude", "eeg_rel_alpha"]


class HrResult(TypedDict):
    """Result of :func:`hr_from_peaks` for one segment (arrays are per inter-beat interval)."""

    ibi: np.ndarray
    valid: np.ndarray
    hrv_valid: np.ndarray
    hr_inst: np.ndarray
    hr_inst_t: np.ndarray
    hr_mean: float
    hr_median: float
    coverage: float
    bad_ratio: float
    n_valid: int
    segment_ok: bool


def feature_config() -> FeatureConfig:
    """``features`` section of config_signals.yaml plus the ``quality`` thresholds it relies on."""
    cfg = dl.load_signals_config()
    return cast(FeatureConfig, {**cfg["features"], "quality": cfg["quality"]})


# --------------------------------------------------------------------------- #
# Heart rate and HRV from BVP peaks
# --------------------------------------------------------------------------- #
def hr_from_peaks(
    peaks: ArrayLike,
    fs: float,
    t0: float,
    t1: float,
    ibi_min: float = 0.4,
    ibi_max: float = 1.5,
    rel_tol: float | None = 0.3,
    min_coverage: float = 0.7,
    succ_tol: float | None = None,
) -> HrResult:
    r"""Validated inter-beat intervals (IBI) of ONE segment [t0, t1) seconds, from the global peak list.

    With pulse peaks at times :math:`t_j`, :math:`\mathrm{IBI}_j = t_{j+1} - t_j`. An IBI is valid when
    it lies within [ibi_min, ibi_max] s and within +-rel_tol of the median valid IBI of the segment.
    The segment is OK when valid IBIs cover >= min_coverage of its time:

    .. math::

        \text{coverage} = \frac{\sum_{j\,\text{valid}} \mathrm{IBI}_j}{t_1 - t_0}, \qquad
        \mathrm{HR} = \frac{60}{\overline{\mathrm{IBI}}_{\text{valid}}}\ [\text{bpm}]

    See :ref:`f-hr`.

    ``hrv_valid`` (used for HRV only) additionally rejects an IBI that differs from the previous IBI
    by more than ``succ_tol`` (e.g. 0.2 = 20 %, Kleiger et al. 1987): a missed or extra beat creates
    a short/long pair that is plausible against the median but inflates RMSSD. HR and coverage do
    not use it, so this check never removes a window.
    """
    p = np.asarray(peaks)
    p = p[(p >= t0 * fs) & (p < t1 * fs)]
    out: HrResult = {
        "ibi": np.array([]),
        "valid": np.array([], dtype=bool),
        "hrv_valid": np.array([], dtype=bool),
        "hr_inst": np.array([]),
        "hr_inst_t": np.array([]),
        "hr_mean": np.nan,
        "hr_median": np.nan,
        "coverage": 0.0,
        "bad_ratio": 1.0,
        "n_valid": 0,
        "segment_ok": False,
    }
    if len(p) < 2:
        return out
    ibi = np.diff(p) / fs
    valid = (ibi >= ibi_min) & (ibi <= ibi_max)
    if rel_tol is not None and valid.any():
        med = np.median(ibi[valid])
        valid &= np.abs(ibi - med) <= rel_tol * med
    coverage = float(ibi[valid].sum() / (t1 - t0))  # share of TIME, not of the number of IBIs
    ok = coverage >= min_coverage and valid.any()
    hrv_valid = valid.copy()
    if succ_tol is not None:
        jump = np.r_[False, np.abs(np.diff(ibi)) > succ_tol * ibi[:-1]]
        hrv_valid &= ~jump
    out.update(
        {
            "ibi": ibi,
            "valid": valid,
            "hrv_valid": hrv_valid,
            "hr_inst": 60.0 / ibi[valid],
            "hr_inst_t": p[1:][valid] / fs,
            "coverage": coverage,
            "bad_ratio": float(1.0 - valid.mean()),
            "n_valid": int(valid.sum()),
            "segment_ok": bool(ok),
        }
    )
    if ok:
        out["hr_mean"] = float(60.0 / ibi[valid].mean())  # = beats / time
        out["hr_median"] = float(np.median(60.0 / ibi[valid]))
    return out


def hrv_from_ibi(ibi: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    r"""Time-domain HRV of one segment from validated IBIs (seconds); results in ms.

    .. math::

        \mathrm{RMSSD} = \sqrt{\frac{1}{M}\sum_{j=1}^{M} \left(\mathrm{IBI}_{j+1} - \mathrm{IBI}_j\right)^2},
        \qquad
        \mathrm{SDNN} = \sqrt{\frac{1}{N-1}\sum_{j=1}^{N} \left(\mathrm{IBI}_j - \overline{\mathrm{IBI}}\right)^2}

    RMSSD uses only the :math:`M` successive differences between two ADJACENT valid IBIs, so a
    rejected beat never creates an artificial difference. Pass ``hrv_valid`` from :func:`hr_from_peaks`.
    See :ref:`f-hrv`.
    """
    good = ibi[valid]
    pairs = valid[1:] & valid[:-1]
    diffs = np.diff(ibi)[pairs] * 1000.0  # ms
    return {
        "hrv_sdnn": float(np.std(good, ddof=1) * 1000.0) if len(good) > 2 else np.nan,
        "hrv_rmssd": float(np.sqrt(np.mean(diffs**2))) if len(diffs) > 1 else np.nan,
    }


def pulse_amplitudes(filtered: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    r"""Peak-to-trough amplitude of every beat: peak minus the minimum since the previous peak.

    .. math:: A_j = s(p_j) - \min_{p_{j-1} \le i < p_j} s(i)

    where :math:`s` is the band-pass filtered BVP and :math:`p_j` the peak samples. See :ref:`f-bvp-amp`.
    """
    if len(peaks) < 2:
        return np.array([])
    return np.array([filtered[b] - filtered[a:b].min() for a, b in itertools.pairwise(peaks)])


def hr_windows(
    peaks: ArrayLike,
    fs: float,
    n_samples: int,
    win_sec: float = 60.0,
    step_sec: float = 60.0,
    edge_sec: float = 3.0,
    **kw: Any,
) -> pd.DataFrame:
    """HR in consecutive windows over the whole recording (used by plot_hr_subject)."""
    rows, t, t_end = [], edge_sec, n_samples / fs - edge_sec
    while t + win_sec <= t_end + 1e-9:
        r = hr_from_peaks(peaks, fs, t, t + win_sec, **kw)
        rows.append(
            {
                "t_start": t,
                "t_end": t + win_sec,
                "n_valid": r["n_valid"],
                "coverage": r["coverage"],
                "hr_mean": r["hr_mean"],
                "hr_median": r["hr_median"],
                "ok": r["segment_ok"],
            }
        )
        t += step_sec
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# EDA decomposition and temperature (single-recording helpers)
# --------------------------------------------------------------------------- #
def eda_feature_extraction(
    eda_signal: pd.DataFrame | pd.Series | ArrayLike,
    sampling_rate: float = 4.0,
    column: str = "eda",
    min_amplitude: float = 0.0,
) -> dict[str, Any]:
    """EDA decomposition with NeuroKit2 (tonic = SCL, phasic peaks = SCR) of one cleaned recording.

    Only peaks with SCR_Amplitude >= ``min_amplitude`` (uS) count as responses; they are marked
    in the added column ``SCR_Valid``. NeuroKit2 itself keeps peaks of any size, and at 4 Hz many
    of them are noise of a few thousandths of a uS (convention: 0.01-0.05 uS minimum).

    NaNs (samples outside the valid range, set by eda_filter) are interpolated first, because
    nk.eda_process fails on NaN; their share is reported as EDA_nan_pct.
    """
    x = eda_signal[column] if isinstance(eda_signal, pd.DataFrame) else pd.Series(eda_signal)
    x = pd.to_numeric(x, errors="coerce").reset_index(drop=True)
    n_nan = int(x.isna().sum())
    if n_nan == len(x):
        raise ValueError("EDA signal is all NaN")
    x = x.interpolate(limit_direction="both")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*sampled at very low frequency.*")  # expected at 4 Hz
        signals, info = nk.eda_process(x, sampling_rate=sampling_rate)
    peaks = (signals["SCR_Peaks"] == 1) & (signals["SCR_Amplitude"] >= min_amplitude)
    signals["SCR_Valid"] = peaks.astype(int)
    minutes = len(x) / sampling_rate / 60.0
    return {
        "signals": signals,
        "info": info,
        "SCL_mean": signals["EDA_Tonic"].mean(),
        "SCL_std": signals["EDA_Tonic"].std(),
        "SCR_peaks_count": int(peaks.sum()),
        "SCR_peaks_per_min": peaks.sum() / minutes,
        "SCR_amplitude_mean": signals.loc[peaks, "SCR_Amplitude"].mean(),
        "EDA_nan_pct": 100.0 * n_nan / len(x),
    }


def temp_features(
    df: pd.DataFrame, column: str = "temperature", min_points: int = 10, trim_start_sec: float = 120.0
) -> pd.Series:
    """Mean and linear slope [C/min] of one cleaned temperature recording after ``trim_start_sec``."""
    t_sec = time_seconds(df).to_numpy(dtype=float)
    y = df[column].to_numpy(dtype=float)
    ok = np.isfinite(y) & np.isfinite(t_sec) & (t_sec >= t_sec[0] + trim_start_sec)
    if ok.sum() < min_points:
        return pd.Series({"temp_mean": np.nan, "temp_slope": np.nan, "temp_n": int(ok.sum())})
    return pd.Series(
        {
            "temp_mean": float(y[ok].mean()),
            "temp_slope": float(np.polyfit(t_sec[ok] / 60.0, y[ok], 1)[0]),
            "temp_n": int(ok.sum()),
        }
    )


# --------------------------------------------------------------------------- #
# Window features of one participant, per modality
# --------------------------------------------------------------------------- #
def _summary(win: pd.DataFrame, cols: list[str], min_windows: int, prefix: str) -> dict[str, float]:
    """Median of every column over usable windows; NaN when fewer than min_windows are usable."""
    use = win[win["usable"]] if len(win) else win
    out: dict[str, float] = {f"{prefix}_n_windows": len(use)}
    for c in cols:
        out[c] = float(use[c].median()) if len(use) >= min_windows else np.nan
    return out


def eeg_window_features(eeg: pd.DataFrame, fc: FeatureConfig) -> pd.DataFrame:
    """EEG features per window. Valid second = Attention and Meditation > 0 and updating."""
    t = eeg["time"].to_numpy(float) - float(eeg["time"].min())
    valid = esense_valid(eeg, fc["quality"]["esense_stale_s"])
    groups = {b: eeg[cols].to_numpy(float).sum(axis=1) for b, cols in EEG_BAND_GROUPS.items()}
    total = sum(groups.values())
    no_delta = sum(groups[b] for b in NON_DELTA)
    att, med = (eeg[c].to_numpy(float) for c in EEG_MARKERS)
    rows = []
    for s, e in make_windows(t.max() + 1, fc["trim_start_s"], fc["window_s"]):
        m = (t >= s) & (t < e) & valid & (no_delta > 0)
        row = {"start_s": s, "end_s": e, "valid_frac": m.sum() / (e - s)}
        row["usable"] = row["valid_frac"] >= fc["eeg_min_valid_frac"]
        if m.any():
            row["eeg_rel_delta"] = float(np.median(groups["delta"][m] / total[m]))
            for b in NON_DELTA:
                row[f"eeg_rel_{b}"] = float(np.median(groups[b][m] / no_delta[m]))
            row["eeg_theta_beta"] = float(np.median(groups["theta"][m]) / np.median(groups["beta"][m]))
            row["eeg_alpha_beta"] = float(np.median(groups["alpha"][m]) / np.median(groups["beta"][m]))
            row["eeg_attention"], row["eeg_meditation"] = float(np.mean(att[m])), float(np.mean(med[m]))
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=["start_s", "end_s", "valid_frac", "usable", *EEG_FEATURES])


def bvp_window_features(bvp: pd.DataFrame, motion: np.ndarray, fc: FeatureConfig) -> pd.DataFrame:
    """HR, HRV and pulse amplitude per window. Usable = IBI coverage OK and little movement."""
    fs = bvp.attrs["fs"]
    filtered, peaks = bvp_filter_and_peaks(bvp["bvp"].to_numpy(float), fs, edge_sec=fc["bvp_edge_s"])
    amps = pulse_amplitudes(filtered, peaks)  # amplitude of the beat ending at peaks[1:]
    rows = []
    for s, e in make_windows(len(bvp) / fs, fc["trim_start_s"], fc["window_s"]):
        r = hr_from_peaks(peaks, fs, s, e, **fc["hr"])
        in_win = (peaks[1:] >= s * fs) & (peaks[1:] < e * fs)
        row = {
            "start_s": s,
            "end_s": e,
            "coverage": r["coverage"],
            "bad_frac": bad_fraction(motion, s, e),
            "hr_mean": r["hr_mean"],
            **hrv_from_ibi(r["ibi"], r["hrv_valid"]),
            "bvp_amplitude": float(np.median(amps[in_win])) if in_win.any() else np.nan,
        }
        row["usable"] = bool(r["segment_ok"] and row["bad_frac"] <= fc["max_bad_frac"])
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=["start_s", "end_s", "coverage", "bad_frac", "usable", *BVP_FEATURES])


def eda_window_features(eda: pd.DataFrame, bad: np.ndarray, fc: FeatureConfig) -> tuple[pd.DataFrame, dict[str, float]]:
    """SCL per window; SCR rate and amplitude pooled over usable windows. Returns (windows, summary)."""
    fs = eda.attrs["fs"]
    clean = eda_filter(eda, "eda", sigma_sec=fc["eda_sigma_s"], fs=fs)
    sig = eda_feature_extraction(clean, fs, min_amplitude=fc["eda_scr_min_amplitude"])["signals"]
    t = np.arange(len(sig)) / fs
    is_peak = sig["SCR_Valid"].to_numpy() == 1
    rows = []
    for s, e in make_windows(len(sig) / fs, fc["trim_start_s"], fc["window_s"]):
        m = (t >= s) & (t < e)
        rows.append(
            {
                "start_s": s,
                "end_s": e,
                "bad_frac": bad_fraction(bad, s, e),
                "eda_scl": float(sig.loc[m, "EDA_Tonic"].mean()),
                "scr_count": int(is_peak[m].sum()),
            }
        )
    win = pd.DataFrame(rows)
    win["usable"] = win["bad_frac"] <= fc["max_bad_frac"]
    use = win[win["usable"]]
    summary = {"eda_n_windows": len(use), "eda_scl": np.nan, "eda_scr_per_min": np.nan, "eda_scr_amplitude": np.nan}
    if len(use) >= fc["min_windows"]:
        in_use = np.zeros(len(t), bool)
        for s, e in zip(use["start_s"], use["end_s"]):
            in_use |= (t >= s) & (t < e)
        amps = sig.loc[is_peak & in_use, "SCR_Amplitude"]
        summary.update(
            eda_scl=float(use["eda_scl"].median()),
            eda_scr_per_min=float(use["scr_count"].sum() / (len(use) * fc["window_s"] / 60.0)),
            eda_scr_amplitude=float(amps.median()) if len(amps) else np.nan,
        )
    win["eda_scr_per_min"] = win["scr_count"] / (fc["window_s"] / 60.0)
    return win, summary


# --------------------------------------------------------------------------- #
# One participant, whole sample
# --------------------------------------------------------------------------- #
def _eeg_subject_features(subject_id: str, fc: FeatureConfig) -> tuple[dict[str, float], pd.DataFrame]:
    """EEG features of one participant (medians over usable windows) and the EEG window table."""
    w = eeg_window_features(dl.load_eeg_raw(subject_id), fc)
    return _summary(w, EEG_FEATURES, fc["min_windows"], "eeg"), w.assign(modality="eeg")


def _watch_subject_features(subject_id: str, fc: FeatureConfig) -> tuple[dict[str, Any], list[pd.DataFrame]]:
    """BVP, EDA, temperature and movement features of one participant and the BVP / EDA window tables."""
    q = fc["quality"]
    feats: dict[str, Any] = {}
    windows = []
    s = dl.load_watch_raw(subject_id)
    n_sec, motion, no_contact = watch_quality_seconds(s, q)

    w = bvp_window_features(s["BVP"], motion, fc)
    feats.update(_summary(w, BVP_FEATURES, fc["min_windows"], "bvp"))
    windows.append(w.assign(modality="bvp"))

    w, summary = eda_window_features(s["EDA"], motion | no_contact, fc)
    feats.update(summary)
    windows.append(w.assign(modality="eda"))

    temp_lo, temp_hi = fc["temp_range_c"]
    temp = temp_filter(
        s["TEMP"],
        "temperature",
        temp_lo,
        temp_hi,
        sigma_sec=fc["temp_sigma_s"],
        fs=s["TEMP"].attrs["fs"],
        max_jump_per_s=fc["temp_max_jump_per_s"],
    )
    feats.update(temp_features(temp, "temperature", trim_start_sec=fc["trim_start_s"]).to_dict())

    start = int(fc["trim_start_s"])
    feats["acc_motion_pct"] = float(100 * motion[start:].mean()) if n_sec > start else np.nan
    return feats, windows


def subject_features(
    subject_id: str, fc: FeatureConfig | None = None, eeg: bool = True, watch: bool = True
) -> tuple[dict[str, Any], pd.DataFrame]:
    """All features of one participant and the long window table (one row per modality and window)."""
    fc = fc or feature_config()
    feats: dict[str, Any] = {SUBJECT_COL: subject_id}
    windows = []

    if eeg:
        eeg_feats, eeg_windows = _eeg_subject_features(subject_id, fc)
        feats.update(eeg_feats)
        windows.append(eeg_windows)

    if watch:
        watch_feats, watch_windows = _watch_subject_features(subject_id, fc)
        feats.update(watch_feats)
        windows.extend(watch_windows)

    win = pd.concat(windows, ignore_index=True) if windows else pd.DataFrame()
    return feats, win.assign(**{SUBJECT_COL: subject_id})


def analysis_subjects(path: Path = SUBJECTS_FILE) -> pd.DataFrame:
    """Analysis sample of the audit with the modalities each participant is kept in."""
    s = pd.read_csv(path)
    s = s[~s["exclude"] & (s["has_eeg"] | s["has_watch"])]
    return s[[SUBJECT_COL, "pain_type", "exclude_eeg", "exclude_watch"]].reset_index(drop=True)


def feature_table(
    subjects: Iterable[str] | None = None, fc: FeatureConfig | None = None, verbose: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features of the analysis sample: (one row per participant, long window table).

    EEG features are computed only for participants kept in EEG analyses, watch features only
    for those kept in watch analyses (audit); the rest stay NaN. A failure for one participant
    is reported and leaves NaN, it does not stop the run.
    """
    fc = fc or feature_config()
    sample = analysis_subjects()
    if subjects is not None:
        sample = sample[sample[SUBJECT_COL].isin(list(subjects))]
    rows, windows = [], []
    for i, r in enumerate(sample.itertuples(), 1):
        try:
            feats, win = subject_features(r.subject_id, fc, eeg=not r.exclude_eeg, watch=not r.exclude_watch)
        except Exception as e:  # noqa: BLE001 - reported, the run continues
            warnings.warn(f"{r.subject_id}: feature extraction failed ({type(e).__name__}: {e})", stacklevel=2)
            feats, win = {SUBJECT_COL: r.subject_id}, pd.DataFrame()
        rows.append({"pain_type": r.pain_type, **feats})
        windows.append(win)
        if verbose:
            print(f"\r{i}/{len(sample)} {r.subject_id}", end="", flush=True)
    if verbose:
        print()
    features = pd.DataFrame(rows)
    order = [SUBJECT_COL, "pain_type", *ALL_FEATURES, "eeg_n_windows", "bvp_n_windows", "eda_n_windows", "temp_n"]
    features = features.reindex(columns=order + [c for c in features.columns if c not in order])
    return features, pd.concat(windows, ignore_index=True)


def save_features(features: pd.DataFrame, windows: pd.DataFrame) -> None:
    """Writes the participant table to ``results/features.csv`` and the window table to
    ``results/feature_windows.csv``.
    """
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(FEATURES_FILE, index=False, encoding="utf-8-sig")
    windows.to_csv(WINDOWS_FILE, index=False, encoding="utf-8-sig")


def load_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features, windows) saved by save_features."""
    return pd.read_csv(FEATURES_FILE), pd.read_csv(WINDOWS_FILE)


if __name__ == "__main__":
    f, w = feature_table()
    save_features(f, w)
    print(f"Saved {len(f)} participants to {FEATURES_FILE} and {len(w)} windows to {WINDOWS_FILE}")
