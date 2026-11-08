"""Checks inside one recording and its coverage (minutes of usable signal).

``check_eeg`` and ``check_watch`` write problems to ``Findings`` and return a dict
of coverage measures that goes into the master table.

EEG (1 Hz): a missing measurement is a missing ROW, not a NaN, so gaps are computed
from the ``time`` column. The files have no POOR_SIGNAL value, so contact quality is
approximated with eSense: per the NeuroSky protocol, 0 means no reliable value, and
eSense is not updated while the signal is poor, so a long-repeated pair is invalid too.

Watch (E4, native sampling rates): on a 1-s grid we flag movement (ACC), lost EDA
electrode contact and watch off the wrist (temperature); the rest is clean signal.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Protocol

import numpy as np
import pandas as pd

from audit.findings import Findings, Severity
from audit.survey import normalize_id
from signals.windows import per_second, watch_quality_seconds
from utilis.config_types import ChecksConfig, QualityConfig
from utilis.definitions import (
    EEG_BAND_MAX,
    EEG_BANDS,
    EEG_HZ,
    EEG_MARKERS,
    WATCH_SENSORS,
    PainType,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def run_lengths(x: np.ndarray) -> np.ndarray:
    """For every sample: length of the run of identical consecutive values it belongs to."""
    x = np.asarray(x, dtype=float)
    new_run = np.r_[True, ~(x[1:] == x[:-1])]  # NaN != NaN, so NaN breaks a run
    run_id = np.cumsum(new_run)
    return np.bincount(run_id)[run_id]


def gap_lengths(missing: np.ndarray) -> np.ndarray:
    """Lengths of consecutive runs of True."""
    edges = np.diff(np.r_[0, missing.astype(int), 0])
    return np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)


def check_columns(
    df: pd.DataFrame,
    cols: list[str],
    hz: float,
    sid: str,
    mod: str,
    F: Findings,
    frozen_run_s: float,
    ranges: Mapping[str, tuple[float, float, Severity]],
    slow: frozenset[str] = frozenset(),
) -> None:
    """Checks of every column on its own and of column pairs.

    ranges: column -> (min, max, severity); values outside get that severity
    (ERROR for technically impossible values, WARN for physiologically unusual ones).
    slow: slowly changing / quantised columns, for which a stuck run is only INFO.
    """

    def add(sev: str, check: str, col: str, detail: str) -> None:
        F.add(sev, check, sid, modality=mod, columns=col, detail=detail)

    usable = []
    for c in cols:
        x = df[c].to_numpy(float)
        vals = x[~np.isnan(x)]
        if len(vals) == 0:
            add(Severity.ERROR, "ALL_NAN_COLUMN", c, "the whole column is empty")
            continue
        if np.unique(vals).size == 1:
            add(Severity.WARN, "CONSTANT_COLUMN", c, f"constant value {vals[0]:g}")
            continue
        usable.append(c)
        nan_pct = 100 * (1 - len(vals) / len(x))
        if nan_pct > 20:
            add(Severity.WARN, "MANY_NAN", c, f"{nan_pct:.0f}% missing values")
        if c in ranges:
            lo, hi, sev = ranges[c]
            bad = (vals < lo) | (vals > hi)
            if bad.any():
                add(
                    sev,
                    "OUT_OF_RANGE",
                    c,
                    f"{bad.sum()} samples ({100 * bad.mean():.1f}%) outside [{lo}, {hi}], "
                    f"data range [{vals.min():g}, {vals.max():g}]",
                )
        runs = run_lengths(x)
        longest = int(runs.max())
        if longest >= frozen_run_s * hz:
            start = int(np.argmax(runs == longest))
            add(
                Severity.INFO if c in slow else Severity.WARN,
                "FROZEN_RUN",
                c,
                f"{longest / hz:.0f} s of the same value {x[start]:g} from {start / hz:.0f} s",
            )

    for i, a in enumerate(usable):
        for b in usable[i + 1 :]:
            if np.array_equal(df[a].to_numpy(float), df[b].to_numpy(float), equal_nan=True):
                add(Severity.ERROR, "IDENTICAL_COLUMNS", f"{a} = {b}", "two columns hold the same values")


# --------------------------------------------------------------------------- #
# EEG
# --------------------------------------------------------------------------- #
def esense_valid(df: pd.DataFrame, stale_s: float) -> np.ndarray:
    """Seconds with reliable eSense: both values > 0 and the pair not repeated >= stale_s times in a row."""
    a, m = (df[c].to_numpy(float) for c in EEG_MARKERS)
    positive = (a > 0) & (m > 0)  # NaN > 0 is False
    pair = np.where(positive, a * 1000 + m, np.nan)
    stale = run_lengths(pair) >= stale_s if stale_s else np.zeros(len(df), bool)
    return positive & ~stale


class _AddFinding(Protocol):
    """``add(severity, check, detail, column)`` bound to one participant and modality."""

    def __call__(self, sev: str, check: str, detail: str, col: str = "") -> None: ...


def _check_eeg_file_labels(df: pd.DataFrame, sid: str, category: str | None, add: _AddFinding) -> None:
    """ID and pain label written inside the file vs file name and category folder."""
    ids = {normalize_id(v) for v in df["id"].dropna().unique()} if "id" in df else set()
    if ids != {sid}:
        add(Severity.ERROR, "ID_IN_FILE", f"id column = {sorted(map(str, ids))}, file name = {sid}", "id")
    if isinstance(category, str) and "pain_type_file" in df:
        labels = set(df["pain_type_file"].dropna().unique())
        try:
            parsed = {PainType.parse(v).value for v in labels}
        except ValueError:
            parsed = labels
        if parsed != {category}:
            add(Severity.ERROR, "LABEL_IN_FILE", f"label in file {sorted(labels)}, folder {category}", "pain_type")


def _check_eeg_time_axis(
    df: pd.DataFrame, q: QualityConfig, add: _AddFinding
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """``obs`` sequence, time going back, repeated timestamps, gaps and duration.

    Returns (recorded whole seconds, expected seconds first..last, gap lengths, duration [min]).
    """
    n = len(df)
    if "obs" in df and not np.array_equal(df["obs"].to_numpy(), np.arange(1, n + 1)):
        add(Severity.WARN, "OBS_NOT_SEQUENTIAL", "the obs column is not the sequence 1..n", "obs")
    t = df["time"].to_numpy(float)
    dt = np.diff(t)
    back = -dt[dt < 0]
    if len(back):
        where = ", ".join(f"row {i + 1} ({-dt[i]:.1f} s)" for i in np.flatnonzero(dt < 0)[:5])
        if back.max() < q["max_time_jitter_s"]:
            add(
                Severity.INFO,
                "TIME_JITTER",
                f"time goes back by < {q['max_time_jitter_s']} s {len(back)} time(s): {where}",
                "time",
            )
        else:
            add(
                Severity.ERROR,
                "NON_MONOTONIC_TIME",
                f"time goes back {len(back)} time(s), up to {back.max():.1f} s: {where}",
                "time",
            )
    dup = np.flatnonzero(dt == 0)
    if len(dup):
        only_last = len(dup) == 1 and dup[0] == n - 2
        add(
            Severity.INFO if only_last else Severity.WARN,
            "DUPLICATE_TIMESTAMPS",
            "the last two rows share a timestamp (known artefact)"
            if only_last
            else f"{len(dup)} repeated timestamps, first at {t[dup[0]]:g} s",
            "time",
        )

    seconds = np.unique(np.round(t[~np.isnan(t)]).astype(int))
    expected = np.arange(seconds[0], seconds[-1] + 1)
    gaps = gap_lengths(~np.isin(expected, seconds))
    if len(gaps):
        add(Severity.INFO, "TIME_GAPS", f"{len(gaps)} gaps, {gaps.sum()} s in total, longest {gaps.max()} s", "time")
    duration_min = len(expected) / 60
    if duration_min < q["min_duration_min"]:
        add(Severity.WARN, "SHORT_RECORDING", f"{duration_min:.1f} min")
    return seconds, expected, gaps, duration_min


def _check_eeg_values(df: pd.DataFrame, sid: str, F: Findings, chk: ChecksConfig, add: _AddFinding) -> None:
    """Value ranges, frozen runs and identical columns of the bands and eSense; totPwr; duplicated rows."""
    ranges = dict.fromkeys(EEG_BANDS, (0, EEG_BAND_MAX, Severity.ERROR)) | dict.fromkeys(
        EEG_MARKERS, (0, 100, Severity.ERROR)
    )
    check_columns(df, EEG_BANDS + EEG_MARKERS, EEG_HZ, sid, "eeg", F, chk["frozen_run_s"], ranges)
    if "totPwr" in df:
        wrong = (df[EEG_BANDS].sum(axis=1) != df["totPwr"]).sum()
        if wrong:
            add(Severity.WARN, "TOTPWR_MISMATCH", f"{wrong} rows: totPwr differs from the sum of the 8 bands", "totPwr")
    dup_rows = df.duplicated(subset=EEG_BANDS).mean() * 100
    if dup_rows >= chk["duplicate_rows_pct"]:
        add(Severity.WARN, "DUPLICATE_ROWS", f"{dup_rows:.1f}% of rows repeat an earlier row (all bands)", "bands")


def check_eeg(
    df: pd.DataFrame, sid: str, category: str | None, F: Findings, q: QualityConfig, chk: ChecksConfig
) -> dict[str, float]:
    """Checks one NeuroSky recording and returns its coverage measures.

    Checks: id and pain label inside the file vs file name and folder; ``obs`` sequence; time going
    back (jitter < ``max_time_jitter_s`` = INFO, larger = ERROR); repeated timestamps; gaps (missing
    seconds); duration; band powers in [0, 16 777 215] and eSense in [0, 100]; frozen runs; identical
    columns; ``totPwr`` = sum of the 8 bands; duplicated rows.

    Returns
    -------
    dict
        ``eeg_duration_min``, ``eeg_missing_pct`` (missing seconds), ``eeg_n_gaps``, ``eeg_max_gap_s``,
        ``eeg_esense_valid_pct`` and ``eeg_clean_min`` (seconds with valid eSense, see :func:`esense_valid`).
    """

    def add(sev: str, check: str, detail: str, col: str = "") -> None:
        F.add(sev, check, sid, modality="eeg", columns=col, detail=detail)

    _check_eeg_file_labels(df, sid, category, add)
    seconds, expected, gaps, duration_min = _check_eeg_time_axis(df, q, add)
    _check_eeg_values(df, sid, F, chk, add)

    valid = esense_valid(df, q["esense_stale_s"])
    return {
        "eeg_duration_min": duration_min,
        "eeg_missing_pct": 100 * (1 - len(seconds) / len(expected)),
        "eeg_n_gaps": len(gaps),
        "eeg_max_gap_s": int(gaps.max()) if len(gaps) else 0,
        "eeg_esense_valid_pct": 100 * valid.mean(),
        "eeg_clean_min": valid.sum() / 60,  # 1 row = 1 s
    }


# --------------------------------------------------------------------------- #
# Watch
# --------------------------------------------------------------------------- #
def _check_sensor_headers(
    sensors: dict[str, pd.DataFrame], q: QualityConfig, add: _AddFinding
) -> tuple[int, np.ndarray, np.ndarray]:
    """Sampling rates, start times and durations of the sensors, recording length.

    Returns :func:`signals.windows.watch_quality_seconds` (n_sec, motion, no_contact).
    """
    for name, df in sensors.items():
        if df.attrs["fs"] != WATCH_SENSORS[name]["hz"]:
            add(
                Severity.ERROR,
                "WRONG_SAMPLING_RATE",
                f"{df.attrs['fs']:g} Hz, expected {WATCH_SENSORS[name]['hz']:g}",
                name,
            )
    starts = {name: df.attrs["start_time"] for name, df in sensors.items()}
    if max(starts.values()) - min(starts.values()) > 1:
        add(Severity.WARN, "SENSOR_START_MISMATCH", ", ".join(f"{k}={v:.0f}" for k, v in starts.items()))
    durations = {name: len(df) / df.attrs["fs"] for name, df in sensors.items()}
    if max(durations.values()) - min(durations.values()) > 2:
        add(Severity.WARN, "SENSOR_DURATION_MISMATCH", ", ".join(f"{k}={v:.0f} s" for k, v in durations.items()))
    n_sec, motion, no_contact = watch_quality_seconds(sensors, q)  # n_sec = shortest sensor, whole seconds
    if n_sec / 60 < q["min_duration_min"]:
        add(Severity.WARN, "SHORT_RECORDING", f"{n_sec / 60:.1f} min")
    return n_sec, motion, no_contact


def _check_sensor_values(
    sensors: dict[str, pd.DataFrame], sid: str, F: Findings, chk: ChecksConfig, temp_range: tuple[float, float]
) -> None:
    """Value ranges, frozen runs and identical columns of every sensor.

    ACC: +-2 g = -128..127 in units of 1/64 g; negative EDA is impossible; temperature outside
    ``temp_range`` is only unusual (WARN).
    """
    lo, hi = temp_range
    ranges = {
        "x": (-128, 127, Severity.ERROR),
        "y": (-128, 127, Severity.ERROR),
        "z": (-128, 127, Severity.ERROR),
        "eda": (0, 100, Severity.ERROR),
        "temperature": (lo, hi, Severity.WARN),
    }
    for name, df in sensors.items():
        check_columns(
            df,
            WATCH_SENSORS[name]["columns"],
            df.attrs["fs"],
            sid,
            "watch",
            F,
            chk["frozen_run_s"],
            ranges,
            slow=frozenset({"x", "y", "z", "temperature"}),
        )


def check_watch(
    sensors: dict[str, pd.DataFrame], sid: str, F: Findings, q: QualityConfig, chk: ChecksConfig
) -> dict[str, float | str]:
    """Checks one Empatica E4 recording (ACC, BVP, EDA, TEMP) and returns its coverage measures.

    Checks: sampling rates from the headers, equal start times and durations of the sensors, value
    ranges (ACC -128..127 = +-2 g, EDA 0-100 uS, temperature range from the config), frozen runs and
    identical columns. On a 1-s grid it marks movement (:func:`signals.windows.motion_seconds`), lost
    EDA contact (EDA < ``eda_floor_us``) and watch off the wrist (temperature outside the range).

    Returns
    -------
    dict
        ``watch_duration_min``, ``watch_motion_pct``, ``watch_eda_no_contact_pct``, ``watch_off_wrist_pct``,
        ``watch_clean_min`` (seconds with none of the three problems), ``session_start_unix`` and
        ``session_start_utc`` (from the BVP header).
    """

    def add(sev: str, check: str, detail: str, col: str = "") -> None:
        F.add(sev, check, sid, modality="watch", columns=col, detail=detail)

    n_sec, motion, no_contact = _check_sensor_headers(sensors, q, add)
    lo, hi = q["temp_range_c"]
    _check_sensor_values(sensors, sid, F, chk, (lo, hi))

    # coverage on a 1-s grid
    temp = sensors["TEMP"]["temperature"].to_numpy(float)
    off_wrist = per_second((temp < lo) | (temp > hi), sensors["TEMP"].attrs["fs"], n_sec).any(axis=1)
    clean = ~(motion | no_contact | off_wrist)

    start = sensors["BVP"].attrs["start_time"]
    return {
        "watch_duration_min": n_sec / 60,
        "watch_motion_pct": 100 * motion.mean(),
        "watch_eda_no_contact_pct": 100 * no_contact.mean(),
        "watch_off_wrist_pct": 100 * off_wrist.mean(),
        "watch_clean_min": clean.sum() / 60,
        "session_start_unix": start,
        "session_start_utc": datetime.fromtimestamp(start, UTC).strftime("%Y-%m-%d %H:%M"),
    }
