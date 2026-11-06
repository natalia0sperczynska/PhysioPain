"""Analysis windows and per-second quality masks (step 3 of the analysis plan).

Every feature is computed in non-overlapping windows of ``features.window_s`` seconds,
starting ``features.trim_start_s`` seconds after the start of the recording (sensor
settling). A window is *usable* when the share of bad seconds in it is at most
``features.max_bad_frac``. A subject's feature value is the median over usable windows.

Bad seconds are defined on a 1-second grid with the same thresholds as the data audit
(``config_signals.yaml``, section ``quality``), so the audit and the features agree::

    motion        SD of the acceleration magnitude in the second > motion_std_g
    no EDA contact   any EDA sample in the second < eda_floor_us

This module has no heavy dependencies; it is used by both ``audit`` and ``signals``.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from utilis.config_types import QualityConfig


def per_second(x: np.ndarray, fs: float, n_sec: int) -> np.ndarray:
    """Cuts a signal into 1-s blocks: array of shape (n_sec, fs)."""
    fs = int(round(fs))  # noqa: RUF046 - round() of a numpy float returns a numpy float
    return np.asarray(x)[: n_sec * fs].reshape(n_sec, fs)


def motion_seconds(acc: pd.DataFrame, n_sec: int, counts_per_g: float, threshold_g: float) -> np.ndarray:
    r"""True for every second with movement (E4 ACC stored in 1/counts_per_g g).

    For every sample the acceleration magnitude in g is computed, and a second :math:`s` is marked
    as movement when the standard deviation of its samples exceeds ``threshold_g``:

    .. math::

        |a|_i = \frac{\sqrt{x_i^2 + y_i^2 + z_i^2}}{\text{counts\_per\_g}}, \qquad
        \text{motion}(s) = \operatorname{SD}\big(|a|_i : i \in s\big) > \text{threshold\_g}

    At rest :math:`|a| \approx 1` g (gravity) whatever the wrist orientation, so only changes of the
    acceleration within the second count. See :ref:`f-motion`.
    """
    g = np.linalg.norm(acc[["x", "y", "z"]].to_numpy(float), axis=1) / counts_per_g
    return per_second(g, acc.attrs["fs"], n_sec).std(axis=1) > threshold_g


def below_seconds(signal: pd.Series, fs: float, n_sec: int, floor: float) -> np.ndarray:
    """True for every second with any sample below ``floor`` (e.g. EDA without skin contact)."""
    return cast(np.ndarray, per_second(signal.to_numpy(float) < floor, fs, n_sec).any(axis=1))


def watch_quality_seconds(sensors: dict[str, pd.DataFrame], q: QualityConfig) -> tuple[int, np.ndarray, np.ndarray]:
    """Per-second quality masks of one E4 recording, shared by the audit and the features.

    Returns ``(n_sec, motion, no_contact)``: ``n_sec`` = whole seconds covered by every sensor (the
    shortest sensor), ``motion`` = :func:`motion_seconds` of ACC, ``no_contact`` = EDA below
    ``eda_floor_us`` (:func:`below_seconds`); both masks have ``n_sec`` entries.
    """
    n_sec = int(min(len(df) / df.attrs["fs"] for df in sensors.values()))
    motion = motion_seconds(sensors["ACC"], n_sec, q["acc_counts_per_g"], q["motion_std_g"])
    no_contact = below_seconds(sensors["EDA"]["eda"], sensors["EDA"].attrs["fs"], n_sec, q["eda_floor_us"])
    return n_sec, motion, no_contact


def make_windows(duration_s: float, trim_start_s: float, window_s: float) -> list[tuple[float, float]]:
    """Non-overlapping windows [start, end) in seconds from trim_start_s; an incomplete last window is dropped."""
    starts = np.arange(trim_start_s, duration_s - window_s + 1e-9, window_s)
    return [(float(s), float(s + window_s)) for s in starts]


def bad_fraction(bad_seconds: np.ndarray, start: float, end: float) -> float:
    """Share of bad seconds in [start, end); seconds beyond the mask count as bad."""
    seg = bad_seconds[int(start) : int(end)]
    missing = int(end) - int(start) - len(seg)
    return float((seg.sum() + missing) / (int(end) - int(start)))
