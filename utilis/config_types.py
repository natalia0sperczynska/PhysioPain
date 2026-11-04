"""Static types of the configuration sections (``config/config_signals.yaml``).

These are :class:`typing.TypedDict` definitions only: at runtime the loaders still return the
plain dictionaries parsed from YAML, so code (and notebooks) index them as before, while mypy
checks the key names and value types. The meaning of every value is documented in the YAML file.
"""

from __future__ import annotations

from typing import TypedDict


class QualityConfig(TypedDict):
    """Section ``quality``: thresholds of the data audit (step 1), also used by the features."""

    acc_counts_per_g: float
    motion_std_g: float
    eda_floor_us: float
    temp_range_c: list[float]
    esense_stale_s: float
    min_clean_min: float
    min_duration_min: float
    max_duration_diff_min: float
    max_time_jitter_s: float


class ChecksConfig(TypedDict):
    """Section ``checks``: parameters of the per-recording and copy checks."""

    frozen_run_s: float
    duplicate_rows_pct: float
    copy_window: int
    copy_min_shared: int
    copy_min_coverage: float
    copy_error_coverage: float
    near_copy_r: float


class ExclusionRules(TypedDict):
    """Section ``exclusions``: exclusion thresholds and manual decisions (subject -> reason)."""

    eeg_max_missing_pct: float
    manual: dict[str, str] | None


class HrConfig(TypedDict):
    """Section ``features.hr``: inter-beat interval validation (keyword arguments of ``hr_from_peaks``)."""

    ibi_min: float
    ibi_max: float
    rel_tol: float
    min_coverage: float
    succ_tol: float


class FeatureConfig(TypedDict):
    """Section ``features`` plus the ``quality`` section it relies on (see ``feature_config()``)."""

    trim_start_s: float
    window_s: float
    max_bad_frac: float
    min_windows: int
    eeg_min_valid_frac: float
    hr: HrConfig
    bvp_edge_s: float
    eda_sigma_s: float
    eda_scr_min_amplitude: float
    temp_range_c: list[float]
    temp_sigma_s: float
    temp_max_jump_per_s: float
    quality: QualityConfig
