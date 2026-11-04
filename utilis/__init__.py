"""utilis package for PhysioPain.

Re-exports the most commonly used symbols from :mod:`utilis.definitions` and
:mod:`utilis.dataset_loader` so notebooks can do ``from utilis import *``.
"""

from utilis.dataset_loader import (
    # helpers
    add_time_columns,
    # paths and file inventory
    get_dataset_path,
    get_info,
    list_files,
    load_analysis_config,
    # EEG (raw, 1 Hz)
    load_eeg_raw,
    load_eeg_raw_all,
    load_eeg_raw_group,
    # configs
    load_signals_config,
    # survey
    load_survey,
    load_survey_config,
    # watch (raw Empatica E4, native sampling rates)
    load_watch_raw,
    load_watch_raw_all,
    load_watch_raw_group,
    primary_pain,
)
from utilis.definitions import (
    ALL_ORDER,
    BASE_DATASET_DIR,
    EEG_BANDS,
    EEG_HZ,
    EEG_MARKERS,
    NO_PAIN,
    ON_DISK,
    PAIN_ORDER,
    PROJECT_ROOT,
    WATCH_CHANNELS,
    WATCH_SENSORS,
    DataType,
    PainType,
    extra_markers,
    numeric_cols,
    signals,
    watch_signals,
)

__all__ = [
    # definitions
    "ALL_ORDER",
    "BASE_DATASET_DIR",
    "EEG_BANDS",
    "EEG_HZ",
    "EEG_MARKERS",
    "NO_PAIN",
    "ON_DISK",
    "PAIN_ORDER",
    "PROJECT_ROOT",
    "WATCH_CHANNELS",
    "WATCH_SENSORS",
    "DataType",
    "PainType",
    "add_time_columns",
    "extra_markers",
    # dataset_loader
    "get_dataset_path",
    "get_info",
    "list_files",
    "load_analysis_config",
    "load_eeg_raw",
    "load_eeg_raw_all",
    "load_eeg_raw_group",
    "load_signals_config",
    "load_survey",
    "load_survey_config",
    "load_watch_raw",
    "load_watch_raw_all",
    "load_watch_raw_group",
    "numeric_cols",
    "primary_pain",
    "signals",
    "watch_signals",
]
