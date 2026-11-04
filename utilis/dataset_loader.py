"""Loading of RAW PhysioPain data: EEG (CSV), Empatica E4 (ZIP) and survey (XLSX).

Layout on disk (``BASE_DATASET_DIR``)::

    EEG DATA/RAW EEG DATA (1Hz)/Categorical/<kategoria>/Sxxx.csv  + All/Sxxx.csv
    WATCH DATA/RAW WATCH DATA/Categorical/<kategoria>/Sxxx.zip    + All/Sxxx.zip
    SURVEY_DATA/survey_answers_<en|tr>.xlsx

A participant's category = their folder in ``Categorical/``. ``All/`` holds the same
recordings without categories; it is read only when a participant is in no category.

Public functions::

    load_eeg_raw(subject_id | pain, ...)            -> DataFrame
    load_watch_raw(subject_id | pain, ..., signal)  -> DataFrame | dict[sensor, DataFrame]
    load_eeg_raw_group / load_eeg_raw_all, load_watch_raw_group / load_watch_raw_all
    list_files(data_type)                           -> inventory of files on disk
    primary_pain(subject_id)                        -> participant's category
    load_survey(language), load_signals_config(), load_survey_config()
    add_time_columns(df, ...), get_info(df)
"""

from __future__ import annotations

import warnings
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import yaml

from utilis.definitions import (
    BASE_DATASET_DIR,
    CONFIG_DIR,
    EEG_BANDS,
    EEG_MARKERS,
    EEG_RAW_DIR,
    ON_DISK,
    PROJECT_ROOT,
    WATCH_RAW_DIR,
    WATCH_SENSORS,
    DataType,
    PainType,
)

PainArg = PainType | str | Iterable[PainType | str] | None
SignalDict = dict[str, pd.DataFrame]
#: Pain categories after parsing a :data:`PainArg` (one, several, or all participants).
PainSelection = PainType | list[PainType] | None

_SIGNAL_ALIASES = {
    "ACC": "ACC",
    "ACCELEROMETER": "ACC",
    "BVP": "BVP",
    "PPG": "BVP",
    "EDA": "EDA",
    "GSR": "EDA",
    "TEMP": "TEMP",
    "TEMPERATURE": "TEMP",
}
_EEG_NUMERIC = ["obs", "time", *EEG_BANDS, *EEG_MARKERS, "totPwr"]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def _resolve_config(name: str, path: str | Path | None) -> Path:
    """Config path: default file, an absolute path, or a path relative to the project root or config/.

    Relative paths such as 'config/config_survey.yaml' therefore work from any folder (e.g. notebooks/).
    """
    if path is None:
        return CONFIG_DIR / name
    p = Path(path)
    for candidate in (p, PROJECT_ROOT / p, CONFIG_DIR / p, CONFIG_DIR / p.name):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Config file not found: {path} (looked in the current folder, {PROJECT_ROOT}, {CONFIG_DIR})"
    )


def _read_yaml(name: str, path: str | Path | None) -> dict[str, Any]:
    with _resolve_config(name, path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_signals_config(path: str | Path | None = None) -> dict[str, Any]:
    """config/config_signals.yaml (quality thresholds, check parameters)."""
    return _read_yaml("config_signals.yaml", path)


def load_survey_config(path: str | Path | None = None) -> dict[str, Any]:
    """config/config_survey.yaml, with a consistency check of the McGill group mapping."""
    cfg = _read_yaml("config_survey.yaml", path)
    missing = [
        k for k in ("columns", "ppi_levels", "cleaning", "stats", "category_order", "group_info") if k not in cfg
    ]
    if missing:
        raise KeyError(f"Survey config is missing required keys: {missing}")
    n = cfg["columns"]["n_word_groups"]
    if sorted(cfg["group_info"]) != list(range(1, n + 1)):
        raise ValueError(f"group_info must define exactly groups 1..{n}")
    bad = {g: v["category"] for g, v in cfg["group_info"].items() if v["category"] not in cfg["category_order"]}
    if bad:
        raise ValueError(f"Unknown categories in group_info: {bad}")
    if cfg["stats"]["corr_method"] not in ("spearman", "pearson"):
        raise ValueError("stats.corr_method must be 'spearman' or 'pearson'")
    return cfg


def load_stats_config(path: str | Path | None = None) -> dict[str, Any]:
    """config/config_analysis.yaml (step 5: hypotheses, families, bootstrap, sensitivity analyses)."""
    return _read_yaml("config_analysis.yaml", path)


load_analysis_config = load_survey_config  # old name used in the survey notebooks


def get_dataset_path(*parts: str | Path) -> Path:
    """Path inside the dataset folder: ``BASE_DATASET_DIR / parts[0] / parts[1] / ...``."""
    return BASE_DATASET_DIR.joinpath(*map(str, parts))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def add_time_columns(
    df: pd.DataFrame, *, seconds_col: str | None = None, frequency: float | None = None, prefix: str = "Time"
) -> pd.DataFrame:
    """Adds ``{prefix}_sec`` and ``{prefix}_min``: from a time column or from row number / sampling rate."""
    out = df.copy()
    if seconds_col and seconds_col in out.columns:
        t_sec = pd.to_numeric(out[seconds_col], errors="coerce")
    elif frequency:
        t_sec = pd.Series(np.arange(len(out)) / float(frequency), index=out.index)
    else:
        return out
    out[f"{prefix}_sec"] = t_sec
    out[f"{prefix}_min"] = t_sec / 60.0
    return out


def get_info(df: pd.DataFrame) -> None:
    """Preview, schema, descriptive statistics and shape (for notebooks)."""
    from IPython.display import display

    print("Preview:")
    display(df)
    print("\nSchema:")
    df.info()
    print("\nDescriptive statistics:")
    print(df.describe())
    print("\nShape:", df.shape)


# ---------------------------------------------------------------------------
# File inventory and categories
# ---------------------------------------------------------------------------


def _root(data_type: DataType) -> tuple[Path, str]:
    return (EEG_RAW_DIR, ".csv") if data_type is DataType.EEG else (WATCH_RAW_DIR, ".zip")


def list_files(data_type: DataType) -> pd.DataFrame:
    """All raw files of one modality: one row = one file.

    Columns: ``subject_id`` (file name), ``folder`` (category label or ``"All"``),
    ``category`` (category label; ``None`` for All/), ``path``.
    """
    root, ext = _root(data_type)
    rows: list[tuple[str, str, str | None, Path]] = []
    for pt in ON_DISK:
        for f in sorted((root / "Categorical" / pt.folder).glob(f"*{ext}")):
            rows.append((f.stem, pt.value, pt.value, f))
    for f in sorted((root / "All").glob(f"*{ext}")):
        rows.append((f.stem, "All", None, f))
    return pd.DataFrame(rows, columns=["subject_id", "folder", "category", "path"])


def primary_pain(subject_id: str) -> PainType | None:
    """Participant's category: the first Categorical/ folder holding their EEG or watch file."""
    for pt in ON_DISK:
        for data_type in DataType:
            root, ext = _root(data_type)
            if (root / "Categorical" / pt.folder / f"{subject_id}{ext}").exists():
                return pt
    return None


def _single_category(subject_id: str, pain: PainSelection) -> PainType | None:
    """The category for a single-participant load: one category or none (several are ambiguous)."""
    if isinstance(pain, list):
        labels = [p.value for p in pain]
        raise ValueError(f"{subject_id}: a single participant is loaded from at most one pain category, got {labels}")
    return pain


def _find_file(data_type: DataType, subject_id: str, pain: PainType | None) -> tuple[Path, str | None]:
    """(path, category label) for one participant.

    With a category given: that folder only (error if the participant is elsewhere).
    Without a category: the Categorical/ folder that holds the file, falling back to All/.
    """
    root, ext = _root(data_type)
    name = f"{subject_id}{ext}"
    if pain is not None:
        path = root / "Categorical" / pain.folder / name
        if path.exists():
            return path, pain.value
        actual = primary_pain(subject_id)
        where = f"; their recording is in {actual.value!r}" if actual else ""
        raise FileNotFoundError(f"{subject_id}: no {data_type.value} file in category {pain.value!r}{where}")
    for pt in ON_DISK:
        path = root / "Categorical" / pt.folder / name
        if path.exists():
            return path, pt.value
    path = root / "All" / name
    if path.exists():
        return path, None
    raise FileNotFoundError(f"{subject_id}: no {data_type.value} file ({root})")


def _resolve_args(arg1: object, arg2: object) -> tuple[str | None, PainSelection]:
    """Recognises a participant ID ('S012') and a pain category, in any argument order."""
    subject_id: str | None = None
    pain: PainSelection = None
    for arg in (arg1, arg2):
        if arg is None:
            continue
        if isinstance(arg, str) and arg.strip().upper().startswith("S") and arg.strip()[1:].isdigit():
            subject_id = arg.strip().upper()
        elif isinstance(arg, (str, PainType)):
            pain = PainType.parse(arg)
        elif isinstance(arg, (list, tuple, set)):
            pain = [PainType.parse(p) for p in arg]
        else:
            raise TypeError(f"Expected a subject ID like 'S012' or a pain category, got {arg!r}.")
    return subject_id, pain


def _group_files(data_type: DataType, pain: PainSelection) -> pd.DataFrame:
    """Files for a group load: selected categories, or (pain=None) every participant once."""
    files = list_files(data_type)
    if pain is None:  # everyone: the category file, or the All/ file if there is none
        files = files.assign(_all=files["folder"].eq("All")).sort_values(["subject_id", "_all"])
        return files.drop_duplicates("subject_id").drop(columns="_all")
    labels = [p.value for p in ([pain] if isinstance(pain, PainType) else pain)]
    return files[files["category"].isin(labels)]


def _attach_meta(df: pd.DataFrame, subject_id: str, category: str | None) -> pd.DataFrame:
    df.insert(0, "pain_type", category)
    df.insert(0, "subject_id", subject_id)
    return df


# ---------------------------------------------------------------------------
# EEG
# ---------------------------------------------------------------------------


def read_eeg_file(path: Path) -> pd.DataFrame:
    """One raw EEG file as stored on disk (plus time columns).

    The file's own ``pain_type`` column is renamed to ``pain_type_file``: the
    category comes from the folder, and the audit checks the in-file label.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    for col in df.columns:
        if col in _EEG_NUMERIC:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        elif df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].astype("string").str.strip()
    df = df.rename(columns={"pain_type": "pain_type_file"})
    return add_time_columns(df, seconds_col="time")


def load_eeg_raw(
    subject_id: PainArg = None, pain_version: PainArg = None, *, add_meta: bool | None = None
) -> pd.DataFrame:
    """Raw EEG (1 Hz).

        load_eeg_raw("S012")            # one participant
        load_eeg_raw("headache")        # a whole category (with subject_id, pain_type)
        load_eeg_raw()                  # all participants, each once

    Group loads skip unreadable files with a warning (the audit reports them).
    """
    sid, pain = _resolve_args(subject_id, pain_version)
    if sid is not None:
        path, category = _find_file(DataType.EEG, sid, _single_category(sid, pain))
        df = read_eeg_file(path)
        return _attach_meta(df, sid, category) if add_meta else df

    files = _group_files(DataType.EEG, pain)
    if files.empty:
        raise FileNotFoundError(f"No EEG files for category {pain}")
    frames = []
    for r in files.itertuples():
        try:
            df = read_eeg_file(r.path)
        except (ValueError, pd.errors.ParserError) as e:
            warnings.warn(f"Skipped {r.path.name}: {e}", stacklevel=2)
            continue
        frames.append(_attach_meta(df, r.subject_id, r.category) if add_meta is not False else df)
    return pd.concat(frames, ignore_index=True)


def load_eeg_raw_group(pain_version: PainArg, *, add_meta: bool = True) -> pd.DataFrame:
    """Raw EEG of all participants of one pain category (stacked, with ``subject_id``)."""
    return load_eeg_raw(None, pain_version, add_meta=add_meta)


def load_eeg_raw_all(*, add_meta: bool = True) -> pd.DataFrame:
    """Raw EEG of all participants (stacked, with ``subject_id`` and category)."""
    return load_eeg_raw(None, None, add_meta=add_meta)


# ---------------------------------------------------------------------------
# Empatica E4 watch
# ---------------------------------------------------------------------------


def _normalize_signal(name: str) -> str:
    key = str(name).strip().upper()
    if key not in _SIGNAL_ALIASES:
        raise ValueError(f"Unknown signal {name!r}. Accepted: {sorted(WATCH_SENSORS)}")
    return _SIGNAL_ALIASES[key]


def read_e4_sensor(z: zipfile.ZipFile, sensor: str) -> pd.DataFrame:
    """One sensor from an open E4 archive.

    E4 file format: line 1 = start time (Unix, UTC) for each column,
    line 2 = sampling rate [Hz], then the samples. The header goes to
    ``df.attrs`` (``start_time``, ``fs``), not into the data.
    """
    spec = WATCH_SENSORS[_normalize_signal(sensor)]
    if spec["file"] not in z.namelist():
        raise ValueError(f"{Path(cast(str, z.filename)).name}: {spec['file']} missing from the archive")
    with z.open(spec["file"]) as fh:
        start = [float(v) for v in fh.readline().decode().split(",")]
        fs = [float(v) for v in fh.readline().decode().split(",")]
        df = pd.read_csv(fh, header=None, names=spec["columns"])
    if len(start) != len(spec["columns"]) or len(set(start)) > 1 or len(set(fs)) > 1:
        raise ValueError(
            f"{Path(cast(str, z.filename)).name}/{spec['file']}: inconsistent header (start={start}, fs={fs})"
        )
    df = add_time_columns(df, frequency=fs[0])
    df.attrs.update(fs=fs[0], start_time=start[0])
    return df


def read_watch_file(path: Path, signal: str | None = None) -> pd.DataFrame | SignalDict:
    """E4 archive: all 4 sensors (dict) or one (DataFrame)."""
    with zipfile.ZipFile(path) as z:
        if signal is not None:
            return read_e4_sensor(z, signal)
        return {name: read_e4_sensor(z, name) for name in WATCH_SENSORS}


def load_watch_raw(
    subject_id: PainArg = None, pain_version: PainArg = None, *, signal: str | None = None, add_meta: bool | None = None
) -> pd.DataFrame | SignalDict:
    """Raw E4 signals at native sampling rates (ACC 32, BVP 64, EDA 4, TEMP 4 Hz).

        load_watch_raw("S012")                    # dict {'ACC', 'BVP', 'EDA', 'TEMP'}
        load_watch_raw("S012", signal="EDA")      # DataFrame
        load_watch_raw("headache", signal="EDA")  # a whole category, with subject_id, pain_type

    Group loads skip unreadable archives with a warning (the audit reports them).
    """
    sid, pain = _resolve_args(subject_id, pain_version)
    if sid is not None:
        path, category = _find_file(DataType.WATCH, sid, _single_category(sid, pain))
        data = read_watch_file(path, signal)
        if add_meta:
            for df in [data] if isinstance(data, pd.DataFrame) else data.values():
                _attach_meta(df, sid, category)
        return data

    files = _group_files(DataType.WATCH, pain)
    if files.empty:
        raise FileNotFoundError(f"No watch files for category {pain}")
    sensors = [_normalize_signal(signal)] if signal else list(WATCH_SENSORS)
    out: dict[str, list[pd.DataFrame]] = {s: [] for s in sensors}
    for r in files.itertuples():
        try:
            with zipfile.ZipFile(r.path) as z:
                dfs = {s: read_e4_sensor(z, s) for s in sensors}
        except (ValueError, zipfile.BadZipFile) as e:
            warnings.warn(f"Skipped {r.path.name}: {e}", stacklevel=2)
            continue
        for s, df in dfs.items():
            out[s].append(_attach_meta(df, r.subject_id, r.category) if add_meta is not False else df)
    merged = {s: pd.concat(dfs, ignore_index=True) for s, dfs in out.items()}
    return merged[sensors[0]] if signal else merged


def load_watch_raw_group(
    pain_version: PainArg, *, signal: str | None = None, add_meta: bool = True
) -> pd.DataFrame | SignalDict:
    """Raw E4 sensors of all participants of one pain category; one sensor (``signal``) or a
    dict of all four.
    """
    return load_watch_raw(None, pain_version, signal=signal, add_meta=add_meta)


def load_watch_raw_all(*, signal: str | None = None, add_meta: bool = True) -> pd.DataFrame | SignalDict:
    """Raw E4 sensors of all participants; one sensor (``signal``) or a dict of all four."""
    return load_watch_raw(None, None, signal=signal, add_meta=add_meta)


# ---------------------------------------------------------------------------
# Survey
# ---------------------------------------------------------------------------


def load_survey(language: str = "en") -> pd.DataFrame:
    """Survey answers (``'en'`` or ``'tr'``), with whitespace stripped from names and texts."""
    df = pd.read_excel(get_dataset_path("SURVEY_DATA", f"survey_answers_{language}.xlsx"))
    df.columns = df.columns.astype(str).str.strip()
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df
