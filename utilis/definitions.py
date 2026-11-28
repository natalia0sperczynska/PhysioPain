"""Constants, paths and enumerations for PhysioPain (single source of truth).

The project uses RAW, measured signals only:
EEG from NeuroSky (1 Hz) and ACC, BVP, EDA, TEMP from the Empatica E4.
"""

import re
from enum import Enum
from pathlib import Path

# ---------------------------------------------------------------------------
# Signal channels
# ---------------------------------------------------------------------------

#: NeuroSky band powers in protocol order: delta, theta, low/high alpha,
#: low/high beta, low/mid gamma. 3-byte unsigned integers, no units.
EEG_BANDS: list[str] = ["Delta", "Theta", "Alpha1", "Alpha2", "Beta1", "Beta2", "Gamma1", "Gamma2"]
#: eSense 0-100; 0 = the device cannot compute a reliable value.
EEG_MARKERS: list[str] = ["Attention", "Meditation"]
EEG_HZ: int = 1
EEG_BAND_MAX: int = 2**24 - 1

#: Sensor files inside an E4 archive: file name, columns, sampling rate [Hz].
WATCH_SENSORS: dict[str, dict] = {
    "ACC": {"file": "ACC.csv", "columns": ["x", "y", "z"], "hz": 32.0},
    "BVP": {"file": "BVP.csv", "columns": ["bvp"], "hz": 64.0},
    "EDA": {"file": "EDA.csv", "columns": ["eda"], "hz": 4.0},
    "TEMP": {"file": "TEMP.csv", "columns": ["temperature"], "hz": 4.0},
}
WATCH_CHANNELS: list[str] = [c for s in WATCH_SENSORS.values() for c in s["columns"]]

SUBJECT_COL = "subject_id"

# Backward compatibility for code that imports the old names
signals = EEG_BANDS
extra_markers = EEG_MARKERS
watch_signals = WATCH_CHANNELS
numeric_cols: list[str] = EEG_BANDS + EEG_MARKERS + WATCH_CHANNELS
DEFAULT_EEG_HZ = EEG_HZ
WATCH_NATIVE_HZ: dict[str, float] = {name: spec["hz"] for name, spec in WATCH_SENSORS.items()}

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
BASE_DATASET_DIR: Path = PROJECT_ROOT / "PhysioPainDataset" / "PhysioPain_Dataset"
CONFIG_DIR: Path = PROJECT_ROOT / "config"
EEG_RAW_DIR: Path = BASE_DATASET_DIR / "EEG DATA" / f"RAW EEG DATA ({EEG_HZ}Hz)"
WATCH_RAW_DIR: Path = BASE_DATASET_DIR / "WATCH DATA" / "RAW WATCH DATA"

#: Outputs of the pipeline steps (results/ is the single place every step reads from and writes to).
RESULTS_DIR: Path = PROJECT_ROOT / "results"
AUDIT_DIR: Path = RESULTS_DIR / "audit"  # step 1: subjects.csv, findings.csv
SUBJECTS_FILE: Path = AUDIT_DIR / "subjects.csv"
PAIN_VARIABLES_FILE: Path = RESULTS_DIR / "pain_variables.csv"  # step 2
FEATURES_FILE: Path = RESULTS_DIR / "features.csv"  # step 3
FEATURE_WINDOWS_FILE: Path = RESULTS_DIR / "feature_windows.csv"  # step 3
COVARIATES_FILE: Path = RESULTS_DIR / "covariates.csv"  # step 4
ANALYSIS_DIR: Path = RESULTS_DIR / "analysis"  # step 5
FIGURES_DIR: Path = RESULTS_DIR / "figures"  # figures from the notebooks (utilis.figure_save.save_fig)
TABLES_DIR: Path = RESULTS_DIR / "tables"  # LaTeX tables


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class DataType(Enum):
    """Signal modality."""

    WATCH = "watch"
    EEG = "EEG"


class PainType(Enum):
    """Pain categories. ``value`` = survey label, ``folder`` = folder name on disk.

    ``ABDOMINAL`` exists only in the survey; there are no recordings for it.
    """

    HEADACHE = "Headache"
    BACK = "Back/neck/waist pain"
    MENSTRUAL = "Menstrual pain"
    ABDOMINAL = "Abdominal pain"
    NO_PAIN = "No pain"

    @property
    def folder(self) -> str:
        """Folder name on disk, e.g. ``"back_pain"`` (from the label unless overridden)."""
        return _FOLDER_OVERRIDES.get(self.name, re.sub(r"[^a-z0-9]+", "_", self.value.lower()).strip("_"))

    @classmethod
    def parse(cls, x: "str | PainType") -> "PainType":
        """Survey label, folder name or alias -> PainType."""
        if isinstance(x, cls):
            return x
        x = str(x).strip()
        if x in _PAIN_ALIASES:
            return cls[_PAIN_ALIASES[x]]
        for p in cls:
            if x in (p.value, p.folder):
                return p
        raise ValueError(f"Unknown pain type {x!r}. Accepted values: {[p.folder for p in cls]}")


_FOLDER_OVERRIDES: dict[str, str] = {"BACK": "back_pain"}
_PAIN_ALIASES: dict[str, str] = {"back_neck_waist_pain": "BACK"}

NO_PAIN: str = PainType.NO_PAIN.value
PAIN_ORDER: list[str] = [p.value for p in PainType if p is not PainType.NO_PAIN]
ALL_ORDER: list[str] = [*PAIN_ORDER, NO_PAIN]

#: Categories that have folders with recordings
ON_DISK: tuple[PainType, ...] = (PainType.HEADACHE, PainType.BACK, PainType.MENSTRUAL, PainType.NO_PAIN)

#: Display order of the recorded categories everywhere (tables, figures, step 5): the reference group
#: first, then the pain groups. (ON_DISK above is the folder lookup priority, not a display order.)
NO_PAIN_FIRST_ORDER: list[str] = [NO_PAIN, *(p.value for p in ON_DISK if p is not PainType.NO_PAIN)]
