"""Step 2 of the analysis plan: pain variables, one row per participant of the analysis sample.

The table is the "pain side" of every later correlation matrix; physiological features are
merged onto it by ``subject_id``.

Sample and labels come from the data audit (``results/audit/subjects.csv``, step 1):
participants not excluded from all analyses and with at least one recording. The pain
category is the category FOLDER (as for the signals), not the survey answer.

Variables::

    pain_type            folder category: Headache / Back/neck/waist pain / Menstrual pain / No pain
    pain_group           1 = belongs to a pain group, 0 = No pain                      (binary, primary)
    pain_now             1 = PPI_Score >= 1 ("pain right now"), 0 = otherwise         (binary, sensitivity)
    type_*               one dummy per category (for correlation matrices)
    PPI_Score            "How severe is your pain now?", 0-4                           (ordinal, primary intensity)
    PPI_<item>           each of the 5 Likert items, 0-4
    PPI_Composite        mean of the 5 items, 0-4                                     (continuous intensity)
    PPI_Product          product of the 5 items on the original 1-5 scale, 1-3125    (as requested; skewed, use ranks)
    NWC                  number of McGill word groups chosen, 0-20
    PRI_<category>, PRI_Total   McGill pain rating index (rank values, Melzack 1975)

No-pain participants: unanswered Likert items count as the lowest level (0) and no chosen
words give NWC = 0 and PRI = 0, so they enter the correlations with "no pain" values
instead of being dropped.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from audit.survey import normalize_id
from survey.survey_analysis import add_scores, build_spec
from utilis import dataset_loader as dl
from utilis.definitions import NO_PAIN, PAIN_VARIABLES_FILE, SUBJECTS_FILE, PainType

OUT_FILE = PAIN_VARIABLES_FILE  # old name, kept for existing imports
TYPE_DUMMIES = {
    "type_headache": PainType.HEADACHE.value,
    "type_back": PainType.BACK.value,
    "type_menstrual": PainType.MENSTRUAL.value,
    "type_no_pain": PainType.NO_PAIN.value,
}


def analysis_sample(subjects_path: Path = SUBJECTS_FILE) -> pd.DataFrame:
    """Participants kept by the audit: not excluded from all analyses, at least one recording."""
    s = pd.read_csv(subjects_path)
    keep = ~s["exclude"] & (s["has_eeg"] | s["has_watch"])
    return s.loc[
        keep, ["subject_id", "pain_type", "pain_type_survey", "sex", "age", "exclude_eeg", "exclude_watch"]
    ].reset_index(drop=True)


def build_pain_table(
    language: str = "en", subjects_path: Path = SUBJECTS_FILE, *, cfg: dict[str, Any] | None = None
) -> pd.DataFrame:
    """Pain variables of the analysis sample, one row per participant (step 2).

    Steps: participants kept by the audit -> their survey answers -> for no-pain participants the
    unanswered intensity items are set to the lowest level (0) -> McGill indices
    (:func:`survey.survey_analysis.add_scores`: PRI per category and total, NWC, PPI items,
    ``PPI_Score``, ``PPI_Composite``) -> ``pain_group``, ``pain_now`` (``PPI_Score`` >= 1),
    ``PPI_Product`` and the ``type_*`` dummies. ``cfg``: the survey config (default:
    ``config/config_survey.yaml``).

    Raises
    ------
    ValueError
        If a participant of the sample has no survey answer.
    """
    cfg = cfg if cfg is not None else dl.load_survey_config()
    spec = build_spec(cfg)
    sample = analysis_sample(subjects_path)

    survey = dl.load_survey(language)
    survey["subject_id"] = survey[cfg["columns"]["id"]].map(normalize_id)
    survey = survey.drop_duplicates("subject_id")
    missing = set(sample["subject_id"]) - set(survey["subject_id"])
    if missing:
        raise ValueError(f"Participants of the sample missing from the survey: {sorted(missing)}")
    survey = sample[["subject_id", "pain_type"]].merge(survey, on="subject_id", how="left")

    # no-pain participants: unanswered intensity items = lowest level
    no_pain = survey["pain_type"].eq(NO_PAIN)
    lowest = min(cfg["ppi_levels"], key=cfg["ppi_levels"].get)
    for col in cfg["ppi_items"].values():
        survey.loc[no_pain, col] = survey.loc[no_pain, col].fillna(lowest)

    scores = add_scores(survey, spec)
    if scores.loc[~no_pain, "PPI_Score"].isna().any():
        bad = scores.loc[~no_pain & scores["PPI_Score"].isna(), "subject_id"].tolist()
        raise ValueError(f"Pain-group participants without PPI: {bad}")

    out = sample.merge(scores[["subject_id", *spec.index_cols, *spec.ppi_item_cols]], on="subject_id")
    out["pain_group"] = (~out["pain_type"].eq(NO_PAIN)).astype(int)
    out["pain_now"] = (out["PPI_Score"] >= 1).astype(int)
    out["PPI_Product"] = (out[spec.ppi_item_cols] + 1).prod(axis=1, skipna=False)  # 0-4 -> 1-5 scale
    for name, label in TYPE_DUMMIES.items():
        out[name] = out["pain_type"].eq(label).astype(int)

    first = [
        "subject_id",
        "pain_type",
        "pain_group",
        "pain_now",
        *TYPE_DUMMIES,
        "PPI_Score",
        "PPI_Composite",
        "PPI_Product",
        *spec.ppi_item_cols,
        "NWC",
        *spec.pri_cols,
    ]
    rest = [c for c in out.columns if c not in first]
    return out[first + rest]


def save_pain_table(df: pd.DataFrame, path: Path = PAIN_VARIABLES_FILE) -> Path:
    """Writes the pain table to ``results/pain_variables.csv`` and returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_pain_table(path: Path = PAIN_VARIABLES_FILE) -> pd.DataFrame:
    """The saved table; use it to merge with physiological features (``on="subject_id"``)."""
    return pd.read_csv(path)


if __name__ == "__main__":
    table = build_pain_table()
    print(f"Saved {len(table)} participants to {save_pain_table(table)}")
    print(table.groupby("pain_type")[["pain_group", "pain_now", "PPI_Score", "NWC", "PRI_Total"]].mean().round(2))
