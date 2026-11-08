"""Survey: loading of the key fields and consistency checks of the answers.

Survey column names come from config/config_survey.yaml (``columns``,
``ppi_items``, ``ppi_levels``), so the code does not depend on question wording.
"""

from __future__ import annotations

import re
from typing import Any, Protocol

import numpy as np
import pandas as pd

from audit.findings import Findings, Severity
from utilis import dataset_loader as dl
from utilis.definitions import NO_PAIN, PainType

_KNOWN_PAIN = {p.value for p in PainType}
_SKIP_COLUMNS = re.compile(r"time|date|stamp", re.IGNORECASE)  # columns that differ by nature (timestamps)


def normalize_id(x: object) -> str | None:
    """'S012', 's12', 12, 12.0 -> 'S012'; a value without a number -> None."""
    if pd.isna(x):
        return None
    if isinstance(x, (int, float, np.number)):
        return f"S{int(x):03d}"
    m = re.fullmatch(r"\s*[Ss]?\s*0*(\d+)(\.0+)?\s*", str(x))
    return f"S{int(m.group(1)):03d}" if m else None


def parse_pain_types(answer: object) -> str:
    """Answer (several types separated by commas) -> PainType labels joined with '; '.

    An unknown label is kept as is, so that the check can report it.
    """
    if pd.isna(answer) or not str(answer).strip():
        return ""
    labels = []
    for part in str(answer).split(","):
        try:
            labels.append(PainType.parse(part).value)
        except ValueError:
            labels.append(part.strip())
    return "; ".join(labels)


def load_survey_table(language: str = "en", *, cfg: dict[str, Any] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(raw survey, field table): one row per answer, in file order.

    Field table: subject_id, excel_row (row number in Excel), age, sex, pain_type_survey,
    ppi ('How severe is your pain now?' on a 0-4 scale), nwc (number of chosen McGill word groups).
    ``cfg``: the survey config (default: ``config/config_survey.yaml``).
    """
    cfg = cfg if cfg is not None else dl.load_survey_config()
    c = cfg["columns"]
    raw = dl.load_survey(language)

    groups = [c["group_template"].format(i=i) for i in range(1, c["n_word_groups"] + 1)]
    answered = raw[groups].apply(lambda s: s.notna() & s.astype(str).str.strip().ne(""))
    severe = raw[cfg["ppi_items"][cfg["ppi_primary"]]]

    table = pd.DataFrame(
        {
            "subject_id": raw[c["id"]].map(normalize_id),
            "excel_row": raw.index + 2,  # Excel row 1 = header
            "age": pd.to_numeric(raw[c["age"]], errors="coerce"),
            "sex": raw[c["sex"]],
            "pain_type_survey": raw[c["pain_type"]].map(parse_pain_types),
            "ppi": severe.map(cfg["ppi_levels"]),
            "nwc": answered.sum(axis=1),
        }
    )
    return raw, table


class _AddSurveyFinding(Protocol):
    """``add(severity, check, subject_id, **fields)`` with modality ``survey``."""

    def __call__(self, sev: str, check: str, sid: str = "", **kw: str) -> None: ...


def _check_survey_ids(raw: pd.DataFrame, table: pd.DataFrame, id_col: str, add: _AddSurveyFinding) -> None:
    """IDs without a number, the same ID answered twice, different IDs with identical answers."""
    for r in table[table["subject_id"].isna()].itertuples():
        add(Severity.ERROR, "SURVEY_BAD_ID", detail=f"row {r.excel_row}: ID {raw.at[r.Index, id_col]!r} has no number")

    answers = raw.drop(columns=[id_col, *[col for col in raw.columns if _SKIP_COLUMNS.search(col)]])
    signature = pd.util.hash_pandas_object(answers, index=False)  # fingerprint of all answers in a row

    for sid, idx in table.groupby("subject_id").groups.items():
        if len(idx) > 1:
            rows = ", ".join(map(str, table.loc[idx, "excel_row"]))
            same = signature[idx].nunique() == 1
            add(
                Severity.WARN if same else Severity.ERROR,
                "SURVEY_DUPLICATE_ID",
                sid,
                detail=f"rows {rows}: "
                + ("identical answers" if same else "DIFFERENT answers - unknown which are real"),
            )

    first = table.drop_duplicates("subject_id").dropna(subset=["subject_id"])
    for idx in first.groupby(signature[first.index]).groups.values():
        if len(idx) > 1:
            ids = first.loc[idx, "subject_id"].tolist()
            add(
                Severity.WARN,
                "SURVEY_IDENTICAL_ANSWERS",
                ids[0],
                other=", ".join(ids[1:]),
                detail="different IDs, identical answers to every question",
            )


def _check_likert_answers(raw: pd.DataFrame, table: pd.DataFrame, cfg: dict[str, Any], add: _AddSurveyFinding) -> None:
    """Likert answers of the PPI items that are not in ``ppi_levels``."""
    levels = set(cfg["ppi_levels"])
    for name, col in cfg["ppi_items"].items():
        given = raw[col].dropna()
        for i, v in given[~given.isin(levels)].items():
            add(
                Severity.WARN,
                "SURVEY_UNKNOWN_LIKERT",
                table.at[i, "subject_id"],
                columns=name,
                detail=f"answer {v!r} is not in ppi_levels of config_survey.yaml",
            )


def _check_answer_consistency(table: pd.DataFrame, age_max: float, add: _AddSurveyFinding) -> None:
    """Pain type vs intensity and word groups, and age, per participant."""
    for r in table.dropna(subset=["subject_id"]).itertuples():
        types = [t for t in r.pain_type_survey.split("; ") if t]
        has_pain = any(t != NO_PAIN for t in types)
        if not types:
            add(Severity.ERROR, "SURVEY_NO_PAIN_TYPE", r.subject_id, detail="pain type question left empty")
        for t in types:
            if t not in _KNOWN_PAIN:
                add(Severity.ERROR, "SURVEY_UNKNOWN_PAIN_TYPE", r.subject_id, detail=repr(t))
        if NO_PAIN in types and has_pain:
            add(Severity.ERROR, "SURVEY_NO_PAIN_AND_PAIN", r.subject_id, detail=r.pain_type_survey)
        if types == [NO_PAIN] and (r.nwc > 0 or r.ppi > 0):
            add(Severity.WARN, "SURVEY_NO_PAIN_WITH_ANSWERS", r.subject_id, detail=f"NWC={r.nwc}, PPI={r.ppi}")
        if has_pain and pd.isna(r.ppi):
            add(
                Severity.WARN,
                "SURVEY_PPI_MISSING",
                r.subject_id,
                detail=f"pain type {r.pain_type_survey}, no intensity",
            )
        if has_pain and r.nwc == 0:
            add(
                Severity.WARN,
                "SURVEY_PAIN_WITHOUT_WORDS",
                r.subject_id,
                detail="pain type given, no McGill word group chosen",
            )
        if pd.isna(r.age):
            add(Severity.WARN, "SURVEY_AGE_MISSING", r.subject_id)
        elif not 18 <= r.age <= age_max:
            add(Severity.WARN, "SURVEY_AGE_OUT_OF_RANGE", r.subject_id, detail=f"age {r.age:g} (expected 18-{age_max})")


def check_survey(
    raw: pd.DataFrame, table: pd.DataFrame, F: Findings, age_max: float, *, cfg: dict[str, Any] | None = None
) -> None:
    """Survey checks, written to ``F`` (modality ``survey``).

    IDs: ID without a number (ERROR); the same ID twice with identical answers (WARN) or different
    answers (ERROR); two IDs with identical answers to every question (WARN, possible copy).
    Answers: Likert answer not in ``ppi_levels`` (WARN); pain type empty or unknown (ERROR); "No pain"
    together with a pain type (ERROR); no-pain participant with McGill words or intensity (WARN);
    pain type without intensity or without any word group (WARN); age missing or outside
    18-``age_max`` (WARN). ``cfg``: the survey config (default: ``config/config_survey.yaml``).
    """
    cfg = cfg if cfg is not None else dl.load_survey_config()

    def add(sev: str, check: str, sid: str = "", **kw: str) -> None:
        F.add(sev, check, sid, modality="survey", **kw)

    _check_survey_ids(raw, table, cfg["columns"]["id"], add)
    _check_likert_answers(raw, table, cfg, add)
    _check_answer_consistency(table, age_max, add)
