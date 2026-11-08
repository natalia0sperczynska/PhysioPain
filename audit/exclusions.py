"""Exclusion decisions, and reading them back in later analyses.

Exclusions are per modality: a participant with good EEG and a bad watch recording
stays in EEG analyses. ``exclude`` = excluded from all analyses.

Rules (thresholds in config/config_signals.yaml; rationale in docs/METHODOLOGY.md)::

    all analyses   whole recording identical to another participant's (detected, never hard-coded);
                   not in the survey; age above cleaning.age_max; manual decision (exclusions.manual)
    EEG            no file / unreadable; < min_clean_min of valid eSense; > eeg_max_missing_pct missing seconds
    watch          no file / unreadable; < min_clean_min of clean signal

Any other ERROR does not exclude anybody: it sets ``needs_review`` (only for people who
still take part in at least one analysis). After reviewing, record the decision in
``exclusions.manual`` and re-run the audit.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from audit.findings import Severity
from utilis.config_types import ExclusionRules, QualityConfig
from utilis.definitions import AUDIT_DIR, SUBJECTS_FILE

DEFAULT_OUT = AUDIT_DIR  # old name, kept for existing imports
WHOLE_RECORDING_COPY = ("EXACT_COPY", "IDENTICAL_FILE_ACROSS_SUBJECTS")


def _involved(findings: pd.DataFrame) -> pd.DataFrame:
    """One row per (problem, participant): a problem of a pair (e.g. a copy) concerns both people."""
    who = (findings["subject_id"] + ", " + findings["other_subject"]).str.split(", ")
    out = findings.assign(who=who).explode("who")
    return out[out["who"].ne("")]


def copied_subjects(findings: pd.DataFrame) -> dict[str, str]:
    """Participants whose whole recording is identical to another participant's -> with whom."""
    hits = _involved(findings[findings["check"].isin(WHOLE_RECORDING_COPY)])
    partners: dict[str, set] = {}
    for r in hits.itertuples():
        others = {r.subject_id, *r.other_subject.split(", ")} - {r.who, ""}
        partners.setdefault(r.who, set()).update(others)
    return {sid: ", ".join(sorted(p)) for sid, p in partners.items()}


def add_exclusions(
    table: pd.DataFrame, findings: pd.DataFrame, q: QualityConfig, rules: ExclusionRules, age_max: float
) -> pd.DataFrame:
    """Adds exclude, exclude_eeg, exclude_watch, exclusion_reason, n_error, n_warn, needs_review."""
    t = table.copy()
    reasons: dict[str, list[str]] = {sid: [] for sid in t["subject_id"]}
    for col in ("exclude", "exclude_eeg", "exclude_watch"):
        t[col] = False

    def rule(mask: pd.Series, column: str, reason: str) -> None:
        mask = mask.fillna(False).astype(bool)
        t[column] |= mask
        for sid in t.loc[mask, "subject_id"]:
            reasons[sid].append(reason)

    def load_failed(mod: str) -> pd.Series:
        bad = findings.loc[(findings["check"] == "LOAD_FAILED") & (findings["modality"] == mod), "subject_id"]
        return t["subject_id"].isin(bad)

    min_clean, max_missing = q["min_clean_min"], rules["eeg_max_missing_pct"]

    # all analyses
    for sid, partners in copied_subjects(findings).items():
        rule(t["subject_id"].eq(sid), "exclude", f"recording identical to: {partners}")
    rule(~t["in_survey"], "exclude", "not in the survey")
    rule(t["age"] > age_max, "exclude", f"age > {age_max}")
    for sid, why in (rules.get("manual") or {}).items():
        rule(t["subject_id"].eq(sid), "exclude", f"manual: {why}")

    # EEG
    rule(~t["has_eeg"], "exclude_eeg", "no EEG file")
    rule(load_failed("eeg"), "exclude_eeg", "EEG file cannot be read")
    rule(t["eeg_clean_min"] < min_clean, "exclude_eeg", f"EEG: < {min_clean} min of valid eSense")
    rule(t["eeg_missing_pct"] > max_missing, "exclude_eeg", f"EEG: > {max_missing}% missing seconds")

    # watch
    rule(~t["has_watch"], "exclude_watch", "no watch file")
    rule(load_failed("watch"), "exclude_watch", "watch file cannot be read")
    rule(t["watch_clean_min"] < min_clean, "exclude_watch", f"watch: < {min_clean} min of clean signal")

    t["exclude_eeg"] |= t["exclude"]
    t["exclude_watch"] |= t["exclude"]
    t["exclusion_reason"] = t["subject_id"].map(lambda s: "; ".join(reasons[s]))

    per_subject = _involved(findings).groupby(["who", "severity"]).size().unstack(fill_value=0)
    for sev in (Severity.ERROR, Severity.WARN):
        t[f"n_{sev.lower()}"] = t["subject_id"].map(per_subject.get(sev, pd.Series(dtype=int))).fillna(0).astype(int)
    t["needs_review"] = (t["n_error"] > 0) & ~(t["exclude_eeg"] & t["exclude_watch"])
    return t


def included_subjects(modality: str, path: Path = SUBJECTS_FILE) -> list[str]:
    """IDs of participants kept in analyses of one modality ('eeg' or 'watch')."""
    t = pd.read_csv(path)
    return t.loc[~t[f"exclude_{modality}"], "subject_id"].tolist()


def drop_excluded(df: pd.DataFrame, modality: str, path: Path = SUBJECTS_FILE) -> pd.DataFrame:
    """Removes participants excluded from one modality from a DataFrame with a subject_id column.

    Reads subjects.csv at call time: re-run ``python -m audit`` after changing rules or thresholds.
    """
    return df[df["subject_id"].isin(included_subjects(modality, path))].reset_index(drop=True)
