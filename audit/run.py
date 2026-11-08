"""Step 1 of the analysis plan: full audit of the raw PhysioPain data.

Usage (from the project root)::

    python -m audit                     # everything, results in results/audit/
    python -m audit --no-copies         # without the copy search (the slowest part)

Order::

    1. survey           load and check the answers                         (audit.survey)
    2. files            inventory, empty/broken files, All/ vs categories  (audit.inventory)
    3. master table     survey + recordings, ID and category consistency   (audit.inventory)
    4. recordings       checks of every file + coverage                    (audit.recordings)
    5. between people   EEG vs watch length, shared start, copies          (here and audit.copies)
    6. exclusions       rules with thresholds from config_signals.yaml     (audit.exclusions)

Outputs::

    subjects.csv   one row per ID: survey, files, coverage, exclusions, number of problems
    findings.csv   every detected problem: severity, check, participant, columns, description
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import pandas as pd

from audit.copies import find_copies
from audit.exclusions import add_exclusions
from audit.findings import Findings, Severity
from audit.inventory import check_files, check_ids, file_inventory, subject_table
from audit.recordings import check_eeg, check_watch
from audit.survey import check_survey, load_survey_table
from utilis import dataset_loader as dl
from utilis.config_types import ChecksConfig, QualityConfig
from utilis.definitions import AUDIT_DIR, EEG_BANDS, EEG_HZ, EEG_MARKERS, WATCH_SENSORS

COVERAGE_COLUMNS = [
    "eeg_duration_min",
    "eeg_missing_pct",
    "eeg_n_gaps",
    "eeg_max_gap_s",
    "eeg_esense_valid_pct",
    "eeg_clean_min",
    "watch_duration_min",
    "watch_motion_pct",
    "watch_eda_no_contact_pct",
    "watch_off_wrist_pct",
    "watch_clean_min",
    "session_start_unix",
    "session_start_utc",
]


def check_recordings(
    table: pd.DataFrame, F: Findings, q: QualityConfig, chk: ChecksConfig
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, dict[str, pd.DataFrame]]]:
    """Reads every recording once: checks + coverage. Returns (coverage, EEG, E4 sensors)."""
    rows: list[dict[str, Any]] = []
    eeg: dict[str, pd.DataFrame] = {}
    watch: dict[str, dict[str, pd.DataFrame]] = {name: {} for name in WATCH_SENSORS}
    for r in table.itertuples():
        row: dict[str, Any] = {"subject_id": r.subject_id}
        if r.has_eeg:
            try:
                df = dl.load_eeg_raw(r.subject_id)
                row.update(check_eeg(df, r.subject_id, r.eeg_category, F, q, chk))
                eeg[r.subject_id] = df[EEG_BANDS + EEG_MARKERS]
            except Exception as e:  # noqa: BLE001 - any file error must end up in the report
                F.add(Severity.ERROR, "LOAD_FAILED", r.subject_id, modality="eeg", detail=f"{type(e).__name__}: {e}")
        if r.has_watch:
            try:
                sensors = cast(dl.SignalDict, dl.load_watch_raw(r.subject_id))  # all sensors -> dict
                row.update(check_watch(sensors, r.subject_id, F, q, chk))
                for name, df in sensors.items():
                    watch[name][r.subject_id] = df[WATCH_SENSORS[name]["columns"]]
            except Exception as e:  # noqa: BLE001
                F.add(Severity.ERROR, "LOAD_FAILED", r.subject_id, modality="watch", detail=f"{type(e).__name__}: {e}")
        rows.append(row)
    coverage = pd.DataFrame(rows).reindex(columns=["subject_id", *COVERAGE_COLUMNS])
    return coverage, eeg, watch


def check_between_modalities(table: pd.DataFrame, F: Findings, q: QualityConfig) -> None:
    """Findings that compare a participant's EEG and watch recordings: durations differing
    by more than ``max_duration_diff_min`` (WARN), and identical E4 session start times of different
    participants (WARN: copy or logging error).
    """
    both = table.dropna(subset=["eeg_duration_min", "watch_duration_min"])
    diff = (both["eeg_duration_min"] - both["watch_duration_min"]).abs()
    for r, d in zip(both.itertuples(), diff):
        if d > q["max_duration_diff_min"]:
            F.add(
                Severity.WARN,
                "DURATION_EEG_VS_WATCH",
                r.subject_id,
                detail=f"EEG {r.eeg_duration_min:.1f} min, watch {r.watch_duration_min:.1f} min",
            )
    for _, g in table.dropna(subset=["session_start_unix"]).groupby("session_start_unix"):
        if len(g) > 1:
            ids = g["subject_id"].tolist()
            F.add(
                Severity.WARN,
                "SAME_SESSION_START",
                ids[0],
                modality="watch",
                other=", ".join(ids[1:]),
                detail=f"identical E4 session start ({g['session_start_utc'].iloc[0]} UTC): copy or logging error",
            )


def run(language: str = "en", out_dir: Path = AUDIT_DIR, copies: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs the whole audit and writes ``findings.csv`` and ``subjects.csv`` to ``out_dir``.

    Order: survey checks -> file inventory -> ID checks -> every recording (:func:`check_eeg`,
    :func:`check_watch`) -> EEG vs watch -> copy search (optional, slow) -> exclusions
    (:func:`audit.exclusions.add_exclusions`).

    Returns
    -------
    (subjects, findings) : tuple of DataFrame
        The master table (one row per participant) and all findings.
    """
    cfg = dl.load_signals_config()
    q, chk, rules = cfg["quality"], cfg["checks"], cfg["exclusions"]
    survey_cfg = dl.load_survey_config()
    age_max = survey_cfg["cleaning"]["age_max"]
    F = Findings()

    raw, survey = load_survey_table(language, cfg=survey_cfg)
    check_survey(raw, survey, F, age_max, cfg=survey_cfg)

    files = file_inventory()
    check_files(files, F)
    table = subject_table(survey, files)
    check_ids(table, F)

    coverage, eeg, watch = check_recordings(table, F, q, chk)
    table = table.merge(coverage, on="subject_id", how="left")
    check_between_modalities(table, F, q)

    if copies:
        find_copies(eeg, EEG_BANDS + EEG_MARKERS, EEG_HZ, "EEG", F, chk)
        for name, recs in watch.items():
            find_copies(recs, WATCH_SENSORS[name]["columns"], WATCH_SENSORS[name]["hz"], f"E4 {name}", F, chk)

    findings = F.frame()
    table = add_exclusions(table, findings, q, rules, age_max)

    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "subjects.csv", index=False, encoding="utf-8-sig")
    findings.to_csv(out_dir / "findings.csv", index=False, encoding="utf-8-sig")
    print_summary(table, findings)
    print(f"\nSaved: {out_dir.resolve()} (subjects.csv, findings.csv)")
    return table, findings


def print_summary(table: pd.DataFrame, findings: pd.DataFrame) -> None:
    """Prints participants per category (all, kept for EEG / watch, needs review) and a
    check x severity count of the findings.
    """
    counts = (
        pd.DataFrame(
            {
                "pain_type": table["pain_type"].fillna("(no category)"),
                "all": 1,
                "EEG kept": ~table["exclude_eeg"],
                "watch kept": ~table["exclude_watch"],
                "needs review": table["needs_review"],
            }
        )
        .groupby("pain_type")
        .sum()
        .astype(int)
    )
    counts.loc["TOTAL"] = counts.sum()
    print("Participants by category folder:\n" + counts.to_string())
    print("\nDetected problems (check x severity):")
    if len(findings):
        print(
            pd.crosstab(findings["check"], findings["severity"])
            .reindex(columns=[s.value for s in Severity], fill_value=0)
            .to_string()
        )
    else:
        print("none")


def main() -> None:
    """Command-line entry point: ``python -m audit [--language en|tr] [--out-dir DIR] [--no-copies]``."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", default="en", choices=["en", "tr"])
    ap.add_argument("--out-dir", type=Path, default=AUDIT_DIR)
    ap.add_argument("--no-copies", action="store_true", help="skip the copy search between recordings")
    args = ap.parse_args()
    run(args.language, args.out_dir, copies=not args.no_copies)
