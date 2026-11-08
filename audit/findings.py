"""Shared record of check results: one row = one problem.

Severity levels::

    ERROR  the data cannot be used without a decision (copy, wrong label, broken file)
    WARN   needs a manual look
    INFO   known or harmless; recorded for completeness
"""

from __future__ import annotations

from enum import StrEnum

import pandas as pd


class Severity(StrEnum):
    """Severity of a finding; the value is what ``findings.csv`` stores."""

    ERROR = "ERROR"
    WARN = "WARN"
    INFO = "INFO"


#: Sort order of the severities in :meth:`Findings.frame` (most severe first).
SEVERITY_ORDER: dict[str, int] = {s.value: i for i, s in enumerate(Severity)}
COLUMNS = ["severity", "check", "modality", "subject_id", "other_subject", "columns", "detail"]


class Findings:
    """Collector of audit findings (one row per detected problem).

    Every check calls :meth:`add`; :meth:`frame` returns all findings sorted by severity
    (ERROR, WARN, INFO), check name and participant.
    """

    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(
        self,
        severity: Severity | str,
        check: str,
        subject_id: str = "",
        *,
        modality: str = "",
        other: str = "",
        columns: str = "",
        detail: str = "",
    ) -> None:
        """Adds one finding.

        Parameters
        ----------
        severity : {'ERROR', 'WARN', 'INFO'}
            ERROR = data unusable without a decision, WARN = check manually, INFO = documented property.
        check : str
            Name of the check, e.g. ``'FROZEN_RUN'``.
        subject_id, modality, other, columns, detail : str
            Participant, ``eeg``/``watch``/``survey``, second participant (copies), affected columns,
            human-readable description.

        Raises
        ------
        ValueError
            If ``severity`` is not one of ERROR, WARN, INFO.
        """
        if severity not in SEVERITY_ORDER:
            raise ValueError(f"Unknown severity {severity!r}; expected one of {list(SEVERITY_ORDER)}")
        severity = Severity(severity).value  # plain str in the table, as before
        self.rows.append(
            dict(
                severity=severity,
                check=check,
                modality=modality,
                subject_id=subject_id or "",
                other_subject=other,
                columns=columns,
                detail=detail,
            )
        )

    def frame(self) -> pd.DataFrame:
        """All findings as a DataFrame sorted by severity, check and participant."""
        df = pd.DataFrame(self.rows, columns=COLUMNS)
        order = df["severity"].map(SEVERITY_ORDER)
        return (
            df.assign(_o=order)
            .sort_values(["_o", "check", "subject_id"], kind="stable")
            .drop(columns="_o")
            .reset_index(drop=True)
        )
