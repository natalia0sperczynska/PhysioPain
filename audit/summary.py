"""Thesis tables and figure of the final sample, computed from the audit master table.

    sample_by_group    participants per pain category: eligible, EEG, E4, both modalities
    participant_flow   from all IDs to the analysis samples, with the number lost at every stage
    plot_sample_by_group  grouped bar chart of ``sample_by_group``

Everything is derived from ``results/audit/subjects.csv`` (columns ``has_eeg``, ``has_watch``,
``exclude``, ``exclude_eeg``, ``exclude_watch``, ``exclusion_reason``), so the numbers always match
the current audit.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import plotly.graph_objects as go

from utilis.definitions import NO_PAIN_FIRST_ORDER

PAIN_ORDER = list(NO_PAIN_FIRST_ORDER)  # No pain, Headache, Back/neck/waist pain, Menstrual pain
COLORS = {"Eligible": "#7F7F7F", "EEG": "#0070C0", "E4": "#00B050", "Both modalities": "#B11D09"}


def _masks(subjects: pd.DataFrame) -> dict[str, pd.Series]:
    s = subjects
    reason = s["exclusion_reason"].fillna("")
    with_rec = s["has_eeg"].astype(bool) | s["has_watch"].astype(bool)
    eligible = (
        with_rec & ~s["exclude"].astype(bool) & ~(s["exclude_eeg"].astype(bool) & s["exclude_watch"].astype(bool))
    )
    eeg = eligible & ~s["exclude_eeg"].astype(bool)
    e4 = eligible & ~s["exclude_watch"].astype(bool)
    return {"reason": reason, "with_rec": with_rec, "eligible": eligible, "eeg": eeg, "e4": e4, "both": eeg & e4}


def sample_by_group(subjects: pd.DataFrame) -> pd.DataFrame:
    """Participants per pain category (rows) kept for each analysis (columns), with a total row."""
    m = _masks(subjects)
    cols = {"Eligible": m["eligible"], "EEG": m["eeg"], "E4": m["e4"], "Both modalities": m["both"]}
    out = pd.DataFrame({name: subjects[mask].groupby("pain_type").size() for name, mask in cols.items()})
    out = out.reindex([g for g in PAIN_ORDER if g in out.index] + [g for g in out.index if g not in PAIN_ORDER])
    out = out.fillna(0).astype(int)
    out.loc["Total"] = out.sum()
    out.index.name = "Pain category"
    return out


def participant_flow(subjects: pd.DataFrame) -> pd.DataFrame:
    """Stages from all IDs to the EEG, E4 and two-modality samples (negative numbers = removed).

    Stages: survey only (no recording) -> identical recordings -> age above the limit -> other
    whole-participant exclusions -> eligible; then the EEG and E4 losses by reason among the
    eligible participants.
    """
    m = _masks(subjects)
    r = m["reason"]
    rows = [("IDs in the survey and/or recording folders", len(subjects), True)]
    left = m["with_rec"]
    rows.append(("survey only, no physiological recording", -int((~m["with_rec"]).sum()), False))
    rows.append(("With at least one recording", int(left.sum()), True))
    copies = left & r.str.contains("identical")
    age = left & ~copies & r.str.contains("age >")
    other = left & ~copies & ~age & ~m["eligible"]
    if copies.any():
        ids = ", ".join(subjects.loc[copies, "subject_id"])
        rows.append((f"identical recordings ({ids})", -int(copies.sum()), False))
    if age.any():
        limit = r[age].str.extract(r"age > (\d+)")[0].dropna()
        rows.append(
            (f"age above {limit.iloc[0]} years" if len(limit) else "age above the limit", -int(age.sum()), False)
        )
    if other.any():
        rows.append(("other exclusions (see exclusion_reason)", -int(other.sum()), False))
    rows.append(("Eligible (at least one modality)", int(m["eligible"].sum()), True))

    for label, mod, kept in [("EEG", "EEG", m["eeg"]), ("E4", "watch", m["e4"])]:
        lost = m["eligible"] & ~kept
        parts = r[lost].str.split("; ").explode()
        parts = parts[parts.str.startswith(f"no {mod.split()[0]}") | parts.str.startswith(f"{mod}:")]
        first = parts.groupby(level=0).first()  # one reason per participant
        counts = first.value_counts()
        counts = counts.loc[sorted(counts.index, key=lambda w: (not w.startswith("no "), w))]  # missing files first
        for why, n in counts.items():
            rows.append((f"{label}: {why.replace('EEG: ', '').replace('watch: ', '')}", -int(n), False))
        rows.append((f"{label} analyses", int(kept.sum()), True))
    rows.append(("Both modalities", int(m["both"].sum()), True))
    return pd.DataFrame(rows, columns=["Stage", "Participants", "subtotal"])


def plot_sample_by_group(
    subjects: pd.DataFrame,
    columns: Sequence[str] = ("Eligible", "EEG", "E4", "Both modalities"),
    title: str = "Participants per pain category after the audit",
) -> go.Figure:
    """Grouped bars: one group per pain category, one bar per analysis sample, value on top."""
    t = sample_by_group(subjects).drop(index="Total")
    fig = go.Figure(
        [
            go.Bar(name=c, x=t.index, y=t[c], text=t[c], textposition="outside", marker_color=COLORS.get(c))
            for c in columns
        ]
    )
    fig.update_layout(
        barmode="group",
        title=title,
        yaxis_title="participants",
        bargap=0.25,
        yaxis_range=[0, t[list(columns)].to_numpy().max() * 1.18],
        legend=dict(orientation="h", y=-0.15),
        template="simple_white",
        height=450,
    )
    return fig


def to_latex(table: pd.DataFrame, caption: str, label: str) -> str:
    """booktabs LaTeX table (requires \\usepackage{booktabs})."""
    return table.to_latex(caption=caption, label=label, position="h", escape=True)
