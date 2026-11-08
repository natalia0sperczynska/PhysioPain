"""File inventory, master table (one row per ID) and ID/category consistency.

A participant's category comes from their Categorical/ folder (EEG first, then
watch) and is compared with the pain type given in the survey.
"""

from __future__ import annotations

import hashlib
import zipfile
from itertools import combinations
from pathlib import Path

import pandas as pd

from audit.findings import Findings, Severity
from utilis import dataset_loader as dl
from utilis.definitions import WATCH_SENSORS, DataType, PainType

MODALITIES = {"eeg": DataType.EEG, "watch": DataType.WATCH}


def content_hash(path: str | Path) -> str:
    """md5 of the content: CSV byte by byte; ZIP over the files inside (ignores archive dates)."""
    h = hashlib.md5()
    if str(path).endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                h.update(name.encode())
                h.update(z.read(name))
    else:
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def file_inventory() -> pd.DataFrame:
    """Every raw file of both modalities, with size, content hash and missing E4 sensors."""
    frames = []
    for mod, dtype in MODALITIES.items():
        files = dl.list_files(dtype).assign(modality=mod)
        files["size"] = files["path"].map(lambda p: p.stat().st_size)
        files["hash"], files["problem"] = "", ""
        for i, r in files.iterrows():
            if r["size"] == 0:
                files.at[i, "problem"] = "empty file"
                continue
            try:
                files.at[i, "hash"] = content_hash(r["path"])
                if mod == "watch":
                    with zipfile.ZipFile(r["path"]) as z:
                        missing = [s for s, spec in WATCH_SENSORS.items() if spec["file"] not in z.namelist()]
                    if missing:
                        files.at[i, "problem"] = "missing sensors: " + ", ".join(missing)
            except zipfile.BadZipFile:
                files.at[i, "problem"] = "corrupted ZIP archive"
        frames.append(files)
    return pd.concat(frames, ignore_index=True)


def check_files(files: pd.DataFrame, F: Findings) -> None:
    """Findings about the file inventory: unreadable files (ERROR), names not matching ``S###``
    (WARN), a recording in more than one category folder (ERROR), only in ``All/`` (WARN), not in
    ``All/`` (INFO), a category copy whose content differs from its ``All/`` copy (ERROR), and
    files with identical content (md5) for two different participants (ERROR).
    """
    for r in files[files["problem"].ne("")].itertuples():
        F.add(Severity.ERROR, "BAD_FILE", r.subject_id, modality=r.modality, detail=f"{r.folder}: {r.problem}")
    for r in files[~files["subject_id"].str.fullmatch(r"S\d{3}")].itertuples():
        F.add(Severity.WARN, "BAD_FILENAME", r.subject_id, modality=r.modality, detail=str(r.path))

    for (mod, sid), g in files.groupby(["modality", "subject_id"]):
        cats = g.loc[g["folder"].ne("All"), "folder"].tolist()
        all_hash = g.loc[g["folder"].eq("All"), "hash"]
        if len(cats) > 1:
            F.add(Severity.ERROR, "MULTIPLE_CATEGORIES", sid, modality=mod, detail="; ".join(cats))
        if not cats:
            F.add(
                Severity.WARN, "ONLY_IN_ALL", sid, modality=mod, detail="not in any category folder - category unknown"
            )
        if all_hash.empty:
            F.add(Severity.INFO, "NOT_IN_ALL", sid, modality=mod, detail="file only in the category folder")
        elif (g.loc[g["folder"].ne("All"), "hash"] != all_hash.iloc[0]).any():
            F.add(
                Severity.ERROR,
                "ALL_DIFFERS_FROM_CATEGORY",
                sid,
                modality=mod,
                detail="the All/ file has different content than the category file",
            )

    # the same data under two different participants (whole-file comparison)
    for (mod, _hash), g in files[files["hash"].ne("")].groupby(["modality", "hash"]):
        for a, b in combinations(sorted(g["subject_id"].unique()), 2):
            F.add(
                Severity.ERROR,
                "IDENTICAL_FILE_ACROSS_SUBJECTS",
                a,
                modality=mod,
                other=b,
                detail="files with identical content for two participants",
            )


def subject_table(survey: pd.DataFrame, files: pd.DataFrame) -> pd.DataFrame:
    """Master table: survey (first answer of each ID) + recordings of both modalities."""
    table = survey.dropna(subset=["subject_id"]).drop_duplicates("subject_id").drop(columns="excel_row")
    ok = files[files["problem"].eq("")]
    for mod in MODALITIES:
        f = ok[ok["modality"] == mod]
        per_subject = (
            f.groupby("subject_id")
            .agg(
                category=("category", lambda s: "; ".join(s.dropna()) or None),
                in_all=("folder", lambda s: s.eq("All").any()),
            )
            .add_prefix(f"{mod}_")
            .reset_index()
        )
        table = table.merge(per_subject, on="subject_id", how="outer")
        table[f"has_{mod}"] = table[f"{mod}_in_all"].notna()
    table["in_survey"] = table["subject_id"].isin(survey["subject_id"])
    table["pain_type"] = table["eeg_category"].fillna(table["watch_category"])
    return table.sort_values("subject_id").reset_index(drop=True)


def check_ids(table: pd.DataFrame, F: Findings) -> None:
    """Findings about participant IDs across sources: recording without a survey answer (ERROR),
    survey answer without a recording (WARN; INFO for abdominal pain, which has no recordings by design),
    different category of the EEG and watch files (ERROR), folder category not among the survey pain
    types (ERROR).
    """
    for r in table.itertuples():
        survey_types = [t for t in str(r.pain_type_survey).split("; ") if t] if r.in_survey else []
        only_abdominal = survey_types == [PainType.ABDOMINAL.value]
        if not r.in_survey:
            F.add(Severity.ERROR, "NOT_IN_SURVEY", r.subject_id, detail="recording without a survey answer")
        for mod in MODALITIES:
            if r.in_survey and not getattr(r, f"has_{mod}"):
                F.add(
                    Severity.INFO if only_abdominal else Severity.WARN,
                    f"NO_{mod.upper()}",
                    r.subject_id,
                    modality=mod,
                    detail="abdominal pain: no recordings by design" if only_abdominal else "no file",
                )
        if pd.notna(r.eeg_category) and pd.notna(r.watch_category) and r.eeg_category != r.watch_category:
            F.add(
                Severity.ERROR,
                "CATEGORY_EEG_VS_WATCH",
                r.subject_id,
                detail=f"EEG: {r.eeg_category}, watch: {r.watch_category}",
            )
        if r.in_survey and pd.notna(r.pain_type) and r.pain_type not in survey_types:
            F.add(
                Severity.ERROR,
                "CATEGORY_VS_SURVEY",
                r.subject_id,
                detail=f"folder: {r.pain_type}, survey: {r.pain_type_survey or '(none)'}",
            )
