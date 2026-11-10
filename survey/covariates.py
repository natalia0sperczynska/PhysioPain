"""Step 4 of the analysis plan: covariates (potential confounders), one row per participant.

A confounder influences both the declared pain and the physiological signals, so it can
create (or hide) a pain-physiology association. The covariates are coded here and their
relations to pain and to the features are described in ``notebooks/Covariates.ipynb``;
step 5 uses them in partial correlations (``partial_spearman``) and adjusted models.

Sources::

    survey          answers coded with config_survey.yaml -> covariates.survey
    session_hour    local start hour of the E4 recording (audit, session_start_unix + UTC offset);
                    missing (no E4 recording) -> sample median, flagged in session_hour_imputed
    acc_motion_pct  % of seconds with movement (features.csv; for E4 features only)
    age             from the pain table (descriptive only: narrow range)

Sets (``covariates.primary`` / ``watch_only`` / ``secondary`` / ``descriptive``) are fixed in the
config before any pain-feature correlation is computed.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from audit.survey import normalize_id
from utilis import dataset_loader as dl
from utilis.definitions import COVARIATES_FILE, FEATURES_FILE, PAIN_VARIABLES_FILE, SUBJECTS_FILE

# old names, kept for existing imports (FEATURES_FILE is re-exported from utilis.definitions)
OUT_FILE = COVARIATES_FILE
PAIN_FILE = PAIN_VARIABLES_FILE


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def covariate_config() -> dict[str, Any]:
    """Section ``covariates`` of ``config/config_survey.yaml``."""
    return dl.load_survey_config()["covariates"]


def covariate_sets(cfg: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """Covariate sets from the config; ``primary_watch`` = primary + watch_only (for E4 features)."""
    cfg = cfg or covariate_config()
    sets = {k: list(cfg.get(k, [])) for k in ("primary", "watch_only", "secondary", "descriptive")}
    sets["primary_watch"] = sets["primary"] + sets["watch_only"]
    return sets


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def resolve_column(df: pd.DataFrame, name: str) -> str:
    """Survey column whose name equals ``name`` after collapsing whitespace."""
    matches = [c for c in df.columns if _norm(c) == _norm(name)]
    if len(matches) != 1:
        raise KeyError(f"survey column not found (or not unique): {name!r}")
    return matches[0]


# --------------------------------------------------------------------------- #
# Coding
# --------------------------------------------------------------------------- #
def encode_survey(
    survey: pd.DataFrame, spec: dict[str, Any], *, id_col: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(coded covariates with ``subject_id``, table of answers that have no code).

    Every answer must be listed in the config; an unlisted answer becomes NaN and appears
    in the second table, so that changed wording is never coded silently. ``id_col``: the survey's
    ID column (default: ``columns.id`` of ``config/config_survey.yaml``).
    """
    if id_col is None:
        id_col = dl.load_survey_config()["columns"]["id"]
    out = pd.DataFrame({"subject_id": survey[id_col].map(normalize_id)})
    unmapped = []
    for name, s in spec.items():
        raw = survey[resolve_column(survey, s["column"])]
        out[name] = raw.map(s["codes"]).astype(float)
        bad = raw[raw.notna() & out[name].isna()]
        unmapped += [{"covariate": name, "answer": v, "n": n} for v, n in bad.value_counts().items()]
    return out.drop_duplicates("subject_id"), pd.DataFrame(unmapped, columns=["covariate", "answer", "n"])


def session_hour(subjects: pd.DataFrame, utc_offset_h: float) -> pd.Series:
    """Local start hour of the E4 session (e.g. 14.5 = 14:30), indexed by subject_id."""
    t = pd.to_datetime(subjects["session_start_unix"], unit="s", utc=True) + pd.Timedelta(hours=utc_offset_h)
    hour = t.dt.hour + t.dt.minute / 60
    return pd.Series(hour.to_numpy(), index=subjects["subject_id"], name="session_hour")


def build_covariate_table(
    language: str = "en",
    pain_path: Path = PAIN_VARIABLES_FILE,
    features_path: Path = FEATURES_FILE,
    subjects_path: Path = SUBJECTS_FILE,
    *,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(covariate table of the analysis sample, unmapped answers).

    Rows = participants of the pain table (step 2), so the covariates align with the pain
    variables and the features. ``cfg``: the survey config (default: ``config/config_survey.yaml``).
    """
    survey_cfg = cfg if cfg is not None else dl.load_survey_config()
    cfg = survey_cfg["covariates"]
    pain = pd.read_csv(pain_path)
    coded, unmapped = encode_survey(dl.load_survey(language), cfg["survey"], id_col=survey_cfg["columns"]["id"])

    table = pain[["subject_id", "pain_type", "pain_group", "age"]].merge(coded, on="subject_id", how="left")
    subjects = pd.read_csv(subjects_path)
    table["session_hour"] = table["subject_id"].map(session_hour(subjects, cfg["session_utc_offset_h"]))
    # The EEG files have no clock time, so participants without an E4 recording have no session
    # time; it is filled with the sample median (flagged) so that their EEG stays in adjusted analyses.
    table["session_hour_imputed"] = table["session_hour"].isna()
    if cfg.get("impute_session_hour", True):
        table["session_hour"] = table["session_hour"].fillna(table["session_hour"].median())
    if Path(features_path).exists():
        motion = pd.read_csv(features_path).set_index("subject_id")["acc_motion_pct"]
        table["acc_motion_pct"] = table["subject_id"].map(motion)
    return table, unmapped


def save_covariates(df: pd.DataFrame, path: Path = COVARIATES_FILE) -> Path:
    """Writes the covariate table to ``results/covariates.csv`` and returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def load_covariates(path: Path = COVARIATES_FILE) -> pd.DataFrame:
    """Reads ``results/covariates.csv``."""
    return pd.read_csv(path)


# --------------------------------------------------------------------------- #
# Description
# --------------------------------------------------------------------------- #
def is_binary(s: pd.Series) -> bool:
    """True when the non-missing values of ``s`` are only 0 and 1 (e.g. ``female``, ``pain_group``)."""
    return set(s.dropna().unique()) <= {0, 1}


_is_binary = is_binary  # old private name


def describe_by_group(df: pd.DataFrame, covariates: Sequence[str], group: str = "pain_type") -> pd.DataFrame:
    """One row per covariate: n (%) for binary, median [Q1-Q3] otherwise, per group and in total.

    p: chi-square test (binary) or Kruskal-Wallis test (others) across the groups; it describes
    the sample and is NOT used to select covariates.
    """
    groups = list(df[group].dropna().unique())
    rows = []
    for c in covariates:
        s = df[c]
        binary = is_binary(s)
        fmt = (
            (lambda x: f"{int(x.sum())} ({100 * x.mean():.0f}%)")
            if binary
            else (lambda x: f"{x.median():.1f} [{x.quantile(0.25):.1f}-{x.quantile(0.75):.1f}]")
        )
        row: dict[str, Any] = {
            "covariate": c,
            "type": "binary" if binary else "ordinal/continuous",
            "missing": int(s.isna().sum()),
        }
        parts = [df.loc[df[group] == g, c].dropna() for g in groups]
        for g, x in zip(groups, parts):
            row[g] = fmt(x) if len(x) else ""
        row["all"] = fmt(s.dropna())
        try:
            if binary:
                ct = pd.crosstab(df[group], df[c])
                row["p"] = stats.chi2_contingency(ct)[1] if ct.shape[1] == 2 else np.nan
                row["test"] = "chi-square"
            else:
                with warnings.catch_warnings():  # all values tied -> NaN, no warning
                    warnings.simplefilter("ignore", RuntimeWarning)
                    row["p"] = stats.kruskal(*[x for x in parts if len(x)]).pvalue
                row["test"] = "Kruskal-Wallis"
        except ValueError:  # no variance
            row["p"], row["test"] = np.nan, ""
        rows.append(row)
    return pd.DataFrame(rows).set_index("covariate")


def spearman_table(df: pd.DataFrame, rows: Sequence[str], cols: Sequence[str], min_n: int = 10) -> pd.DataFrame:
    """Long table of Spearman correlations (rho, p, n) between every row and column variable."""
    out = []
    for r in rows:
        for c in cols:
            if r == c:
                continue
            d = df[[r, c]].dropna()
            if len(d) < min_n or d[r].nunique() < 2 or d[c].nunique() < 2:
                rho, p = np.nan, np.nan
            else:
                rho, p = stats.spearmanr(d[r], d[c])
            out.append({"variable_1": r, "variable_2": c, "rho": rho, "p": p, "n": len(d)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# Adjustment (used in step 5)
# --------------------------------------------------------------------------- #
def partial_spearman(df: pd.DataFrame, x: str, y: str, covars: Sequence[str]) -> dict[str, float]:
    r"""Partial Spearman correlation of x and y controlling for ``covars`` (complete cases).

    All variables are rank-transformed; x and y ranks are regressed on the covariate ranks
    (least squares with intercept) and the residuals are correlated:

    .. math::

        e_x = R(x) - Z\hat\beta_x,\quad e_y = R(y) - Z\hat\beta_y,\quad
        \rho_{xy\cdot Z} = \operatorname{corr}(e_x, e_y),\quad
        t = \rho\sqrt{\frac{n-2-k}{1-\rho^2}}

    :math:`Z` = intercept + ranks of the :math:`k` covariates; p from the t distribution with
    :math:`n-2-k` degrees of freedom. Identical to ``pingouin.partial_corr(method="spearman")``.
    See :ref:`f-partial`.
    """
    covars = [c for c in covars if c not in (x, y)]
    d = df[[x, y, *covars]].dropna()
    n, k = len(d), len(covars)
    if n - 2 - k < 3:
        return {"rho": np.nan, "p": np.nan, "n": n, "k": k}
    r = d.rank()
    design = np.column_stack([np.ones(n), r[covars].to_numpy()]) if k else np.ones((n, 1))

    def resid(v: np.ndarray) -> np.ndarray:
        return v - design @ np.linalg.lstsq(design, v, rcond=None)[0]

    ex, ey = resid(r[x].to_numpy()), resid(r[y].to_numpy())
    if ex.std() == 0 or ey.std() == 0:
        return {"rho": np.nan, "p": np.nan, "n": n, "k": k}
    rho = float(np.corrcoef(ex, ey)[0, 1])
    dof = n - 2 - k
    t = rho * np.sqrt(dof / max(1e-12, 1 - rho**2))
    return {"rho": rho, "p": float(2 * stats.t.sf(abs(t), dof)), "n": n, "k": k}


if __name__ == "__main__":
    table, unmapped = build_covariate_table()
    print(f"Saved {len(table)} participants to {save_covariates(table)}")
    if len(unmapped):
        print("Answers without a code (set to missing):")
        print(unmapped.to_string(index=False))
