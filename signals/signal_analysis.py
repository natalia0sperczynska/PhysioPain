"""Descriptive statistics for signals and features (no smoothing - only aggregation).

Functions::

    time_seconds(df)                      time axis in seconds
    bin_by_subject / group_stats          group mean +- SD over time (group plots)
    describe_signal / describe_group      summary tables of raw signals
    display_stats(table, caption)         show a table under a plot (Jupyter)
    recording_overview(df, columns)       n samples, duration and % NaN per subject
    describe_features(features, ...)      summary of extracted features (optionally per group)
    flag_outliers(features, columns)      participants outside the Tukey fences (to inspect, not to delete)
    compare_groups(features, columns)     Mann-Whitney / Kruskal-Wallis per feature with FDR (Benjamini-Hochberg)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy import stats

from utilis.definitions import SUBJECT_COL


def time_seconds(df: pd.DataFrame) -> pd.Series:
    """Time axis in seconds (Time_sec -> Time_min*60 -> time -> sample index)."""
    if "Time_sec" in df.columns:
        return df["Time_sec"].astype(float)
    if "Time_min" in df.columns:
        return df["Time_min"].astype(float) * 60.0
    if "time" in df.columns:
        return df["time"].astype(float)
    return pd.Series(np.arange(len(df), dtype=float), index=df.index)


def bin_by_subject(
    df: pd.DataFrame,
    col: str,
    bin_sec: float = 1.0,
    subject_col: str = SUBJECT_COL,
    agg: str = "mean",
) -> pd.DataFrame:
    """Put every subject on a common time grid (bins of ``bin_sec`` seconds).

    Each subject counts once per bin, so group mean/SD are computed across
    subjects. Returns columns: subject, t (s), t_min, v.
    """
    data = pd.DataFrame(
        {
            "subject": df[subject_col].to_numpy(),
            "t": np.floor(time_seconds(df).to_numpy() / bin_sec) * bin_sec,
            "v": df[col].to_numpy(dtype=float),
        }
    )
    binned = data.groupby(["subject", "t"], sort=True)["v"].agg(agg).reset_index()
    binned["t_min"] = binned["t"] / 60.0
    return binned[["subject", "t", "t_min", "v"]]


def group_stats(binned: pd.DataFrame, min_n: int = 3) -> pd.DataFrame:
    """Mean and SD across subjects per time bin (+ lower/upper = mean ∓ SD).

    Bins where fewer than ``min_n`` subjects still have data (recordings differ
    in length) are dropped; use min_n=1 to keep everything.
    """
    out = binned.groupby("t")["v"].agg(mean="mean", std="std", n="count").reset_index()
    out["std"] = out["std"].fillna(0.0)
    out["lower"] = out["mean"] - out["std"]
    out["upper"] = out["mean"] + out["std"]
    out["t_min"] = out["t"] / 60.0
    if binned["subject"].nunique() >= min_n:
        out = out[out["n"] >= min_n].reset_index(drop=True)
    return out


def describe_signal(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Summary of one subject: one row per signal."""
    rows = {}
    for c in columns:
        s = df[c].dropna()
        mean = s.mean()
        rows[c] = {
            "mean": mean,
            "SD": s.std(),
            "CV [%]": 100 * s.std() / mean if mean else np.nan,
            "min": s.min(),
            "Q1": s.quantile(0.25),
            "median": s.median(),
            "Q3": s.quantile(0.75),
            "max": s.max(),
        }
    return pd.DataFrame(rows).T


def describe_group(
    df: pd.DataFrame,
    columns: Sequence[str],
    subject_col: str = SUBJECT_COL,
    bin_sec: float = 1.0,
    min_n: int = 3,
) -> pd.DataFrame:
    """Summary of a group: one row per signal.

    Level statistics use one value per subject (the subject's mean), so subjects
    with longer recordings do not dominate.
    """
    rows = {}
    for c in columns:
        per_sub = df.groupby(subject_col)[c].agg(["mean", "std", "min", "max"])
        gs = group_stats(bin_by_subject(df, c, bin_sec, subject_col), min_n)
        rows[c] = {
            "N subjects": len(per_sub),
            "group mean": per_sub["mean"].mean(),
            "SD between subjects": per_sub["mean"].std(),
            "median of subject means": per_sub["mean"].median(),
            "mean within-subject SD": per_sub["std"].mean(),
            "min": per_sub["min"].min(),
            "max": per_sub["max"].max(),
            "peak of group mean [min]": gs.loc[gs["mean"].idxmax(), "t_min"] if len(gs) else np.nan,
            "trough of group mean [min]": gs.loc[gs["mean"].idxmin(), "t_min"] if len(gs) else np.nan,
        }
    return pd.DataFrame(rows).T


def display_stats(table: pd.DataFrame, caption: str | None = None, precision: int = 3) -> None:
    """Show a stats table under a plot (Jupyter); falls back to print()."""
    table = table.round(precision)
    try:
        from IPython.display import Markdown, display

        if caption:
            display(Markdown(f"**{caption}**"))
        display(table)
    except ImportError:
        if caption:
            print(caption)
        print(table.to_string())


def recording_overview(df: pd.DataFrame, columns: Sequence[str], subject_col: str = SUBJECT_COL) -> pd.DataFrame:
    """One row per subject: n samples, duration [min], % NaN per column.
    Use it BEFORE feature extraction to see who has short / gappy recordings."""
    rows = {}
    for sid, g in df.groupby(subject_col, sort=False):
        t = time_seconds(g)
        row = {"n samples": len(g), "duration [min]": (t.max() - t.min()) / 60.0}
        for c in columns:
            row[f"{c} NaN [%]"] = 100.0 * g[c].isna().mean()
        rows[sid] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = subject_col
    return out


def _feature_summary(s: pd.Series) -> dict[str, float]:
    s = pd.to_numeric(s, errors="coerce")
    v = s.dropna()
    q1, q3 = v.quantile([0.25, 0.75]).tolist() if len(v) else (np.nan, np.nan)
    iqr = q3 - q1
    n_out = int(((v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)).sum()) if len(v) else 0
    return {
        "N": len(v),
        "missing": int(s.isna().sum()),
        "mean": v.mean(),
        "SD": v.std(),
        "median": v.median(),
        "Q1": q1,
        "Q3": q3,
        "min": v.min(),
        "max": v.max(),
        "outliers (IQR)": n_out,
    }


def describe_features(
    features: pd.DataFrame, columns: Sequence[str] | None = None, by: str | None = None
) -> pd.DataFrame:
    """Summary of extracted features (one row per feature, or per group x feature
    when ``by`` e.g. 'pain_type'). 'missing' = subjects where the feature is NaN."""
    if columns is None:
        columns = [c for c in features.select_dtypes("number").columns if c != by]
    if by is None:
        return pd.DataFrame({c: _feature_summary(features[c]) for c in columns}).T
    rows = {(g, c): _feature_summary(sub[c]) for g, sub in features.groupby(by, sort=False) for c in columns}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=[by, "feature"])
    return out


def flag_outliers(
    features: pd.DataFrame, columns: Sequence[str], id_col: str = SUBJECT_COL, k: float = 1.5
) -> pd.DataFrame:
    """Subjects outside the Tukey fences [Q1-k*IQR, Q3+k*IQR] - a list to LOOK AT
    (plot them), not to delete automatically."""
    rows = []
    for c in columns:
        s = pd.to_numeric(features[c], errors="coerce")
        q1, q3 = s.quantile([0.25, 0.75]).tolist()
        lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
        for i in features.index[(s < lo) | (s > hi)]:
            rows.append(
                {id_col: features.at[i, id_col], "feature": c, "value": s[i], "lower fence": lo, "upper fence": hi}
            )
    return pd.DataFrame(rows, columns=[id_col, "feature", "value", "lower fence", "upper fence"])


def _bh_fdr(p: ArrayLike) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    m = ~np.isnan(p)
    pv = p[m]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv)
    ranked = np.minimum.accumulate((pv[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    out[m] = q
    return out


def compare_groups(
    features: pd.DataFrame, columns: Sequence[str], group_col: str = "pain_type", min_per_group: int = 3
) -> pd.DataFrame:
    """Non-parametric group comparison per feature (exploratory, small N).

    2 groups: Mann-Whitney U + rank-biserial r (>0 = first group larger).
    >2 groups: Kruskal-Wallis + eta^2_H.  q = Benjamini-Hochberg FDR over the features."""
    names = list(features[group_col].dropna().unique())
    rows = []
    for c in columns:
        samples = [
            pd.to_numeric(features.loc[features[group_col] == g, c], errors="coerce").dropna().to_numpy() for g in names
        ]
        row = {
            "feature": c,
            **{f"n [{g}]": len(s) for g, s in zip(names, samples)},
            **{f"median [{g}]": (np.median(s) if len(s) else np.nan) for g, s in zip(names, samples)},
            "test": np.nan,
            "statistic": np.nan,
            "p": np.nan,
            "effect size": np.nan,
        }
        if len(names) >= 2 and all(len(s) >= min_per_group for s in samples):
            if len(names) == 2:
                u, p = stats.mannwhitneyu(samples[0], samples[1], alternative="two-sided")
                row.update(
                    test="Mann-Whitney U",
                    statistic=u,
                    p=p,
                    **{"effect size": 2 * u / (len(samples[0]) * len(samples[1])) - 1},
                )
            else:
                h, p = stats.kruskal(*samples)
                n, k = sum(len(s) for s in samples), len(samples)
                row.update(test="Kruskal-Wallis", statistic=h, p=p, **{"effect size": (h - k + 1) / (n - k)})
        rows.append(row)
    out = pd.DataFrame(rows).set_index("feature")
    out["q (FDR)"] = _bh_fdr(out["p"].to_numpy())
    return out
