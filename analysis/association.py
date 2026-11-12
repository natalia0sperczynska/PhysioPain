"""Step 5: associations between declared pain and physiological features (one row per participant).

Every test is run twice::

    unadjusted  binary pain variable  -> Mann-Whitney U, effect = Cliff's delta (> 0: higher with pain)
                ordinal pain variable -> Spearman rho
    adjusted    partial Spearman correlation controlling for the covariate set of the feature's
                modality (EEG: primary; E4: primary_watch), complete cases only

Tests, effect sizes, p-values and FDR come from established libraries::

    pingouin         corr, partial_corr, mwu (p-value), kruskal, multicomp (FDR)
    scikit-posthocs  posthoc_dunn (Holm)

Own code only where no library function exists or a library is ambiguous: Cliff's delta (computed
from its definition, because the sign of pingouin's RBC differs between pingouin versions) and the
vectorised percentile bootstrap of the 95 % confidence intervals (stratified by group for the binary
comparisons; for the adjusted value the covariate regression is re-fitted in every resample).

FDR (Benjamini-Hochberg) within each family::

    confirmatory  6 features x (pain_group, PPI_Score)        hypotheses fixed in config_analysis.yaml
    exploratory   every other feature x pain-variable pair
    sensitivity   confirmatory family re-run on a variant (current pain, women only, extra covariate)

Pain types: Kruskal-Wallis across the four categories, Dunn post-hoc tests (Holm).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pingouin as pg
import scikit_posthocs as sp
from numpy.typing import ArrayLike
from scipy.stats import rankdata

from signals.feature_extraction import ALL_FEATURES, CONFIRMATORY
from survey.covariates import covariate_sets, is_binary, load_covariates
from utilis import dataset_loader as dl
from utilis.definitions import ANALYSIS_DIR, FEATURES_FILE, NO_PAIN_FIRST_ORDER, PAIN_VARIABLES_FILE

RESULTS_DIR = ANALYSIS_DIR  # old name, kept for existing imports
PAIN_TYPES = list(NO_PAIN_FIRST_ORDER)  # No pain, Headache, Back/neck/waist pain, Menstrual pain


# --------------------------------------------------------------------------- #
# Configuration and data
# --------------------------------------------------------------------------- #
def stats_config() -> dict[str, Any]:
    """Loads ``config/config_analysis.yaml`` and checks that its hypotheses are exactly the
    features of :data:`signals.feature_extraction.CONFIRMATORY`.

    Raises
    ------
    ValueError
        If the two lists of confirmatory features differ.
    """
    cfg = dl.load_stats_config()
    hyp = cfg["confirmatory"]["hypotheses"]
    if set(hyp) != set(CONFIRMATORY):
        raise ValueError(
            f"config_analysis.yaml hypotheses {sorted(hyp)} differ from CONFIRMATORY {sorted(CONFIRMATORY)}"
        )
    return cfg


def feature_sets(cfg: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """{'confirmatory': [...], 'exploratory': [...]} (exploratory = all other tested features)."""
    cfg = cfg or stats_config()
    conf = list(cfg["confirmatory"]["hypotheses"])
    skip = set(conf) | set(cfg["exploratory"]["exclude_features"])
    return {"confirmatory": conf, "exploratory": [f for f in ALL_FEATURES if f not in skip]}


def analysis_table() -> pd.DataFrame:
    """Pain variables (step 2) + features (step 3) + covariates (step 4), one row per participant."""
    pain = pd.read_csv(PAIN_VARIABLES_FILE)
    feats = pd.read_csv(FEATURES_FILE).drop(columns=["pain_type"], errors="ignore")
    cov = load_covariates()
    # pain type / group / age come from the pain table and acc_motion_pct from the features
    cov = cov.drop(columns=[c for c in cov if c != "subject_id" and (c in pain or c in feats)])
    return pain.merge(feats, on="subject_id", how="left").merge(cov, on="subject_id", how="left")


def modality(feature: str) -> str:
    """``'eeg'`` for features starting with ``eeg_``, otherwise ``'watch'`` (Empatica E4)."""
    return "eeg" if feature.startswith("eeg_") else "watch"


def covariates_for(
    feature: str,
    cfg: dict[str, Any],
    extra: Sequence[str] = (),
    drop: Sequence[str] = (),
    *,
    sets: dict[str, list[str]] | None = None,
) -> list[str]:
    """Covariate list used to adjust ``feature``.

    The set name comes from ``cfg['covariates'][modality]`` (EEG: ``primary``, E4: ``primary_watch``,
    see :func:`survey.covariates.covariate_sets`); ``extra`` covariates are appended and ``drop`` ones removed.
    ``sets``: the result of ``covariate_sets()`` when the caller already has it (default: read the config).
    """
    sets = sets if sets is not None else covariate_sets()
    covs = sets[cfg["covariates"][modality(feature)]] + list(extra)
    return [c for c in covs if c not in drop]


def _value(res: pd.DataFrame, name: str) -> float:
    """One value of a pingouin result table; pingouin >= 0.7 writes 'p_val', older versions 'p-val'."""
    col = name if name in res else name.replace("_", "-")
    return float(res[col].iloc[0])


def fdr_bh(p: ArrayLike) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q); NaN stays NaN (pingouin.multicomp)."""
    p = np.asarray(p, float)
    return pg.multicomp(p, method="fdr_bh")[1] if np.isfinite(p).any() else p


# --------------------------------------------------------------------------- #
# Bootstrap (vectorised: B resamples at once)
# --------------------------------------------------------------------------- #
def _rowcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation of every row of a with the same row of b (NaN when a row is constant)."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (a * b).sum(axis=1) / den, np.nan)


def _ci(values: np.ndarray) -> tuple[float, float]:
    v = values[np.isfinite(values)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def boot_spearman(x: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile bootstrap 95 % CI of Spearman's rho.

    ``n_boot`` resamples of the participants (pairs kept together); rho is recomputed in each.
    """
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    return _ci(_rowcorr(rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)))


def _resample_idx(n: int, n_boot: int, rng: np.random.Generator, strata: np.ndarray | None = None) -> np.ndarray:
    """(n_boot, n) indices drawn with replacement; within each stratum when ``strata`` is given,
    so that every resample keeps the group sizes."""
    if strata is None:
        return rng.integers(0, n, (n_boot, n))
    parts = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    return np.concatenate([p[rng.integers(0, len(p), (n_boot, len(p)))] for p in parts], axis=1)


def boot_partial(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, n_boot: int, rng: np.random.Generator, strata: np.ndarray | None = None
) -> tuple[float, float]:
    """CI of the partial Spearman correlation (ranks -> residuals of a regression on the covariate
    ranks -> correlation of the residuals, as pingouin.partial_corr), re-fitted in every resample."""
    data = np.column_stack([x, y, z])
    idx = _resample_idx(len(x), n_boot, rng, strata)
    r = rankdata(data[idx], axis=1)  # (B, n, 2 + k)
    design = np.concatenate([np.ones((*r.shape[:2], 1)), r[:, :, 2:]], axis=2)
    beta = np.linalg.pinv(design) @ r[:, :, :2]  # least squares, batched
    resid = r[:, :, :2] - design @ beta
    return _ci(_rowcorr(resid[:, :, 0], resid[:, :, 1]))


def cliffs_delta(x1: np.ndarray, x0: np.ndarray) -> float:
    r"""Cliff's delta over all pairs (x1: pain, x0: no pain); > 0 = higher with pain.

    .. math:: \delta = \frac{1}{n_1 n_0}\sum_{i=1}^{n_1}\sum_{j=1}^{n_0} \operatorname{sign}(x_{1i} - x_{0j})
              = P(X_1 > X_0) - P(X_1 < X_0)

    See :ref:`f-cliff`.
    """
    return float(np.sign(x1[:, None] - x0[None, :]).mean())


def boot_cliffs_delta(x1: np.ndarray, x0: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    r"""Stratified percentile bootstrap 95 % CI of Cliff's delta.

    Both groups are resampled separately (group sizes fixed); in each resample delta is computed from
    the Mann-Whitney U of the pain group, :math:`\delta = 2U_1/(n_1 n_0) - 1`.
    """
    n1, n0 = len(x1), len(x0)
    s = np.concatenate([x1[rng.integers(0, n1, (n_boot, n1))], x0[rng.integers(0, n0, (n_boot, n0))]], axis=1)
    u = rankdata(s, axis=1)[:, :n1].sum(axis=1) - n1 * (n1 + 1) / 2
    return _ci(2 * u / (n1 * n0) - 1)


# --------------------------------------------------------------------------- #
# One feature x one pain variable
# --------------------------------------------------------------------------- #
def _unadjusted_binary(
    x: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator, min_group_n: int
) -> dict[str, Any]:
    """Pain (y == 1) vs no pain (y == 0): Mann-Whitney U p-value, Cliff's delta and its bootstrap CI."""
    x1, x0 = x[y == 1], x[y == 0]
    out: dict[str, Any] = {
        "test": "Mann-Whitney U / Cliff's delta",
        "n_no_pain": len(x0),
        "n_pain": len(x1),
        "median_no_pain": np.median(x0) if len(x0) else np.nan,
        "median_pain": np.median(x1) if len(x1) else np.nan,
    }
    if min(len(x0), len(x1)) >= min_group_n:
        out["effect"] = cliffs_delta(x1, x0)  # > 0: higher with pain
        out["p"] = _value(pg.mwu(x1, x0, alternative="two-sided"), "p_val")
        out["ci_low"], out["ci_high"] = boot_cliffs_delta(x1, x0, n_boot, rng)
    return out


def _unadjusted_spearman(x: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    """Ordinal pain variable: Spearman rho, its p-value and bootstrap CI (needs >= 10 pairs, no constant)."""
    out: dict[str, Any] = {"test": "Spearman rho"}
    if len(x) >= 10 and np.unique(x).size > 1 and np.unique(y).size > 1:
        res = pg.corr(x, y, method="spearman")
        out["effect"], out["p"] = _value(res, "r"), _value(res, "p_val")
        out["ci_low"], out["ci_high"] = boot_spearman(x, y, n_boot, rng)
    return out


def _adjusted(
    df: pd.DataFrame,
    feature: str,
    pain_var: str,
    covars: Sequence[str],
    binary: bool,
    n_boot: int,
    rng: np.random.Generator,
    min_group_n: int,
) -> dict[str, Any]:
    """Partial Spearman correlation controlling for ``covars`` (complete cases) and its bootstrap CI."""
    covars = [c for c in covars if c in df and df[c].nunique() > 1]
    cc = df[[feature, pain_var, *covars]].dropna()
    out: dict[str, Any] = {"covariates": ", ".join(covars), "k": len(covars), "n_adj": len(cc)}
    ok = len(cc) - 2 - len(covars) >= 3 and cc[feature].nunique() > 1 and cc[pain_var].nunique() > 1
    if binary:  # the same minimum group size as the unadjusted comparison
        ok = ok and cc[pain_var].value_counts().min() >= min_group_n
    if ok:
        res = (
            pg.partial_corr(cc, x=feature, y=pain_var, covar=covars, method="spearman")
            if covars
            else pg.corr(cc[feature], cc[pain_var], method="spearman")
        )
        out["effect_adj"], out["p_adj"] = _value(res, "r"), _value(res, "p_val")
        out["ci_adj_low"], out["ci_adj_high"] = boot_partial(
            cc[feature].to_numpy(float),
            cc[pain_var].to_numpy(float),
            cc[covars].to_numpy(float),
            n_boot,
            rng,
            strata=cc[pain_var].to_numpy() if binary else None,
        )
    return out


def test_pair(
    df: pd.DataFrame,
    feature: str,
    pain_var: str,
    covars: Sequence[str],
    n_boot: int,
    rng: np.random.Generator,
    min_group_n: int = 5,
) -> dict[str, Any]:
    """Unadjusted and adjusted association of one feature with one pain variable.

    The bootstrap draws from ``rng`` in a fixed order (unadjusted CI first, then adjusted CI), so a
    family run with the same seed always reproduces the same intervals.
    """
    d = df[[feature, pain_var]].dropna()
    x, y = d[feature].to_numpy(float), d[pain_var].to_numpy(float)
    row = {"feature": feature, "pain_variable": pain_var, "modality": modality(feature), "n": len(d)}

    binary = is_binary(df[pain_var])
    if binary:
        row.update(_unadjusted_binary(x, y, n_boot, rng, min_group_n))
    else:
        row.update(_unadjusted_spearman(x, y, n_boot, rng))
    row.update(_adjusted(df, feature, pain_var, covars, binary, n_boot, rng, min_group_n))
    return row


COLUMNS = [
    "feature",
    "pain_variable",
    "modality",
    "test",
    "n",
    "n_no_pain",
    "n_pain",
    "median_no_pain",
    "median_pain",
    "effect",
    "ci_low",
    "ci_high",
    "p",
    "q",
    "n_adj",
    "k",
    "effect_adj",
    "ci_adj_low",
    "ci_adj_high",
    "p_adj",
    "q_adj",
    "covariates",
]


def run_family(
    df: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    cfg: dict[str, Any],
    extra: dict[str, list[str]] | None = None,
    drop: Sequence[str] = (),
    seed_offset: int = 0,
) -> pd.DataFrame:
    """Tests all (feature, pain variable) pairs; q / q_adj = BH-FDR within this family.

    extra: {covariate: [features]} added to those features' covariate sets.
    """
    rng = np.random.default_rng(cfg["seed"] + seed_offset)
    extra = extra or {}
    sets = covariate_sets()  # read the covariate sets once per family, not once per test
    rows = []
    for feature, pain_var in pairs:
        add = [c for c, feats in extra.items() if feature in feats]
        rows.append(
            test_pair(
                df,
                feature,
                pain_var,
                covariates_for(feature, cfg, add, drop, sets=sets),
                cfg["n_boot"],
                rng,
                cfg["min_group_n"],
            )
        )
    out = pd.DataFrame(rows).reindex(columns=COLUMNS)
    out["q"] = fdr_bh(out["p"].to_numpy(float))
    out["q_adj"] = fdr_bh(out["p_adj"].to_numpy(float))
    return out


def confirmatory(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """The 12 pre-specified tests, with the expected direction and whether the result matches it."""
    cfg = cfg or stats_config()
    hyp = cfg["confirmatory"]["hypotheses"]
    pairs = [(f, p) for p in cfg["confirmatory"]["pain_variables"] for f in hyp]
    out = run_family(df, pairs, cfg)
    out.insert(3, "expected", out["feature"].map(hyp).map({1: "higher", -1: "lower"}))
    same = np.sign(out["effect"]) == out["feature"].map(hyp)
    out.insert(4, "direction_as_expected", same.where(out["effect"].notna()))
    return out


def exploratory(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Exploratory family: every feature x pain-variable pair of ``config_analysis.yaml`` that is
    not confirmatory; BH-FDR within this family. Same columns as :func:`run_family`.
    """
    cfg = cfg or stats_config()
    fs = feature_sets(cfg)
    conf_pairs = {(f, p) for f in fs["confirmatory"] for p in cfg["confirmatory"]["pain_variables"]}
    pairs = [
        (f, p)
        for p in cfg["exploratory"]["pain_variables"]
        for f in fs["confirmatory"] + fs["exploratory"]
        if (f, p) not in conf_pairs
    ]
    return run_family(df, pairs, cfg, seed_offset=1)


def sensitivity(df: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Confirmatory family re-run on each variant from the config; column ``analysis`` names it."""
    cfg = cfg or stats_config()
    sens, hyp = cfg["sensitivity"], list(cfg["confirmatory"]["hypotheses"])
    pain_vars = cfg["confirmatory"]["pain_variables"]
    runs: list[tuple[str, pd.DataFrame, list[tuple[str, str]], dict[str, list[str]], tuple[str, ...]]] = []
    if sens.get("pain_now"):
        runs.append(("current pain (pain_now)", df, [(f, "pain_now") for f in hyp], {}, ()))
    if sens.get("women_only"):
        runs.append(("women only", df[df["female"] == 1], [(f, p) for p in pain_vars for f in hyp], {}, ("female",)))
    for cov, feats in (sens.get("extra_covariates") or {}).items():
        runs.append((f"+ {cov}", df, [(f, p) for p in pain_vars for f in feats], {cov: feats}, ()))
    tables = []
    for i, (name, d, pairs, extra, drop) in enumerate(runs):
        t = run_family(d, pairs, cfg, extra=extra, drop=drop, seed_offset=10 + i)
        t.insert(0, "analysis", name)
        tables.append(t)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


# --------------------------------------------------------------------------- #
# Pain types (4 groups)
# --------------------------------------------------------------------------- #
def dunn_test(
    df: pd.DataFrame, feature: str, group: str = "pain_type", order: Sequence[str] = PAIN_TYPES
) -> pd.DataFrame:
    """Dunn's pairwise post-hoc test after Kruskal-Wallis (scikit-posthocs; tie-corrected), raw and
    Holm-adjusted p, as one row per pair with the group sizes and medians."""
    d = df[[feature, group]].dropna()
    raw = sp.posthoc_dunn(d, val_col=feature, group_col=group)
    holm = sp.posthoc_dunn(d, val_col=feature, group_col=group, p_adjust="holm")
    stats_g = d.groupby(group)[feature].agg(["size", "median"])
    groups = [o for o in order if o in raw.index]
    rows = [
        {
            "feature": feature,
            "group_1": a,
            "group_2": b,
            "n_1": stats_g.at[a, "size"],
            "n_2": stats_g.at[b, "size"],
            "median_1": stats_g.at[a, "median"],
            "median_2": stats_g.at[b, "median"],
            "p": raw.at[a, b],
            "p_holm": holm.at[a, b],
        }
        for a, b in combinations(groups, 2)
    ]
    return pd.DataFrame(rows)


def compare_pain_types(
    df: pd.DataFrame, features: Sequence[str], group: str = "pain_type", min_group_n: int = 5
) -> pd.DataFrame:
    """Kruskal-Wallis per feature: medians per type, H, p, eta^2_H, q (FDR over the features)."""
    rows = []
    for f in features:
        d = df[[f, group]].dropna()
        samples = {t: d.loc[d[group] == t, f].to_numpy(float) for t in PAIN_TYPES}
        row = {
            "feature": f,
            **{f"n [{t}]": len(s) for t, s in samples.items()},
            **{f"median [{t}]": np.median(s) if len(s) else np.nan for t, s in samples.items()},
        }
        used = [t for t, s in samples.items() if len(s) >= min_group_n]
        if len(used) >= 2:
            res = pg.kruskal(d[d[group].isin(used)], dv=f, between=group)
            h, n, k = _value(res, "H"), int(d[group].isin(used).sum()), len(used)
            # eta^2_H can be slightly negative when H < k - 1 (no effect); reported as 0
            row.update(H=h, p=_value(res, "p_unc"), eta2_H=max(0.0, (h - k + 1) / (n - k)))
        rows.append(row)
    out = pd.DataFrame(rows)
    out["q"] = fdr_bh(out["p"].to_numpy(float))
    return out


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def save_results(tables: dict[str, pd.DataFrame], folder: Path = ANALYSIS_DIR) -> list[Path]:
    """Writes every table of ``tables`` to ``folder/<name>.csv`` (UTF-8 with BOM for Excel) and
    returns the paths.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, t in tables.items():
        path = folder / f"{name}.csv"
        t.to_csv(path, index=False, encoding="utf-8-sig")
        paths.append(path)
    return paths


def summary_table(results: pd.DataFrame, digits: int = 2) -> pd.DataFrame:
    """Compact thesis table: effect [95 % CI], p, q, unadjusted and adjusted."""

    def fmt(e: float, lo: float, hi: float) -> str:
        return "" if pd.isna(e) else f"{e:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"

    out = pd.DataFrame(
        {
            "feature": results["feature"],
            "pain variable": results["pain_variable"],
            "n": results["n"],
            "effect [95% CI]": [fmt(*v) for v in results[["effect", "ci_low", "ci_high"]].to_numpy()],
            "p": results["p"].round(3),
            "q": results["q"].round(3),
            "n adj": results["n_adj"],
            "adjusted [95% CI]": [fmt(*v) for v in results[["effect_adj", "ci_adj_low", "ci_adj_high"]].to_numpy()],
            "p adj": results["p_adj"].round(3),
            "q adj": results["q_adj"].round(3),
        }
    )
    if "expected" in results:
        out.insert(2, "expected", results["expected"])
    return out
