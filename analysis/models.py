"""Step 5: models beyond pairwise tests.

Functions::

    ordinal_model     proportional-odds (ordinal logistic) regression: pain level ~ feature + covariates,
                      with a check of the proportional-odds assumption (one logistic model per cut-point)
    cca_permutation   first canonical correlation between the physiological and the pain block
                      (rank-transformed; scikit-learn CCA), p-value from a permutation test (own loop:
                      scikit-learn has no test)
    moderation        does the feature-intensity association differ between pain types? (rank OLS with
                      feature x type interaction, F-test), pain groups only
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.stats import rankdata
from sklearn.cross_decomposition import CCA
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.anova import anova_lm


# --------------------------------------------------------------------------- #
# Ordinal regression
# --------------------------------------------------------------------------- #
def collapse_sparse(y: pd.Series, min_n: int) -> pd.Series:
    """Merges answer levels with fewer than min_n participants into the neighbouring level
    (the highest level downwards, the lowest upwards), so that every level is estimable."""
    y = y.copy()
    while True:
        counts = y.value_counts().sort_index()
        if len(counts) <= 2 or counts.min() >= min_n:
            return y
        lvl = counts.idxmin()
        levels = list(counts.index)
        i = levels.index(lvl)
        target = (
            levels[i - 1]
            if i == len(levels) - 1 or (i > 0 and counts.iloc[i - 1] <= counts.iloc[i + 1])
            else levels[i + 1]
        )
        y[y == lvl] = target


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0


def ordinal_model(
    df: pd.DataFrame, feature: str, outcome: str, covars: Sequence[str], min_n: int = 5
) -> dict[str, Any]:
    """Odds ratio of a higher pain level per 1 SD of the feature, adjusted for ``covars``.

    OR > 1: higher feature values go with higher pain levels. Covariates and the feature are
    standardised. ``po_cutpoints``: feature coefficient of separate logistic models for
    "outcome >= level"; similar values support the proportional-odds assumption.
    """
    covars = [c for c in covars if df[c].nunique() > 1]
    d = df[[outcome, feature, *covars]].dropna()
    y = collapse_sparse(d[outcome], min_n)
    levels = sorted(y.unique())
    design = d[[feature, *covars]].apply(_z)
    out = {"feature": feature, "outcome": outcome, "n": len(d), "levels": len(levels), "k": len(covars)}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = OrderedModel(
                pd.Series(pd.Categorical(y, categories=levels, ordered=True), index=d.index), design, distr="logit"
            ).fit(method="bfgs", disp=False, maxiter=2000)
        b, se = res.params[feature], res.bse[feature]
        out.update(OR=np.exp(b), OR_low=np.exp(b - 1.96 * se), OR_high=np.exp(b + 1.96 * se), p=res.pvalues[feature])
    except Exception as e:  # noqa: BLE001 - report instead of crashing the whole table
        out["error"] = str(e)[:80]
    cut = []
    for lvl in levels[1:]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = sm.Logit((y >= lvl).astype(int), sm.add_constant(design)).fit(disp=False, maxiter=200)
            cut.append(np.exp(r.params[feature]))
        except Exception:  # noqa: BLE001 - separation in one split
            cut.append(np.nan)
    out["po_cutpoints"] = ", ".join(f"≥{lvl:g}: {v:.2f}" for lvl, v in zip(levels[1:], cut))
    return out


# --------------------------------------------------------------------------- #
# Canonical correlation
# --------------------------------------------------------------------------- #
def _first_canonical(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """First canonical correlation and the two canonical variates (scikit-learn CCA)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        u, v = CCA(n_components=1, max_iter=1000).fit_transform(x, y)
    return abs(np.corrcoef(u[:, 0], v[:, 0])[0, 1]), u[:, 0], v[:, 0]


def cca_permutation(
    df: pd.DataFrame, physiology: Sequence[str], pain: Sequence[str], n_perm: int, seed: int = 0
) -> dict[str, Any]:
    """First canonical correlation between two blocks of ranked variables + permutation p-value.

    loadings = correlation of every variable with its block's canonical variate (which variables
    carry the shared dimension). With few participants per variable the canonical correlation is
    inflated by chance; the permutation test accounts for this.
    """
    d = df[[*physiology, *pain]].dropna()
    phys_ranks = rankdata(d[list(physiology)].to_numpy(float), axis=0)
    pain_ranks = rankdata(d[list(pain)].to_numpy(float), axis=0)
    r, u, v = _first_canonical(phys_ranks, pain_ranks)
    rng = np.random.default_rng(seed)
    null = np.array(
        [_first_canonical(phys_ranks, pain_ranks[rng.permutation(len(pain_ranks))])[0] for _ in range(n_perm)]
    )
    load = [
        {"block": "physiology", "variable": c, "loading": np.corrcoef(phys_ranks[:, i], u)[0, 1]}
        for i, c in enumerate(physiology)
    ]
    load += [
        {"block": "pain", "variable": c, "loading": np.corrcoef(pain_ranks[:, i], v)[0, 1]} for i, c in enumerate(pain)
    ]
    loadings = pd.DataFrame(load)
    # the sign of a canonical pair is arbitrary: orient it so that the pain loadings are mostly positive
    if loadings.loc[loadings["block"] == "pain", "loading"].sum() < 0:
        loadings["loading"] *= -1
    return {
        "n": len(d),
        "r1": r,
        "p_perm": (1 + (null >= r).sum()) / (1 + n_perm),
        "null_mean": null.mean(),
        "null_95": np.percentile(null, 95),
        "loadings": loadings,
    }


# --------------------------------------------------------------------------- #
# Moderation by pain type
# --------------------------------------------------------------------------- #
def moderation(
    df: pd.DataFrame, feature: str, outcome: str = "PPI_Score", group: str = "pain_type", min_n: int = 5
) -> dict[str, Any]:
    """Pain groups only: rank(outcome) ~ rank(feature) * type vs without the interaction (F-test),
    plus the Spearman rho within every pain type."""
    d = df.loc[df["pain_group"] == 1, [outcome, feature, group]].dropna()
    d = d[d[group].map(d[group].value_counts()) >= min_n]
    out = {"feature": feature, "n": len(d)}
    for t, g in d.groupby(group):
        out[f"n [{t}]"] = len(g)
        out[f"rho [{t}]"] = (
            stats.spearmanr(g[feature], g[outcome])[0]
            if g[outcome].nunique() > 1 and g[feature].nunique() > 1
            else np.nan
        )
    if d[group].nunique() < 2:
        return out
    r = pd.DataFrame({"y": rankdata(d[outcome]), "x": rankdata(d[feature]), "t": d[group].to_numpy()})
    with warnings.catch_warnings():  # a type with constant pain level makes the design rank-deficient
        warnings.simplefilter("ignore")
        full = smf.ols("y ~ x * C(t)", r).fit()
        reduced = smf.ols("y ~ x + C(t)", r).fit()
        a = anova_lm(reduced, full)
    out.update(F_interaction=a["F"].iloc[1], p_interaction=a["Pr(>F)"].iloc[1])
    return out
