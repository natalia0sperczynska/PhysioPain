"""Step 5: models beyond pairwise tests.

Functions::

    ordinal_model     proportional-odds (ordinal logistic) regression: pain level ~ feature + covariates,
                      with a check of the proportional-odds assumption (one logistic model per cut-point)
    cca_permutation   first canonical correlation between the physiological and the pain block
                      (rank-transformed; scikit-learn CCA), p-value from a permutation test (own loop:
                      scikit-learn has no test)
    composite_index   all features combined: mean of standardised features signed by their expected
                      direction with pain (weights fixed in advance)
    feature_combinations
                      every combination (subset) of the features combined the same way, vs one pain variable
    feature_combinations_data_signs
                      the same with each feature's sign taken from the data, p-values from a permutation
                      test that repeats the sign choice (p_perm per combination, p_max for the best of all)
    moderation        does the feature-intensity association differ between pain types? (rank OLS with
                      feature x type interaction, F-test), pain groups only
    permanova         does the whole feature profile differ between groups? (distance-based, Anderson 2001;
                      pseudo-F with a permutation p-value; no signs or weights needed)
    permanova_table   PERMANOVA for several feature sets x groupings
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.spatial.distance import pdist, squareform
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
        "null": null,  # all permutation values (for plot_null_distributions)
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


# --------------------------------------------------------------------------- #
# Composite index (pre-specified combination of features)
# --------------------------------------------------------------------------- #
def composite_index(df: pd.DataFrame, directions: dict[str, int]) -> pd.Series:
    """Mean of the standardised features, each multiplied by its expected direction with pain.

    .. math:: I_i = \\frac{1}{K}\\sum_{f=1}^{K} s_f \\, \\frac{x_{if} - \\bar{x}_f}{\\mathrm{SD}_f},
              \\qquad s_f = \\pm 1 \\text{ (config hypotheses)}

    Higher index = more of the expected pain pattern. The weights are fixed in advance (+1 / -1),
    not fitted to the pain data, so the index cannot over-fit the way CCA can. Participants
    without every feature get NaN, so all values are averages of the same K features.
    """
    feats = list(directions)
    z = df[feats].apply(lambda s: (s - s.mean()) / s.std())
    return (z * pd.Series(directions)).mean(axis=1, skipna=False)


# --------------------------------------------------------------------------- #
# Every combination of features vs a pain variable
# --------------------------------------------------------------------------- #
def feature_combinations(
    df: pd.DataFrame, directions: dict[str, int], pain_var: str, min_group_n: int = 5
) -> pd.DataFrame:
    """Effect of EVERY combination (subset) of the features, against one pain variable.

    For a subset S the combination is c = mean over f in S of s_f z_f, where z is the z-score of the
    feature and s = +1 / -1 its expected direction with pain (so that features expected to move in
    opposite directions add up instead of cancelling out). Subsets of size 1 are the single features,
    the subset of all features is the composite index. With K features there are 2^K - 1 subsets
    (63 for six). Effect = Cliff's delta (binary pain variable) or Spearman rho (ordinal), as in the
    single-feature tests; > 0 = in the expected direction. q = BH-FDR over all subsets.
    """
    feats = list(directions)
    z = df[feats].apply(lambda s: (s - s.mean()) / s.std()) * pd.Series(directions)
    binary = set(df[pain_var].dropna().unique()) <= {0, 1}
    rows = []
    for k in range(1, len(feats) + 1):
        for subset in combinations(feats, k):
            d = pd.DataFrame({"c": z[list(subset)].mean(axis=1, skipna=False), "y": df[pain_var]}).dropna()
            row = {"pain_variable": pain_var, "k": k, "features": " + ".join(subset), "n": len(d)}
            if binary:
                x1, x0 = d.loc[d["y"] == 1, "c"].to_numpy(), d.loc[d["y"] == 0, "c"].to_numpy()
                if min(len(x1), len(x0)) >= min_group_n:
                    row["effect"] = float(np.sign(x1[:, None] - x0[None, :]).mean())  # Cliff's delta
                    row["p"] = stats.mannwhitneyu(x1, x0, alternative="two-sided").pvalue
            elif len(d) >= 10:
                row["effect"], row["p"] = stats.spearmanr(d["c"], d["y"])
            rows.append(row)
    out = pd.DataFrame(rows)
    ok = out["p"].notna()
    out.loc[ok, "q"] = stats.false_discovery_control(out.loc[ok, "p"], method="bh")
    return out


def _effect(c: np.ndarray, y: np.ndarray, binary: bool) -> float:
    """Cliff's delta (binary y, from the Mann-Whitney U) or Spearman rho of c with y."""
    r = rankdata(c)
    if binary:
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        u = r[y == 1].sum() - n1 * (n1 + 1) / 2
        return 2 * u / (n1 * n0) - 1
    ry = rankdata(y)
    return float(np.corrcoef(r, ry)[0, 1])


def feature_combinations_data_signs(
    df: pd.DataFrame,
    features: Sequence[str],
    pain_var: str,
    n_perm: int,
    seed: int = 0,
    min_group_n: int = 5,
    return_null: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, np.ndarray]:
    """Every combination of features with the SIGN of each feature taken from the data.

    Each feature gets the sign of its own effect on the pain variable (+1 if higher with pain, -1 if
    lower), so no feature cancels another and every combination accumulates the effects. Because the
    signs are chosen after looking at the data, the effect is biased upwards even for pure noise. The
    p-values therefore come from a permutation test that repeats the WHOLE procedure (the pain variable
    is shuffled, the signs are chosen again from the shuffled data, all combinations recomputed)::

        p_perm  share of shuffles in which this combination reaches at least the observed effect
        p_max   share of shuffles in which the BEST of all combinations reaches it (family-wise:
                corrects for picking the best of the 2^K - 1 combinations)

    return_null=True also returns the best effect of every permutation (array of n_perm values).
    """
    feats = list(features)
    d = df[[*feats, pain_var]].dropna(subset=[pain_var])
    y = d[pain_var].to_numpy(float)
    binary = set(np.unique(y)) <= {0, 1}
    z = d[feats].apply(lambda s: (s - s.mean()) / s.std()).to_numpy(float)
    subsets = [s for k in range(1, len(feats) + 1) for s in combinations(range(len(feats)), k)]
    valid = [np.isfinite(z[:, list(s)]).all(axis=1) for s in subsets]
    usable = [v.sum() >= 10 and (not binary or min((y[v] == 1).sum(), (y[v] == 0).sum()) >= min_group_n) for v in valid]

    def run(yy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        signs = np.array(
            [
                np.sign(_effect(z[ok, f], yy[ok], binary)) or 1.0
                for f in range(len(feats))
                for ok in [np.isfinite(z[:, f])]
            ]
        )
        zs = z * signs
        eff = np.array(
            [
                _effect(zs[v][:, list(s)].mean(axis=1), yy[v], binary) if u else np.nan
                for s, v, u in zip(subsets, valid, usable)
            ]
        )
        return eff, signs

    observed, signs = run(y)
    rng = np.random.default_rng(seed)
    null = np.array([run(rng.permutation(y))[0] for _ in range(n_perm)])  # (n_perm, subsets)
    best = np.nanmax(null, axis=1)
    sign_txt = {f: "+" if s > 0 else "−" for f, s in zip(feats, signs)}
    out = pd.DataFrame(
        {
            "pain_variable": pain_var,
            "k": [len(s) for s in subsets],
            "features": [" + ".join(feats[i] for i in s) for s in subsets],
            "signs": [" ".join(sign_txt[feats[i]] for i in s) for s in subsets],
            "n": [int(v.sum()) for v in valid],
            "effect": observed,
            "null_95": np.nanpercentile(null, 95, axis=0),
            "p_perm": (1 + (null >= observed).sum(axis=0)) / (1 + n_perm),
            "p_max": (1 + (best[:, None] >= observed).sum(axis=0)) / (1 + n_perm),
        }
    )
    if return_null:  # best combination in every permutation (for plot_null_distributions)
        return out, best
    return out


# --------------------------------------------------------------------------- #
# PERMANOVA (whole feature profile vs groups)
# --------------------------------------------------------------------------- #
def _pseudo_f(d2: np.ndarray, groups: np.ndarray, labels: np.ndarray) -> float:
    """Pseudo-F of Anderson (2001) from a matrix of squared distances."""
    n, a = len(groups), len(labels)
    sst = d2[np.triu_indices(n, 1)].sum() / n
    ssw = 0.0
    for lab in labels:
        idx = np.flatnonzero(groups == lab)
        ssw += d2[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)].sum() / len(idx)
    return ((sst - ssw) / (a - 1)) / (ssw / (n - a))


def permanova(
    df: pd.DataFrame, features: Sequence[str], group: str, n_perm: int = 2000, seed: int = 0, min_group_n: int = 5
) -> dict[str, Any]:
    r"""Does the whole profile of ``features`` differ between the groups of ``group``?

    Participants with all features are kept, groups smaller than ``min_group_n`` dropped. Every feature is
    rank-transformed and standardised (so that skewed features and units do not dominate), the Euclidean
    distance between every two participants is computed, and the pseudo-F compares the distances within
    groups with the distances between groups:

    .. math:: F = \frac{(SS_T - SS_W)/(a-1)}{SS_W/(n-a)}, \qquad
              SS_T = \frac{1}{n}\sum_{i<j} d_{ij}^2, \quad SS_W = \sum_g \frac{1}{n_g}\sum_{i<j \in g} d_{ij}^2

    p = share of label permutations with a pseudo-F at least as large (Anderson, 2001). No signs or
    weights are chosen, so nothing is fitted to the pain data.
    """
    d = df[[*features, group]].dropna()
    d = d[d[group].map(d[group].value_counts()) >= min_group_n]
    g = d[group].to_numpy()
    labels = np.unique(g)
    out: dict[str, Any] = {"grouping": group, "n": len(d), "groups": len(labels)}
    if len(labels) < 2:
        return out
    r = rankdata(d[list(features)].to_numpy(float), axis=0)
    x = (r - r.mean(axis=0)) / r.std(axis=0, ddof=1)
    d2 = squareform(pdist(x)) ** 2
    f0 = _pseudo_f(d2, g, labels)
    rng = np.random.default_rng(seed)
    null = np.array([_pseudo_f(d2, rng.permutation(g), labels) for _ in range(n_perm)])
    out.update(
        pseudo_F=f0, F_null_95=float(np.percentile(null, 95)), p=(1 + (null >= f0).sum()) / (1 + n_perm), null=null
    )  # all permutation values (for plot_null_distributions)
    return out


def permanova_table(
    df: pd.DataFrame,
    feature_sets: dict[str, Sequence[str]],
    groupings: Sequence[str] = ("pain_group", "pain_type"),
    n_perm: int = 2000,
    seed: int = 0,
    min_group_n: int = 5,
) -> pd.DataFrame:
    """PERMANOVA for every feature set x grouping; column ``features`` = name of the set."""
    rows = []
    for name, feats in feature_sets.items():
        for grp in groupings:
            res = permanova(df, list(feats), grp, n_perm, seed, min_group_n)
            rows.append({"features": name, **{k: v for k, v in res.items() if k != "null"}})
    return pd.DataFrame(rows)
