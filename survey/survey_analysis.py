"""
McGill Pain Questionnaire scoring (Melzack 1975, "Descriptor data").

Metrics implemented::

    PRI(R)   sum of RANK values of the chosen words (per category + total)   -> calculate_pri_r
    NWC      number of words chosen                                          -> calculate_nwc
    PPI      present pain intensity (Likert text -> number)                  -> calculate_ppi

Everything the functions need (column names, category mapping, ...) is passed in
through one `Spec` object, so this module does not depend on notebook globals.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

__all__ = [
    "Spec",
    "add_scores",
    "build_spec",
    "calculate_nwc",
    "calculate_ppi",
    "calculate_pri_r",
    "cronbach_alpha",
    "extract_ranks",
    "table_iii",
    "table_iv",
]


# --------------------------------------------------------------------------- #
# Configuration (config itself is loaded + validated by utilis.dataset_loader.load_analysis_config)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Spec:
    """All column names / mappings used by the scoring functions."""

    group_cols: list[str]  # ['Group 1', ..., 'Group 20']
    categories: dict[str, list[int]]  # {'PRI_Sensory': [1, 3, 6, ...], ...}
    ppi_col: str
    ppi_levels: dict[str, float]  # {'Mild': 1, ...}
    ppi_items: dict[str, str] = field(default_factory=dict)  # {'severe': column, 'bothersome': column, ...}

    @property
    def pri_cols(self) -> list[str]:
        """PRI(R) columns: one per category, then ``PRI_Total``."""
        return [*self.categories, "PRI_Total"]

    @property
    def index_cols(self) -> list[str]:
        """All index columns: ``PPI_Score`` (+ ``PPI_Composite`` with PPI items), ``NWC``, PRI(R) columns."""
        ppi = ["PPI_Score"] + (["PPI_Composite"] if self.ppi_items else [])
        return [*ppi, "NWC", *self.pri_cols]

    @property
    def ppi_item_cols(self) -> list[str]:
        """One ``PPI_<item>`` column per configured Likert item."""
        return [f"PPI_{k}" for k in self.ppi_items]


def build_spec(cfg: dict[str, Any]) -> Spec:
    """Column specification of the McGill questionnaire from the config: the 20 word-group
    columns, the groups of every PRI category, the single-item PPI column, the Likert levels and the
    five PPI items.
    """
    c = cfg["columns"]
    group_cols = [c["group_template"].format(i=i) for i in range(1, c["n_word_groups"] + 1)]
    categories = {
        f"PRI_{cat}": [g for g, v in cfg["group_info"].items() if v["category"] == cat] for cat in cfg["category_order"]
    }
    items = cfg["ppi_items"]  # {'severe': column, ...}
    primary = items[cfg["ppi_primary"]]  # column of the single-item PPI
    return Spec(group_cols, categories, primary, cfg["ppi_levels"], items)


# --------------------------------------------------------------------------- #
# Core helper: "4-Throbbing" -> 4
# --------------------------------------------------------------------------- #
def extract_ranks(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """
    Returns a DataFrame with the same index and the 20 'Group i' columns,
    each cell = leading number of the chosen word (rank inside its subclass),
    NaN where the person chose nothing.
    """
    answers = df[spec.group_cols]  # select several columns -> DataFrame
    ranks = answers.apply(  # apply = run on every column (Series)
        lambda col: pd.to_numeric(col.astype("string").str.extract(r"^\s*(\d+)")[0])
    )
    # sanity check: every non-empty answer must have produced a number
    bad = answers.notna() & ranks.isna()
    if bad.any().any():
        raise ValueError(f"Answers without leading rank:\n{answers[bad].stack().head()}")
    return ranks


# --------------------------------------------------------------------------- #
# Metrics - each returns a copy of df with new columns
# --------------------------------------------------------------------------- #
def calculate_pri_r(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """PRI(R): sum of rank values per category and in total (Melzack 1975).

    Raises ``ValueError`` when the categories of ``spec`` do not cover every chosen word group.
    """
    df = df.copy()
    ranks = extract_ranks(df, spec)
    for name, groups in spec.categories.items():
        cols = [spec.group_cols[g - 1] for g in groups]  # group no. -> column name
        df[name] = ranks[cols].sum(axis=1)  # nothing chosen -> 0
    df["PRI_Total"] = ranks.sum(axis=1)
    if not (df[list(spec.categories)].sum(axis=1) == df["PRI_Total"]).all():
        raise ValueError("PRI categories do not add up to PRI_Total: every word group must belong to one category")
    return df


def calculate_nwc(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """NWC: number of words chosen = number of non-empty Group columns."""
    df = df.copy()
    df["NWC"] = df[spec.group_cols].notna().sum(axis=1)
    return df


def calculate_ppi(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """Present Pain Intensity columns.

    * ``PPI_Score``: the primary single item ("How severe is your pain now?"), Likert text -> 0-4
      (paper: 1-5, same ordering), the closest equivalent of Melzack's PPI;
    * ``PPI_<item>``: every configured Likert item as a number;
    * ``PPI_Composite``: mean of all configured items (0-4); NaN if any item is missing.

    Raises ``ValueError`` when an answer is not in ``ppi_levels``.
    """
    df = df.copy()
    items = {"PPI_Score": spec.ppi_col, **{f"PPI_{k}": v for k, v in spec.ppi_items.items()}}
    unknown = set()
    for col in items.values():
        unknown |= set(df[col].dropna()) - set(spec.ppi_levels)
    if unknown:
        raise ValueError(f"PPI labels missing in ppi_levels: {unknown}")
    for new, col in items.items():
        df[new] = df[col].map(spec.ppi_levels)
    if spec.ppi_items:
        df["PPI_Composite"] = df[spec.ppi_item_cols].mean(axis=1, skipna=False)
    return df


def cronbach_alpha(df: pd.DataFrame, cols: Sequence[str]) -> float:
    r"""Cronbach's alpha: internal consistency of several items (>0.7 acceptable, >0.8 good).

    .. math:: \alpha = \frac{k}{k-1}\left(1 - \frac{\sum_{i=1}^{k} \sigma^2_{i}}{\sigma^2_{\text{total}}}\right)

    :math:`k` items, :math:`\sigma^2_i` variance of item :math:`i`, :math:`\sigma^2_{\text{total}}`
    variance of the sum of the items. Complete cases only. See :ref:`f-alpha`.
    """
    d = df[cols].dropna()
    k = d.shape[1]
    return k / (k - 1) * (1 - d.var().sum() / d.sum(axis=1).var())


def add_scores(df: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """PRI(R) per category + total, NWC and PPI in one call."""
    return calculate_ppi(calculate_nwc(calculate_pri_r(df, spec), spec), spec)


# --------------------------------------------------------------------------- #
# Tables like in the paper
# --------------------------------------------------------------------------- #
def table_iv(df: pd.DataFrame, spec: Spec, pain_col: str, order: Sequence[str]) -> pd.DataFrame:
    """Paper Table IV: N, mean PPI / NWC / PRI(R) per pain type."""
    out = df.groupby(pain_col)[spec.index_cols].mean().round(2)
    out.insert(0, "N", df.groupby(pain_col).size())
    return out.reindex(order)


def table_iii(
    df: pd.DataFrame,
    spec: Spec,
    pain_col: str,
    order: Sequence[str],
    corr_fn: Callable[[pd.Series, pd.Series], tuple[float, float]],
    min_n: int = 5,
    ppi_col: str = "PPI_Score",
) -> pd.DataFrame:
    """Paper Table III (part): correlation of PPI with NWC and PRI(R) total per pain type.
    ppi_col = "PPI_Score" (single item) or "PPI_Composite" (mean of the 5 items)."""
    rows = []
    for t in order:
        g = df[df[pain_col] == t][[ppi_col, "NWC", "PRI_Total"]].dropna()
        row = {"pain_type": t, "N": len(g)}
        if len(g) >= min_n:
            for x in ("NWC", "PRI_Total"):
                r, p = corr_fn(g[ppi_col], g[x])
                row[f"PPI~{x} r"], row[f"PPI~{x} p"] = round(r, 2), round(p, 3)
        rows.append(row)
    return pd.DataFrame(rows).set_index("pain_type")
