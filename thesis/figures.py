"""Static figures (matplotlib, PNG 300 dpi) for the thesis and the seminar slides.

Every function returns a matplotlib Figure built from the project's own data and functions, so the
pictures always show exactly what the pipeline did. ``save`` writes them to ``results/figures``.

Functions::

    fig_pain_variables      overlap of the candidate pain variables + intensity by pain group  (step 2)
    fig_bvp_quality         raw vs filtered pulse wave, detected beats, readable vs unreadable  (step 3)
    fig_eda_processing      raw vs cleaned EDA, tonic level and counted skin responses          (step 3)
    fig_window_usability    which 60-s windows of one participant were used, and why not        (step 3)
    feature_selection_table   every candidate feature: mechanism, redundancy, chosen or why not (step 3)
    fig_feature_selection     Spearman matrix of all candidates, chosen ones highlighted          (step 3)
    fig_feature_correlations  Spearman matrix of the main features (non-redundancy)             (step 3)
    fig_adjustment_example  what the covariate adjustment removes (ranks before / after)        (step 4-5)
    fig_sample_with_removed kept and removed participants per pain category                    (audit)
    fig_covariates_by_group slide table of the covariates in the pain groups                     (step 4)
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from scipy import stats
from scipy.stats import rankdata

from signals.feature_extraction import HrResult, eda_feature_extraction, hr_from_peaks
from signals.signal_preprocessing import bvp_filter_and_peaks, eda_filter
from utilis.config_types import FeatureConfig
from utilis.dataset_loader import load_watch_raw
from utilis.definitions import FIGURES_DIR, NO_PAIN_FIRST_ORDER

FIG_DIR = FIGURES_DIR  # old name, kept for existing imports
RED, BLUE, GREEN, GREY = "#B11D09", "#0070C0", "#00B050", "#7F7F7F"
PAIN_ORDER = list(NO_PAIN_FIRST_ORDER)  # No pain, Headache, Back/neck/waist pain, Menstrual pain

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Garamond", "EB Garamond", "Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def save(fig: Figure, name: str, folder: Path = FIGURES_DIR) -> Path:
    """Writes ``fig`` to ``folder/<name>.png`` (300 dpi) and returns the path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    return path


def _heatmap(ax: Axes, mat: pd.DataFrame, labels: Sequence[str] | None = None, fmt: str = "{:.2f}") -> AxesImage:
    im = ax.imshow(mat.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1)
    labels = list(labels) if labels is not None else list(mat.columns)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.iat[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    fmt.format(v),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if abs(v) > 0.6 else "black",
                )
    ax.spines[:].set_visible(False)
    return im


# --------------------------------------------------------------------------- #
# Step 2: pain variables
# --------------------------------------------------------------------------- #
def fig_pain_variables(
    pain: pd.DataFrame, candidates: Sequence[str] = ("pain_group", "PPI_Score", "PPI_Composite", "PRI_Total", "NWC")
) -> Figure:
    """(a) Spearman correlations between the candidate pain variables; (b) PPI_Score per pain group.

    (a) shows that the intensity measures largely carry the same information, so one of them (the
    single "how severe is your pain now" item, Melzack's PPI) is enough as the primary intensity
    variable; (b) shows its distribution, including the no-pain participants at 0.
    """
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    corr = pain[list(candidates)].corr(method="spearman")
    im = _heatmap(a1, corr)
    a1.set_title("(a) Overlap of the pain variables (Spearman ρ)")
    fig.colorbar(im, ax=a1, fraction=0.046, pad=0.04)

    ct = pd.crosstab(pain["pain_type"], pain["PPI_Score"]).reindex(
        [g for g in PAIN_ORDER if g in set(pain["pain_type"])]
    )
    colors = ["#E6E6E6", "#F4B6AE", "#E2766A", "#C93A2B", "#7A0F04"]
    x = np.arange(len(ct.index))
    bottom = np.zeros(len(ct.index))
    for lvl_i, lvl in enumerate(ct.columns):
        a2.bar(
            x, ct[lvl], bottom=bottom, color=colors[min(lvl_i, len(colors) - 1)], label=f"{int(lvl)}", edgecolor="white"
        )
        bottom += ct[lvl].to_numpy()
    a2.set_xticks(
        x,
        [
            i.replace("/neck/waist pain", "\npain").replace(" pain", "\npain") if i != "No pain" else "No\npain"
            for i in ct.index
        ],
    )
    a2.set_ylabel("participants")
    a2.set_title("(b) Current pain intensity (PPI 0–4) per group")
    a2.legend(title="PPI", frameon=False, bbox_to_anchor=(1, 1), loc="upper left")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Step 3: signals
# --------------------------------------------------------------------------- #
def _bvp_panel(axes: Sequence[Axes], sid: str, fc: FeatureConfig, t0: float | None, seconds: float) -> HrResult:
    bvp = load_watch_raw(sid)["BVP"]
    fs = bvp.attrs["fs"]
    raw = bvp["bvp"].to_numpy(float)
    filtered, peaks = bvp_filter_and_peaks(raw, fs, edge_sec=fc["bvp_edge_s"])
    if t0 is None:  # first rejected window if there is one (shows the problem), else the first window
        win, start = fc["window_s"], fc["trim_start_s"]
        starts = np.arange(start, len(raw) / fs - win, win)
        bad = [s for s in starts if not hr_from_peaks(peaks, fs, s, s + win, **fc["hr"])["segment_ok"]]
        t0 = (bad[0] if bad else starts[0]) + 20
    w0 = t0 - (t0 - fc["trim_start_s"]) % fc["window_s"]  # the 60-s analysis window containing t0
    r = hr_from_peaks(peaks, fs, w0, w0 + fc["window_s"], **fc["hr"])
    in_win = peaks[(peaks >= w0 * fs) & (peaks < (w0 + fc["window_s"]) * fs)]
    ok_end = np.zeros(len(in_win), bool)
    ok_end[1:] = r["valid"]  # peak that closes a valid IBI
    sl = slice(int(t0 * fs), int((t0 + seconds) * fs))
    t = np.arange(len(raw))[sl] / fs
    axes[0].plot(t, raw[sl], color=GREY, lw=0.8)
    axes[0].set_ylabel("raw BVP")
    axes[1].plot(t, filtered[sl], color="black", lw=0.8)
    show = (in_win >= sl.start) & (in_win < sl.stop)
    for good, col, mk in [(True, GREEN, "o"), (False, RED, "x")]:
        p = in_win[show & (ok_end == good)]
        axes[1].scatter(
            p / fs,
            filtered[p],
            color=col,
            marker=mk,
            s=28,
            zorder=3,
            label="beat (valid interval)" if good else "beat (rejected interval)",
        )
    axes[1].set_ylabel("filtered 0.5–5 Hz")
    axes[1].set_xlabel("time [s]")
    status = "usable" if r["segment_ok"] else "rejected"
    axes[0].set_title(f"{sid}: coverage of valid beats {r['coverage']:.0%} → window {status}")
    return r


def fig_bvp_quality(
    good_id: str, bad_id: str, fc: FeatureConfig, t0: float | None = None, seconds: float = 15.0
) -> Figure:
    """Pulse wave of a readable and an unreadable recording, raw (top) and filtered with beats (bottom).

    ``t0`` = start of the shown 15 s; by default 20 s into the first rejected window of each
    recording (or into its first window when none is rejected).

    The window is usable when the intervals between consecutive beats that are physiologically
    possible (0.4–1.5 s) and close to the typical beat (±30 %) cover at least 70 % of the 60 s.
    """
    fig, ax = plt.subplots(2, 2, figsize=(12, 5.2), sharex="col")
    for col, sid in enumerate((good_id, bad_id)):
        _bvp_panel(ax[:, col], sid, fc, t0, seconds)
    ax[1, 0].legend(frameon=False, loc="lower left", fontsize=9)
    fig.tight_layout()
    return fig


def fig_eda_processing(sid: str, fc: FeatureConfig) -> Figure:
    """Raw EDA, cleaned EDA, tonic level (SCL) and counted skin responses (SCR ≥ min amplitude)."""
    eda = load_watch_raw(sid)["EDA"]
    fs = eda.attrs["fs"]
    clean = eda_filter(eda, "eda", sigma_sec=fc["eda_sigma_s"], fs=fs)
    sig = eda_feature_extraction(clean, fs, min_amplitude=fc["eda_scr_min_amplitude"])["signals"]
    t = np.arange(len(sig)) / fs / 60
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(t, eda["eda"].to_numpy(float), color=GREY, lw=0.8, label="raw EDA")
    ax.plot(t, sig["EDA_Clean"], color="black", lw=1.0, label="cleaned (range check + smoothing)")
    ax.plot(t, sig["EDA_Tonic"], color=BLUE, lw=2.0, label="tonic level (SCL)")
    pk = np.flatnonzero(sig["SCR_Valid"].to_numpy() == 1)
    ax.scatter(
        t[pk],
        sig["EDA_Clean"].to_numpy()[pk],
        color=RED,
        s=22,
        zorder=3,
        label=f"skin response ≥ {fc['eda_scr_min_amplitude']} µS",
    )
    ax.axvspan(0, fc["trim_start_s"] / 60, color="#EEEEEE", zorder=0, label="first 2 min (not used)")
    ax.set_xlabel("time [min]")
    ax.set_ylabel("skin conductance [µS]")
    ax.set_title(f"{sid}: electrodermal activity before and after processing")
    ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper right")
    fig.tight_layout()
    return fig


def fig_window_usability(sid: str, windows: pd.DataFrame, fc: FeatureConfig) -> Figure:
    """60-s windows of one participant per modality: green = used, red = rejected, with the reason.

    Rules: EEG — at least 80 % of the seconds with valid eSense; BVP — valid beats cover ≥ 70 % of
    the window and ≤ 20 % of the seconds with movement; EDA — ≤ 20 % of the seconds with movement or
    lost electrode contact.
    """
    w = windows[windows["subject_id"] == sid]
    mods = [m for m in ("eeg", "bvp", "eda") if m in set(w["modality"])]
    names = {"eeg": "EEG", "bvp": "BVP (pulse)", "eda": "EDA (skin)"}
    fig, ax = plt.subplots(figsize=(12, 0.9 + 0.75 * len(mods)))
    for k, m in enumerate(mods):
        for _, r in w[w["modality"] == m].iterrows():
            col = GREEN if r["usable"] else RED
            ax.barh(
                k,
                (r["end_s"] - r["start_s"]) / 60,
                left=r["start_s"] / 60,
                height=0.6,
                color=col,
                edgecolor="white",
                alpha=0.85,
            )
            if not r["usable"]:
                why = (
                    f"valid\n{r['valid_frac']:.0%}"
                    if m == "eeg"
                    else f"beats\n{r['coverage']:.0%}"
                    if m == "bvp" and r["coverage"] < fc["hr"]["min_coverage"]
                    else f"bad\n{r['bad_frac']:.0%}"
                )
                ax.text(
                    (r["start_s"] + r["end_s"]) / 120, k, why, ha="center", va="center", fontsize=6.5, color="white"
                )
    ax.axvspan(0, fc["trim_start_s"] / 60, color="#EEEEEE", zorder=0)
    ax.text(fc["trim_start_s"] / 120, -0.45, "first 2 min\nskipped", ha="center", va="bottom", fontsize=8, color=GREY)
    ax.set_yticks(range(len(mods)), [names[m] for m in mods])
    ax.invert_yaxis()
    ax.set_xlabel("time [min]")
    ax.set_title(f"{sid}: 60-s windows (green = used, red = rejected, with the reason)")
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig


def fig_feature_correlations(
    features: pd.DataFrame,
    feats: Sequence[str],
    labels: Sequence[str] | None = None,
    title: str = "Main features: Spearman ρ between participants",
) -> Figure:
    """Correlation matrix of the chosen features: low values = each feature carries its own information."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = _heatmap(ax, features[list(feats)].corr(method="spearman"), labels)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def feature_selection_table(
    features: pd.DataFrame, catalogue: dict[str, dict[str, str]], chosen: Sequence[str], redundant_rho: float = 0.7
) -> pd.DataFrame:
    """One row per candidate feature (order of ``catalogue``).

    Columns: signal, mechanism, n (participants with a value), most correlated other feature with
    its Spearman ρ, ``redundant`` (|ρ| >= ``redundant_rho``), ``chosen`` and the reason from the
    catalogue. Mechanism and reason come from the config (literature); the redundancy is computed.
    """
    cand = [f for f in catalogue if f in features]
    corr = features[cand].corr(method="spearman")
    rows = []
    for f in cand:
        others = corr[f].drop(f).abs()
        top = others.idxmax() if others.notna().any() else None
        rho = corr.at[f, top] if top else np.nan
        rows.append(
            {
                "feature": f,
                "signal": catalogue[f]["signal"],
                "mechanism": catalogue[f]["mechanism"],
                "n": int(features[f].notna().sum()),
                "closest feature": top,
                "rho": round(float(rho), 2),
                "redundant": bool(abs(rho) >= redundant_rho),
                "chosen": f in chosen,
                "reason": catalogue[f]["reason"],
            }
        )
    return pd.DataFrame(rows).set_index("feature")


def fig_feature_selection(
    features: pd.DataFrame,
    catalogue: dict[str, dict[str, str]],
    chosen: Sequence[str],
    title: str = "Candidate features: Spearman ρ between participants",
) -> Figure:
    """Spearman matrix of all candidate features, grouped by signal (lines between groups).

    The chosen (confirmatory) features have blue bold labels and a blue frame on their diagonal
    cell; the mechanism of each feature is written next to its row. Shows that the chosen
    features cover different mechanisms and that the left-out ones duplicate them or are noisy.
    """
    cand = [f for f in catalogue if f in features]
    corr = features[cand].corr(method="spearman")
    n = len(cand)
    fig, ax = plt.subplots(figsize=(0.55 * n + 5.5, 0.5 * n + 1.8))
    im = ax.imshow(corr.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(n):
            v = corr.iat[i, j]
            if i != j and np.isfinite(v):
                ax.text(
                    j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else "black"
                )
    ax.set_xticks(range(n), cand, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(n), cand, fontsize=9)
    for lab in ax.get_xticklabels() + ax.get_yticklabels():
        if lab.get_text() in chosen:
            lab.set_color(BLUE)
            lab.set_fontweight("bold")
    for k, f in enumerate(cand):
        if f in chosen:
            ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec=BLUE, lw=2.5))
        ax.text(
            n - 0.3,
            k,
            catalogue[f]["mechanism"],
            va="center",
            fontsize=8,
            color=BLUE if f in chosen else GREY,
            fontweight="bold" if f in chosen else "normal",
        )
    sig = [catalogue[f]["signal"] for f in cand]
    for k in range(1, n):
        if sig[k] != sig[k - 1]:
            ax.axhline(k - 0.5, color="black", lw=1)
            ax.axvline(k - 0.5, color="black", lw=1)
    ax.spines[:].set_visible(False)
    ax.set_title(title + "\n(blue = chosen as confirmatory; right: physiological mechanism)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.30, label="Spearman ρ")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Steps 4-5: covariate adjustment
# --------------------------------------------------------------------------- #
def fig_adjustment_example(
    df: pd.DataFrame,
    x: str,
    y: str,
    covar: str,
    covar_labels: Sequence[str] = ("0", "1"),
    xlabel: str | None = None,
    ylabel: str | None = None,
    seed: int = 0,
) -> Figure:
    """What the adjustment does, for one binary covariate.

    Left: ranks of x and y, coloured by the covariate, with the ordinary Spearman ρ.
    Right: the residual ranks — each variable minus the mean rank of its covariate group (the
    regression on a single binary covariate) — with the partial ρ. The part of the association that
    came from the covariate (the shift between the two colours) is gone.
    """
    d = df[[x, y, covar]].dropna()
    rx, ry = rankdata(d[x]), rankdata(d[y])
    g = d[covar].to_numpy()
    ex = rx - pd.Series(rx).groupby(g).transform("mean").to_numpy()
    ey = ry - pd.Series(ry).groupby(g).transform("mean").to_numpy()
    jit = np.random.default_rng(seed).uniform(-0.25, 0.25, len(d)) * (np.ptp(ry) / max(1, d[y].nunique()))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for val, col, lab in [(0, GREY, covar_labels[0]), (1, RED, covar_labels[1])]:
        m = g == val
        a1.scatter(rx[m], ry[m] + jit[m], color=col, s=22, alpha=0.8, label=lab)
        a1.scatter([rx[m].mean()], [ry[m].mean()], color=col, s=160, marker="+", linewidths=3)
        a2.scatter(ex[m], ey[m] + jit[m], color=col, s=22, alpha=0.8, label=lab)
    rho = stats.spearmanr(d[x], d[y])[0]
    prho = np.corrcoef(ex, ey)[0, 1]
    a1.set_title(f"(a) Before adjustment: ρ = {rho:.2f}")
    a1.set_xlabel(f"rank of {xlabel or x}")
    a1.set_ylabel(f"rank of {ylabel or y}")
    a1.legend(frameon=False, title=covar, loc="best")
    a2.axhline(0, color="#CCCCCC", lw=0.8)
    a2.axvline(0, color="#CCCCCC", lw=0.8)
    a2.set_title(f"(b) After removing {covar}: partial ρ = {prho:.2f}")
    a2.set_xlabel(f"rank of {xlabel or x} − group mean")
    a2.set_ylabel(f"rank of {ylabel or y} − group mean")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Sample after the audit, with the removed participants
# --------------------------------------------------------------------------- #
STAGE_COLORS = {"All IDs": "#7F7F7F", "EEG": "#0070C0", "E4": "#00B050", "Both": "#B11D09"}
STAGE_LABELS = {"All IDs": "All IDs → eligible", "EEG": "EEG", "E4": "E4", "Both": "Both modalities"}


def fig_sample_with_removed(table: pd.DataFrame, stages: Sequence[str] = ("All IDs", "EEG", "E4", "Both")) -> Figure:
    """Grouped stacked bars from ``audit.summary.sample_kept_removed``.

    One group per pain category, one bar per stage. Dark part = kept (number inside),
    light part = removed (number above, with a minus sign). The first bar starts from all IDs
    of the category; the other bars start from the eligible participants.
    """
    t = table.drop(index="Total", errors="ignore")
    cats, n = list(t.index), len(stages)
    width = 0.8 / n
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(11, 5))
    top = 0
    for k, st in enumerate(stages):
        kept, removed = t[f"{st} kept"].to_numpy(), t[f"{st} removed"].to_numpy()
        pos = x - 0.4 + width * (k + 0.5)
        c = STAGE_COLORS[st]
        ax.bar(pos, kept, width * 0.92, color=c, label=f"{STAGE_LABELS[st]}: kept")
        ax.bar(
            pos,
            removed,
            width * 0.92,
            bottom=kept,
            color=c,
            alpha=0.25,
            hatch="//",
            edgecolor=c,
            linewidth=0,
            label=f"{STAGE_LABELS[st]}: removed",
        )
        for xi, kv, rv in zip(pos, kept, removed):
            if kv:
                ax.text(xi, kv / 2, str(kv), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
            if rv:
                ax.text(xi, kv + rv + 0.3, f"−{rv}", ha="center", va="bottom", color=c, fontsize=9)
        top = max(top, (kept + removed).max())
    ax.set_xticks(x, cats)
    ax.set_ylabel("participants")
    ax.set_ylim(0, top * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=9)
    ax.set_title("Participants per pain category: kept (solid) and removed (hatched)")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Step 4: covariates in the pain groups (slide table)
# --------------------------------------------------------------------------- #
COV_LABELS = {
    "stress": "Stress level",
    "female": "Women",
    "sleep_before_h": "Sleep before the test (h)",
    "smoked_before": "Smoked before the test",
    "session_hour": "Session hour",
    "acc_motion_pct": "Movement (% of seconds)",
    "water_before": "Water before the test",
}
GROUP_SHORT = {"Back/neck/waist pain": "Back/neck/waist", "Menstrual pain": "Menstrual"}


def fig_covariates_by_group(
    by_group: pd.DataFrame,
    group_sizes: pd.Series,
    groups: Sequence[str] = ("No pain", "Headache", "Back/neck/waist pain", "Menstrual pain"),
) -> Figure:
    """Table figure of ``survey.covariates.describe_by_group``: one row per covariate, one column per
    pain group (n (%) or median [Q1-Q3]) and p; rows with p < 0.05 in bold blue.
    """
    groups = [g for g in groups if g in by_group.columns]
    p = by_group["p"]
    rows = [
        [
            COV_LABELS.get(c, c),
            *by_group.loc[c, groups],
            "" if pd.isna(p[c]) else ("< 0.001" if p[c] < 0.001 else f"{p[c]:.3f}"),
        ]
        for c in by_group.index
    ]
    header = ["Covariate"] + [f"{GROUP_SHORT.get(g, g)}\n(n = {int(group_sizes.get(g, 0))})" for g in groups] + ["p"]
    differs = (p < 0.05).to_numpy()
    fig, ax = plt.subplots(figsize=(12, 0.5 * len(rows) + 1.0))
    ax.axis("off")
    tb = ax.table(
        cellText=rows,
        colLabels=header,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.27] + [0.155] * len(groups) + [0.09],
        bbox=[0, 0.08, 1, 0.92],  # type: ignore[arg-type]  # matplotlib accepts [left, bottom, width, height]
    )
    tb.auto_set_font_size(False)
    tb.set_fontsize(11)
    for (r, _c), cell in tb.get_celld().items():
        cell.set_edgecolor("black")
        if r == 0:
            cell.set_facecolor(RED)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F2F2F2" if r % 2 == 0 else "white")
            if differs[r - 1]:
                cell.set_text_props(weight="bold", color=BLUE)
    ax.text(
        0,
        0.02,
        "n (%) for yes/no covariates, median [Q1–Q3] otherwise; p: chi-square (yes/no) or "
        "Kruskal–Wallis (others) across the groups; blue = groups differ (p < 0.05)",
        fontsize=9,
        transform=ax.transAxes,
        va="bottom",
    )
    return fig
