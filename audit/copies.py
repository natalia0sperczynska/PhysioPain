"""Copies of data between participants and repeats inside a recording.

For every signal column (EEG, and each E4 sensor separately) there are three tests:

1. EXACT_COPY      the whole column is identical for two participants (hash of the array).
2. PARTIAL_COPY    shared segments: every window of ``copy_window`` consecutive samples
                   gets a hash; equal hashes for two participants at a constant offset
                   = a copied segment. The same within one participant at another place
                   = REPEATED_SEGMENT (a looped recording).
3. NEAR_COPY       an almost identical waveform (r of sample-to-sample differences
                   >= near_copy_r), e.g. a rescaled copy or a copy with added noise.

Coverage = shared windows / windows of the shorter recording. Matches below
``copy_min_coverage`` are ignored: slow, quantised signals (skin temperature,
accelerometer at rest) produce a few identical windows by chance. Severity:
ERROR when coverage >= ``copy_error_coverage`` or when the match appears in two or
more columns at once (several channels cannot agree by chance); otherwise WARN.

Flat windows (few value changes) and windows that occur in many participants
(a typical pattern, not a copy) are skipped. For high-rate signals only every n-th
window is analysed, chosen by hash value: identical windows are always chosen alike,
so a copy cannot be missed.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from audit.findings import Findings, Severity
from utilis.config_types import ChecksConfig

_PRIME = np.uint64(1099511628211)
#: (coverage, offset, first, last) of the best-aligned shared windows, see :func:`_matches`.
_Match = tuple[float, int, int, int]
_MAX_OCCURRENCES = 10  # a window seen in more participants than this = typical pattern, not a copy


def _window_hashes(x: np.ndarray, k: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """(hashes, start positions) of windows of length k, without flat windows and windows with NaN."""
    n = len(x) - k + 1
    if n <= 0:
        return np.empty(0, np.uint64), np.empty(0, int)
    h = pd.util.hash_array(x)
    acc = np.zeros(n, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(k):
            acc = acc * _PRIME + h[j : j + n]
    changes = np.r_[0, np.cumsum(x[1:] != x[:-1])]
    nan_cum = np.r_[0, np.cumsum(np.isnan(x))]
    keep = ((changes[k - 1 : k - 1 + n] - changes[:n]) >= k // 4) & (nan_cum[k : k + n] == nan_cum[:n])
    keep &= acc % np.uint64(stride) == 0
    return acc[keep], np.flatnonzero(keep)


def _matches(
    data: dict[str, np.ndarray], k: int, stride: int, min_shared: int
) -> tuple[dict[tuple[str, str], _Match], dict[str, _Match]]:
    """Shared windows: {(a, b): (coverage, offset, first, last)} and repeats {sid: (...)}.

    offset = start in b - start in a; first/last = start sample of the first/last shared window in a.
    """
    frames, eligible = [], {}
    for sid, x in data.items():
        h, s = _window_hashes(x, k, stride)
        eligible[sid] = len(h)
        frames.append(pd.DataFrame({"h": h, "sid": sid, "start": s}))
    w = pd.concat(frames, ignore_index=True)
    counts = w["h"].map(w["h"].value_counts())
    w = w[(counts > 1) & (counts <= _MAX_OCCURRENCES)]
    m = w.merge(w, on="h", suffixes=("_a", "_b"))
    m["offset"] = m["start_b"] - m["start_a"]

    def best(g: pd.DataFrame) -> _Match:
        vc = g["offset"].value_counts()
        at = g.loc[g["offset"] == vc.index[0], "start_a"]
        return int(vc.iloc[0]), int(vc.index[0]), int(at.min()), int(at.max()) + k

    pairs, repeats = {}, {}
    for (a, b), g in m[m["sid_a"] < m["sid_b"]].groupby(["sid_a", "sid_b"]):
        n, offset, first, last = best(g)
        if n >= min_shared:
            pairs[(a, b)] = (min(1.0, n / max(1, min(eligible[a], eligible[b]))), offset, first, last)
    for sid, g in m[(m["sid_a"] == m["sid_b"]) & (m["offset"] >= k)].groupby("sid_a"):
        n, offset, first, last = best(g)
        if n >= min_shared:
            repeats[sid] = (min(1.0, n / max(1, eligible[sid])), offset, first, last)
    return pairs, repeats


def _severity(coverage: float, chk: ChecksConfig) -> Severity:
    return Severity.ERROR if coverage >= chk["copy_error_coverage"] else Severity.WARN


#: column -> (severity, description) of one pair of participants or one participant.
_ColStatus = dict[str, tuple[Severity, str]]


def _whole_column_copies(data: dict[str, np.ndarray], c: str, per_pair: dict[tuple[str, str], _ColStatus]) -> None:
    """1. EXACT: the whole column is identical for two participants (constant columns are skipped)."""
    by_hash = defaultdict(list)
    for sid, x in data.items():
        if np.unique(x[~np.isnan(x)]).size > 1:  # constant columns are reported by check_columns
            by_hash[hash(x.tobytes())].append(sid)
    for sids in by_hash.values():
        for a, b in combinations(sorted(sids), 2):
            per_pair[(a, b)][c] = (Severity.ERROR, "identical")


def _segment_copies(
    data: dict[str, np.ndarray],
    c: str,
    hz: float,
    stride: int,
    chk: ChecksConfig,
    per_pair: dict[tuple[str, str], _ColStatus],
    per_repeat: dict[str, _ColStatus],
) -> None:
    """2. PARTIAL / REPEATED: shared windows between two participants or within one, above copy_min_coverage."""
    pairs, repeats = _matches(data, chk["copy_window"], stride, chk["copy_min_shared"])
    for (a, b), (cover, offset, first, last) in pairs.items():
        if cover >= chk["copy_min_coverage"] and c not in per_pair[(a, b)]:
            per_pair[(a, b)][c] = (
                _severity(cover, chk),
                (f"{cover:.0%} of windows, offset {offset / hz:+.0f} s, at {first / hz:.0f}-{last / hz:.0f} s in {a}"),
            )
    for sid, (cover, offset, first, last) in repeats.items():
        if cover >= chk["copy_min_coverage"]:
            per_repeat[sid][c] = (
                _severity(cover, chk),
                f"{cover:.0%} of windows repeated {offset / hz:.0f} s later, at {first / hz:.0f}-{last / hz:.0f} s",
            )


def _near_copies(
    data: dict[str, np.ndarray], c: str, hz: float, chk: ChecksConfig, per_pair: dict[tuple[str, str], _ColStatus]
) -> None:
    """3. NEAR: almost identical waveform without offset (r of sample-to-sample differences)."""
    diffs = {sid: np.diff(x[~np.isnan(x)]) for sid, x in data.items()}
    for a, b in combinations(sorted(diffs), 2):
        if c in per_pair.get((a, b), {}):
            continue
        n = min(len(diffs[a]), len(diffs[b]))
        da, db = diffs[a][:n], diffs[b][:n]
        if n < 60 * hz or np.unique(da).size < 10 or np.unique(db).size < 10:
            continue
        r = np.corrcoef(da, db)[0, 1]
        if r >= chk["near_copy_r"]:
            per_pair[(a, b)][c] = (Severity.ERROR, f"almost identical, r = {r:.4f}")


def _copy_check_name(col_status: _ColStatus, n_cols: int) -> str:
    """EXACT_COPY (every column identical), NEAR_COPY (only near copies) or PARTIAL_COPY."""
    texts = [text for _, text in col_status.values()]
    if len(col_status) == n_cols and all(t == "identical" for t in texts):
        name = "EXACT_COPY"
    elif texts and all(t.startswith("almost") for t in texts):
        name = "NEAR_COPY"
    else:
        name = "PARTIAL_COPY"
    return name


def _report(
    F: Findings, label: str, modality: str, check_name: str, subject: str, other: str, col_status: _ColStatus
) -> None:
    """One finding per participant (pair); ERROR if any column is ERROR or two or more columns match."""
    if not col_status:
        return
    multi_column = len(col_status) >= 2
    sev = Severity.ERROR if multi_column or any(s == Severity.ERROR for s, _ in col_status.values()) else Severity.WARN
    F.add(
        sev,
        check_name,
        subject,
        modality=modality,
        other=other,
        columns=f"{label}: " + ", ".join(col_status),
        detail="; ".join(f"{c}: {text}" for c, (_, text) in col_status.items()),
    )


def find_copies(
    recordings: dict[str, pd.DataFrame], cols: list[str], hz: float, label: str, F: Findings, chk: ChecksConfig
) -> None:
    """recordings: {subject_id: DataFrame with cols}; label names the set (e.g. 'EEG', 'E4 BVP')."""
    modality = "eeg" if label == "EEG" else "watch"
    stride = max(1, int(hz // 4))
    per_pair: dict[tuple[str, str], _ColStatus] = defaultdict(dict)  # pair -> column -> (severity, text)
    per_repeat: dict[str, _ColStatus] = defaultdict(dict)  # subject -> column -> (severity, text)

    for c in cols:
        data = {sid: df[c].to_numpy(float).round(6) + 0.0 for sid, df in recordings.items()}
        _whole_column_copies(data, c, per_pair)
        _segment_copies(data, c, hz, stride, chk, per_pair, per_repeat)
        _near_copies(data, c, hz, chk, per_pair)

    for sid, col_status in sorted(per_repeat.items()):
        _report(F, label, modality, "REPEATED_SEGMENT", sid, "", col_status)
    for (a, b), col_status in sorted(per_pair.items()):
        _report(F, label, modality, _copy_check_name(col_status, len(cols)), a, b, col_status)
