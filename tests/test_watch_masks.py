"""The two watch quality-mask computations (audit and features) agree on every real recording.

``_audit_version`` and ``_features_version`` are verbatim copies of the inline code that
``audit.recordings.check_watch`` and ``signals.feature_extraction.subject_features`` used before
the shared helper ``signals.windows.watch_quality_seconds`` replaced it (refactoring step 9).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signals.windows import below_seconds, motion_seconds
from utilis import dataset_loader as dl
from utilis.definitions import DataType

pytestmark = [pytest.mark.dataset, pytest.mark.slow]


def _audit_version(sensors: dict[str, pd.DataFrame], q: dict) -> tuple[int, np.ndarray, np.ndarray]:
    durations = {name: len(df) / df.attrs["fs"] for name, df in sensors.items()}
    n_sec = int(min(durations.values()))
    motion = motion_seconds(sensors["ACC"], n_sec, q["acc_counts_per_g"], q["motion_std_g"])
    no_contact = below_seconds(sensors["EDA"]["eda"], sensors["EDA"].attrs["fs"], n_sec, q["eda_floor_us"])
    return n_sec, motion, no_contact


def _features_version(s: dict[str, pd.DataFrame], q: dict) -> tuple[int, np.ndarray, np.ndarray]:
    n_sec = int(min(len(df) / df.attrs["fs"] for df in s.values()))
    motion = motion_seconds(s["ACC"], n_sec, q["acc_counts_per_g"], q["motion_std_g"])
    no_contact = below_seconds(s["EDA"]["eda"], s["EDA"].attrs["fs"], n_sec, q["eda_floor_us"])
    return n_sec, motion, no_contact


@pytest.fixture(scope="module")
def recordings() -> list[tuple[str, dict[str, pd.DataFrame]]]:
    files = dl.list_files(DataType.WATCH)
    out = []
    for sid in sorted(files["subject_id"].unique()):
        try:
            out.append((sid, dl.load_watch_raw(sid)))
        except (ValueError, OSError):  # unreadable archives are reported by the audit
            continue
    return out


def test_audit_and_features_masks_identical(recordings: list[tuple[str, dict[str, pd.DataFrame]]]) -> None:
    q = dl.load_signals_config()["quality"]
    assert len(recordings) > 50
    for sid, sensors in recordings:
        a, f = _audit_version(sensors, q), _features_version(sensors, q)
        assert a[0] == f[0], sid
        np.testing.assert_array_equal(a[1], f[1], err_msg=f"{sid} motion")
        np.testing.assert_array_equal(a[2], f[2], err_msg=f"{sid} no_contact")


def test_shared_helper_matches_both_versions(recordings: list[tuple[str, dict[str, pd.DataFrame]]]) -> None:
    from signals.windows import watch_quality_seconds

    q = dl.load_signals_config()["quality"]
    for sid, sensors in recordings:
        new, old = watch_quality_seconds(sensors, q), _audit_version(sensors, q)
        assert new[0] == old[0], sid
        np.testing.assert_array_equal(new[1], old[1], err_msg=f"{sid} motion")
        np.testing.assert_array_equal(new[2], old[2], err_msg=f"{sid} no_contact")
