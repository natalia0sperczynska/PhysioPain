"""The golden-master comparison must catch real differences (and tolerate float noise only)."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest

from tests.test_golden import assert_same_table

BASE = pd.DataFrame({"id": ["S001", "S002"], "n": [3, 4], "x": [0.123456789012, 1e-17], "flag": [True, False]})


def test_identical_passes() -> None:
    assert_same_table(BASE.copy(), BASE.pipe(lambda d: pd.read_csv(pd.io.common.StringIO(d.to_csv(index=False)))))


def test_float_noise_passes() -> None:
    noisy = BASE.assign(x=BASE["x"] * (1 + 1e-12))
    assert_same_table(noisy, pd.read_csv(pd.io.common.StringIO(BASE.to_csv(index=False))))


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.assign(x=d["x"] * (1 + 1e-6)),
        lambda d: d.assign(n=[3, 5]),
        lambda d: d.assign(id=["S001", "S003"]),
        lambda d: d.assign(flag=[True, True]),
        lambda d: d[["id", "x", "n", "flag"]],
        lambda d: d.drop(columns="flag"),
        lambda d: d.head(1),
    ],
)
def test_real_differences_fail(change: Callable[[pd.DataFrame], pd.DataFrame]) -> None:
    expected = pd.read_csv(pd.io.common.StringIO(BASE.to_csv(index=False)))
    with pytest.raises(AssertionError):
        assert_same_table(change(BASE.copy()), expected)
