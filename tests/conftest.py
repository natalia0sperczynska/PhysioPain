"""Shared pytest configuration.

Tests marked ``dataset`` read the real PhysioPain data and are skipped when
``PhysioPainDataset/`` is not on disk; every other test runs on synthetic data.
"""

from __future__ import annotations

import pytest

from utilis.definitions import BASE_DATASET_DIR


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if BASE_DATASET_DIR.exists():
        return
    skip = pytest.mark.skip(reason=f"PhysioPain dataset not found at {BASE_DATASET_DIR}")
    for item in items:
        if "dataset" in item.keywords:
            item.add_marker(skip)
