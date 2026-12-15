"""Fixtures shared by the compare tests."""

from pathlib import Path

import pytest

from .helpers import SHARDS, write_shards


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    return write_shards(tmp_path / "reference", SHARDS)
