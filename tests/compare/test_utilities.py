from pathlib import Path
from typing import Any

import numpy as np
import pytest

from vivarium_gates_mncnh.compare import Comparison, ComparisonError, compare_results
from vivarium_gates_mncnh.compare.utilities import compare_items

from .helpers import (
    below_tolerance,
    floats_below_tolerance,
    labelled_frame,
    write_files,
)


def test_missing_directory(reference: Path, tmp_path: Path) -> None:
    with pytest.raises(ComparisonError, match="candidate path is not a directory"):
        compare_results(reference, tmp_path / "missing")


def test_no_matching_files(reference: Path, tmp_path: Path) -> None:
    candidate = write_files(tmp_path / "candidate", {"metadata/aaaa.json": b"{}"})
    with pytest.raises(
        ComparisonError, match=r"no files match '\*/\*.parquet' in candidate path"
    ):
        compare_results(reference, candidate)


def test_compare_items_passes_the_tolerance() -> None:
    """compare_items is exact by default and applies rtol, atol, and tolerance_columns to every item."""
    frame = labelled_frame()
    reference = {"frame": frame, "single": 0.1}
    candidate = {"frame": floats_below_tolerance(frame), "single": below_tolerance(0.1)}

    def load(source: Any, item: str) -> Any:
        return source

    assert compare_items(reference, candidate, load) == Comparison(
        different=["frame", "single"]
    )
    assert compare_items(reference, candidate, load, rtol=1e-12) == Comparison()
    assert compare_items(reference, candidate, load, atol=1e-15) == Comparison()
    assert compare_items(
        reference, candidate, load, rtol=1e-12, tolerance_columns=["draw_0"]
    ) == Comparison(different=["frame"])


@pytest.mark.parametrize(
    "rtol, atol", [(-1e-12, 0.0), (0.0, -1.0), (np.nan, 0.0), (0.0, np.nan)]
)
def test_compare_items_rejects_bad_tolerance_before_loading(rtol: float, atol: float) -> None:
    """A negative or NaN rtol or atol raises ValueError before any item is loaded."""
    loaded: list[str] = []

    def load(source: float, item: str) -> float:
        loaded.append(item)
        return source

    with pytest.raises(ValueError):
        compare_items({"a": 0.1}, {"a": 0.1}, load, rtol=rtol, atol=atol)
    assert loaded == []
