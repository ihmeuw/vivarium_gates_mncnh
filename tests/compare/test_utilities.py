from pathlib import Path

import pandas as pd
import pytest

from vivarium_gates_mncnh.compare import ComparisonError, compare_results
from vivarium_gates_mncnh.compare.utilities import check_equality

from .helpers import write_files


def test_series_renamed() -> None:
    series = pd.Series([0.1, 0.3], name="value")
    assert check_equality(series, series.copy())
    assert not check_equality(series, series.rename("count"))


def test_missing_directory(reference: Path, tmp_path: Path) -> None:
    with pytest.raises(ComparisonError, match="candidate path is not a directory"):
        compare_results(reference, tmp_path / "missing")


def test_no_matching_files(reference: Path, tmp_path: Path) -> None:
    candidate = write_files(tmp_path / "candidate", {"metadata/aaaa.json": b"{}"})
    with pytest.raises(
        ComparisonError, match=r"no files match '\*/\*.parquet' in candidate path"
    ):
        compare_results(reference, candidate)
