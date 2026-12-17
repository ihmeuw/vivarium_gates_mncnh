"""Builders of results shards, artifacts, and frames shared by the compare tests."""

import filecmp
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def shard(measure: str, draw: int, value: float = 0.1) -> pd.DataFrame:
    """A small results shard with the column types of a real psimulate shard."""
    return pd.DataFrame(
        {
            "measure": measure,
            "child_sex": pd.Categorical(["Female", "Male"], ordered=True),
            "input_draw": np.int64(draw),
            "value": [value, value * 3],
        }
    )


SHARDS = {
    "deaths/aaaa.parquet": shard("deaths", 0),
    "deaths/bbbb.parquet": shard("deaths", 1),
    "births/aaaa.parquet": shard("births", 0),
}


def same_bytes(reference: Path, candidate: Path) -> bool:
    return filecmp.cmp(reference, candidate, shallow=False)


def write_files(root: Path, files: dict[str, bytes]) -> Path:
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return root


def write_shards(root: Path, shards: dict[str, pd.DataFrame]) -> Path:
    """Write shards the way psimulate does."""
    for name, frame in shards.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
    return root


def labelled_frame() -> pd.DataFrame:
    """A frame with a two-level index and two data columns, already in label order."""
    return pd.DataFrame(
        {
            "age": [0, 0, 1, 1],
            "sex": ["Female", "Male", "Female", "Male"],
            "draw_0": [0.1, 0.2, 0.3, 0.4],
            "draw_1": [1.1, 1.2, 1.3, 1.4],
        }
    ).set_index(["age", "sex"])


def in_other_order(frame: pd.DataFrame) -> pd.DataFrame:
    """The same frame with its index levels, rows, and columns reversed."""
    if isinstance(frame.index, pd.MultiIndex):
        frame = frame.reorder_levels(list(frame.index.names)[::-1])
    return frame.iloc[::-1, ::-1]


def shard_in_other_order(frame: pd.DataFrame) -> pd.DataFrame:
    """The same shard with its rows and columns reversed and the RangeIndex renumbered."""
    return frame.iloc[::-1, ::-1].reset_index(drop=True)


def labelled_series() -> pd.Series:
    """A series with a two-level index, already in label order."""
    return labelled_frame()["draw_0"].rename("value")


def below_tolerance(value: float) -> float:
    """``value`` moved up by one ULP, which is within the default tolerance."""
    return float(np.nextafter(value, np.inf))


def above_tolerance(value: float) -> float:
    """``value`` moved by 1e-9 relative, which is beyond the default tolerance."""
    return value * (1 + 1e-9)


def floats_below_tolerance(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with every value in its float columns moved up by one ULP."""
    floats = frame.select_dtypes("float").columns
    return frame.assign(
        **{name: np.nextafter(frame[name].to_numpy(), np.inf) for name in floats}
    )


BAD_TOLERANCES = [
    pytest.param(-1e-12, 0.0, "rtol", id="negative_rtol"),
    pytest.param(0.0, -1.0, "atol", id="negative_atol"),
    pytest.param(np.nan, 0.0, "rtol", id="nan_rtol"),
    pytest.param(0.0, np.nan, "atol", id="nan_atol"),
]
