"""Compare two psimulate results directories shard by shard."""

from pathlib import Path

import pandas as pd

from vivarium_gates_mncnh.compare.equality import DEFAULT_ATOL, DEFAULT_RTOL
from vivarium_gates_mncnh.compare.ordering import in_label_order
from vivarium_gates_mncnh.compare.utilities import Comparison, compare_items, find_files

RESULTS_PATTERN = "*/*.parquet"

VALUE_COLUMN = "value"
"""The column that holds a shard's results. It is the only column compared within
the tolerance."""


def compare_results(
    reference: Path,
    candidate: Path,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> Comparison:
    """Compare the measure files in two psimulate results directories.

    Files are paired by their path relative to each directory. psimulate 3.0.0
    and later names each shard after a hash of its draw, seed, and branch
    configuration (``generate_task_id``), so the same task has the same file
    name in both runs. If a psimulate release changes that hash, we can no
    longer rely on this pairing.

    Each pair is read with ``pd.read_parquet`` and its default options, which is
    how results are read for analysis. The ``value`` column is equal within
    ``rtol`` and ``atol``. Every other column must be exactly equal, even a
    float one, and so must the dtypes and index names. Pass ``rtol=0`` and
    ``atol=0`` for exact equality. See ``check_equality``. Differences that
    ``pd.read_parquet`` does not show, such as compression, row groups, or
    string width, are ignored.

    The defaults are ``DEFAULT_RTOL`` (1e-12) and ``DEFAULT_ATOL`` (0). A
    candidate value ``c`` is equal to its reference value ``r`` when
    ``|c - r| <= atol + rtol * |r|``, so the reference value sets the scale.

    The row and column order of a shard is ignored: each shard is put in a fixed
    order with ``in_label_order`` before it is compared. The dtypes of all
    columns still count.

    Raises
    ------
    ComparisonError
        If either path is not a directory, has no measure files, or has a file
        that cannot be read.
    ValueError
        If ``rtol`` or ``atol`` is negative or NaN.
    """
    return compare_items(
        reference=find_files(reference, "reference", RESULTS_PATTERN),
        candidate=find_files(candidate, "candidate", RESULTS_PATTERN),
        load=_load_shard,
        rtol=rtol,
        atol=atol,
        tolerance_columns=[VALUE_COLUMN],
    )


def _load_shard(path: Path, item: str) -> pd.DataFrame:
    """Read one shard with ``pd.read_parquet`` and put it in a fixed order.

    psimulate writes each shard with an unnamed ``RangeIndex``, which holds only
    row positions, so ``in_label_order`` sorts its rows by their columns and
    numbers them again. ``item`` is not used.
    """
    return in_label_order(pd.read_parquet(path))
