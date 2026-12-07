"""Compare two psimulate results directories shard by shard."""

from pathlib import Path

import pandas as pd

from vivarium_gates_mncnh.compare.utilities import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    Comparison,
    Tolerance,
    compare_items,
    find_files,
    in_label_order,
)

RESULTS_PATTERN = "*/*.parquet"

VALUE_COLUMN = "value"
"""The column that holds a shard's results. Every other column identifies a row."""


def compare_results(
    reference: Path,
    candidate: Path,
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
    how results are read for analysis. The ``value`` column must be equal within
    ``rtol`` and ``atol`` (see ``within_tolerance``). Every other column must be
    exactly equal, and so must the labels, dtypes, and index names. Pass
    ``rtol=0`` and ``atol=0`` for exact equality. Differences that
    ``pd.read_parquet`` does not show, such as compression, row groups, or
    string width, are ignored.

    The row and column order of a shard is ignored: rows are matched by every
    column except ``value``, and columns by their labels. The dtypes of all
    columns still count. A shard with labels that cannot be put in order is
    reported in ``Comparison.invalid``. When rows repeat the same labels, the
    tied rows are paired by ``value`` in sorted order.

    Raises
    ------
    ComparisonError
        If either path is not a directory, has no measure files, or has a file
        that cannot be read.
    ValueError
        If ``rtol`` or ``atol`` is less than zero.
    """
    return compare_items(
        reference=find_files(reference, "reference", RESULTS_PATTERN),
        candidate=find_files(candidate, "candidate", RESULTS_PATTERN),
        load=_load_shard,
        tolerance=Tolerance(rtol=rtol, atol=atol, columns=(VALUE_COLUMN,)),
    )


def _load_shard(path: Path, item: str) -> pd.DataFrame:
    """Read one shard with ``pd.read_parquet`` and put it in a fixed order.

    The frame is passed through ``in_label_order`` with every column except
    ``value`` as row columns. psimulate's unnamed ``RangeIndex`` holds only row
    positions, so it is not a row label. ``item`` is not used.

    Raises
    ------
    InvalidLabelsError
        If the shard has labels that cannot be put in order.
    """
    frame = pd.read_parquet(path)
    row_columns = [column for column in frame.columns if column != VALUE_COLUMN]
    return in_label_order(frame, row_columns=row_columns)
