"""The comparison result and the parts that every output type shares."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd

READ_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    KeyError,
)
"""The errors that a reader raises for a file it cannot read.

pyarrow raises ``ArrowInvalid``, a ``ValueError``, for a file that is not
parquet. tables raises ``HDF5ExtError``, a ``RuntimeError``, for a file that is
not HDF. ``Artifact`` raises a ``TypeError`` for an HDF file that pandas wrote.
"""

Source = TypeVar("Source")

Data = TypeVar("Data", pd.DataFrame, pd.Series)
"""A frame or a series, the two kinds of data that ``in_label_order`` orders."""


class ComparisonError(Exception):
    """The inputs cannot be compared.

    This is separate from a difference: a caller can treat it as a broken
    comparison, not a failed one.
    """


@dataclass
class Comparison:
    """The result of comparing a reference output with a candidate output.

    Each list holds relative file names or keys, in sorted order.
    """

    only_in_reference: list[str] = field(default_factory=list)
    only_in_candidate: list[str] = field(default_factory=list)
    different: list[str] = field(default_factory=list)
    """Files or keys present on both sides whose content differs."""

    @property
    def equal(self) -> bool:
        """Whether the two outputs are equal."""
        return not (self.only_in_reference or self.only_in_candidate or self.different)


@contextmanager
def reraise_read_errors(
    read_target: str, errors: tuple[type[Exception], ...] = READ_ERRORS
) -> Iterator[None]:
    """Turn an error from a reader into a ``ComparisonError`` that names ``read_target``."""
    try:
        yield
    except errors as error:
        raise ComparisonError(f"cannot read {read_target}: {error}") from error


def compare_items(
    reference: Mapping[str, Source],
    candidate: Mapping[str, Source],
    load: Callable[[Source, str], Any],
) -> Comparison:
    """Compare two sets of items, and each item on both sides with ``check_equality``.

    An item is one part of an output, named as it appears in a ``Comparison``:

    - results: a shard path relative to the results directory, such as
      ``deaths/aaaa.parquet``
    - notebooks: a notebook path relative to the notebooks directory, such as
      ``results/executed/maternal.ipynb``
    - artifacts: an artifact key, such as ``population.structure``

    ``reference`` and ``candidate`` map each item to where its data is, such as
    a file or an artifact. ``load`` takes that source and the item, and returns
    the item's data. An error that it raises becomes a ``ComparisonError`` that
    names the item.
    """
    comparison = Comparison()
    for item in sorted(set(reference) | set(candidate)):
        if item not in candidate:
            comparison.only_in_reference.append(item)
        elif item not in reference:
            comparison.only_in_candidate.append(item)
        else:
            with reraise_read_errors(item):
                reference_data = load(reference[item], item)
                candidate_data = load(candidate[item], item)
            if not check_equality(reference_data, candidate_data):
                comparison.different.append(item)
    return comparison


def find_files(path: Path, side: str, pattern: str) -> dict[str, Path]:
    """Return the files under ``path`` that match ``pattern``, keyed by relative path.

    ``side`` is "reference" or "candidate", for error messages.
    """
    if not path.is_dir():
        raise ComparisonError(f"{side} path is not a directory: {path}")
    files = {
        file.relative_to(path).as_posix(): file
        for file in path.glob(pattern)
        if file.is_file()
    }
    if not files:
        raise ComparisonError(f"no files match '{pattern}' in {side} path: {path}")
    return files


def check_equality(reference: Any, candidate: Any) -> bool:
    """Whether two values are exactly equal.

    Frames and series are compared with ``equals``. Their data must be exactly
    equal and have the same dtypes, and NaN in the same place counts as equal.
    Index and column labels are compared by value only, so their dtypes are
    ignored. Index names and series names must also be equal.
    """
    if type(reference) is not type(candidate):
        return False
    if isinstance(reference, pd.Series) and reference.name != candidate.name:
        return False
    if isinstance(reference, (pd.DataFrame, pd.Series)):
        return reference.index.names == candidate.index.names and reference.equals(candidate)
    return bool(reference == candidate)


def in_label_order(data: Data) -> Data:
    """Return ``data`` with its index levels, columns, and rows in a fixed order.

    ``data`` is a frame or a series. Two that hold the same data in a different
    row, column, or index level order come out the same, so ``check_equality``
    does not report the order. Values, dtypes, and index and series names are
    not changed.

    - Index levels: put in order of their names, if every level has a name and
      the names are distinct. Otherwise the levels keep their order.
    - Columns of a frame: sorted by their labels.
    - Rows: sorted by the index levels, then by every column of a frame in
      label order, or by the values of a series. An unnamed ``RangeIndex``
      holds only row positions, so the rows are not sorted by it, and it is
      numbered from 0 again after the sort.

    Labels and values are sorted by value. A categorical is sorted by its
    values, not by the order of its categories. Values of mixed types, such as
    strings and numbers, still get one fixed order. NaN sorts last.
    """
    data = _in_level_order(data)
    if isinstance(data, pd.DataFrame):
        data = data.iloc[
            :, _sorted_positions(_get_level_values(data.columns), len(data.columns))
        ]
    return _in_row_order(data)


def _in_level_order(data: Data) -> Data:
    """Put the levels of a multi-level index in order of their names, where it can."""
    names = list(data.index.names)
    # Keep the level order when the names cannot set one: only one level (nothing
    # to reorder), a level without a name, or levels that share a name.
    if len(names) < 2 or None in names or len(set(names)) < len(names):
        return data
    # A categorical sorts names of mixed types too.
    return data.reorder_levels(list(pd.Categorical(names, ordered=True).categories))


def _in_row_order(data: Data) -> Data:
    """Sort the rows by the index levels, then by the columns or the series values."""
    renumber = isinstance(data.index, pd.RangeIndex) and data.index.name is None
    levels = [] if renumber else _get_level_values(data.index)
    # A generator, so that only the columns the sort reads are built.
    values: Iterable[pd.Series] = (
        (data.iloc[:, position] for position in range(data.shape[1]))
        if isinstance(data, pd.DataFrame)
        else [data]
    )
    data = data.iloc[_sorted_positions(chain(levels, values), len(data))]
    return data.reset_index(drop=True) if renumber else data


def _get_level_values(index: pd.Index) -> list[pd.Index]:
    """Return the values of each level of ``index``."""
    return [index.get_level_values(level) for level in range(index.nlevels)]


def _sorted_positions(keys: Iterable[pd.Index | pd.Series], length: int) -> np.ndarray:
    """Return the row positions in sorted order: by the first key, then the next, and so on.

    Rows in the same tie group are tied on every key read so far. Once every row
    is in its own group, later keys cannot change the order, so they are not
    read. This keeps a frame with many draw columns fast to sort.
    """
    codes: list[np.ndarray] = []
    tie_groups = np.zeros(length, dtype=np.int64)
    for key in keys:
        rows_are_distinct = len(np.unique(tie_groups)) == length
        if rows_are_distinct:
            break
        key_codes = _sort_codes(key)
        codes.append(key_codes)
        # Rows stay tied only if they were tied before and have the same code.
        pairs = pd.DataFrame({"group": tie_groups, "code": key_codes})
        tie_groups = pairs.groupby(["group", "code"]).ngroup().to_numpy()
    if not codes:
        # No key was needed (no rows, one row, or nothing to sort by), and
        # np.lexsort cannot take an empty list.
        return np.arange(length)
    # np.lexsort sorts by its last array first, so the first key goes last.
    return np.lexsort(codes[::-1])


def _sort_codes(key: pd.Index | pd.Series) -> np.ndarray:
    """Return each value's rank among the key's distinct values, with missing values last.

    A categorical becomes its values first, so it sorts by value and not by the
    order of its categories. Values of mixed types still get one fixed order.
    """
    if isinstance(key.dtype, pd.CategoricalDtype):
        key = key.astype(object)
    ordered = pd.Categorical(key, ordered=True)
    codes = ordered.codes.astype(np.int64)
    codes[codes < 0] = len(ordered.categories)
    return codes
