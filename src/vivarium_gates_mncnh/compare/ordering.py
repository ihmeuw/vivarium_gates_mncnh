"""Put a frame or a series in a fixed order, so that its order is not compared."""

from collections.abc import Iterable
from itertools import chain
from typing import TypeVar

import numpy as np
import pandas as pd

Data = TypeVar("Data", pd.DataFrame, pd.Series)
"""A frame or a series, the two kinds of data that ``in_label_order`` orders."""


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
