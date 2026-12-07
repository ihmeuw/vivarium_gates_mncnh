"""The comparison result and the parts that every output type shares."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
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

DEFAULT_RTOL = 1e-12
"""The default relative tolerance of the compare functions.

A package update can change float results by rounding. PR #411 found changes of
about 1e-16 relative in real results."""

DEFAULT_ATOL = 0.0
"""The default absolute tolerance of the compare functions."""


class ComparisonError(Exception):
    """The inputs cannot be compared.

    This is separate from a difference: a caller can treat it as a broken
    comparison, not a failed one.
    """


class InvalidLabelsError(Exception):
    """The labels of one side's data cannot be put in order.

    ``in_label_order`` raises it, and ``compare_items`` reports the item in
    ``Comparison.invalid``. It is not a ``ComparisonError``, because the data
    was read and the other items can still be compared.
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
    invalid: list[str] = field(default_factory=list)
    """Files or keys present on both sides whose data, on either side, has labels
    that cannot be put in order. See ``in_label_order``."""

    @property
    def equal(self) -> bool:
        """Whether the two outputs are equal.

        They are not equal if any list holds an item, ``invalid`` included.
        """
        return not (
            self.only_in_reference or self.only_in_candidate or self.different or self.invalid
        )


@dataclass(frozen=True)
class Tolerance:
    """How far a float value can move from its reference value and still be equal.

    See ``within_tolerance``. The default is exact equality.
    """

    rtol: float = 0.0
    atol: float = 0.0
    columns: tuple[Any, ...] | None = None
    """The frame columns that the tolerance applies to. ``None`` means every
    float column. The other columns of a frame must be exactly equal."""

    def __post_init__(self) -> None:
        if not (self.rtol >= 0 and self.atol >= 0):
            raise ValueError(
                f"rtol and atol must be zero or more, not rtol={self.rtol}, atol={self.atol}"
            )


EXACT = Tolerance()
"""Exact equality: float values must be equal."""


class WrittenNumber(float):
    """A float read from text, which keeps the text it was written in.

    ``check_equality`` compares two of them by their values within the
    tolerance, but the same value written another way, such as ``0.012`` and
    ``0.01200``, is not equal. That is a change in formatting, not in value.
    """

    text: str

    def __new__(cls, text: str) -> "WrittenNumber":
        number = super().__new__(cls, text)
        number.text = text
        return number

    def __repr__(self) -> str:
        return f"WrittenNumber({self.text!r})"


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
    tolerance: Tolerance = EXACT,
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
    the item's data. If ``load`` raises ``InvalidLabelsError`` for either side,
    the item is reported in ``Comparison.invalid`` and is not checked for
    equality. Any other error that ``load`` raises while reading becomes a
    ``ComparisonError`` that names the item.
    """
    comparison = Comparison()
    for item in sorted(set(reference) | set(candidate)):
        if item not in candidate:
            comparison.only_in_reference.append(item)
        elif item not in reference:
            comparison.only_in_candidate.append(item)
        else:
            try:
                with reraise_read_errors(item):
                    reference_data = load(reference[item], item)
                    candidate_data = load(candidate[item], item)
            except InvalidLabelsError:
                comparison.invalid.append(item)
                continue
            if not check_equality(reference_data, candidate_data, tolerance):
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


def within_tolerance(reference: Any, candidate: Any, tolerance: Tolerance) -> bool:
    """Whether two floats, or two float arrays of one shape, are equal within ``tolerance``.

    This is the one tolerance rule that every output type uses. A candidate
    value ``c`` is equal to its reference value ``r`` when
    ``|c - r| <= atol + rtol * |r|``, as in ``numpy.isclose``. The reference
    value sets the scale, so the rule is not symmetric. NaN is equal to NaN, and
    an infinity is equal only to the same infinity. With the default
    ``Tolerance``, values must be exactly equal.
    """
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    if reference.shape != candidate.shape:
        return False
    close = np.isclose(
        candidate, reference, rtol=tolerance.rtol, atol=tolerance.atol, equal_nan=True
    )
    return bool(close.all())


def check_equality(reference: Any, candidate: Any, tolerance: Tolerance = EXACT) -> bool:
    """Whether two values are equal, with float values equal within ``tolerance``.

    Frames and series must have the same labels, index names, and dtypes. Index
    and column labels are compared by value only, so their dtypes are ignored.
    Series names must also be equal. The float columns that ``tolerance``
    applies to are compared with ``within_tolerance``. The other columns must be
    exactly equal, as ``equals`` checks them, and NaN in the same place counts
    as equal.

    Other values are compared with ``==``, except that floats, also inside lists,
    tuples, and dicts, are compared with ``within_tolerance``. Two
    ``WrittenNumber`` values with the same value must also have the same text.
    """
    if type(reference) is not type(candidate):
        return False
    if isinstance(reference, pd.Series):
        return (
            reference.name == candidate.name
            and reference.index.names == candidate.index.names
            and _frames_equal(reference.to_frame(), candidate.to_frame(), tolerance)
        )
    if isinstance(reference, pd.DataFrame):
        return reference.index.names == candidate.index.names and _frames_equal(
            reference, candidate, tolerance
        )
    return _values_equal(reference, candidate, tolerance)


def _frames_equal(
    reference: pd.DataFrame, candidate: pd.DataFrame, tolerance: Tolerance
) -> bool:
    """Whether two frames are equal, with the float columns of ``tolerance`` within it.

    Index names are not checked here.
    """
    close = [
        position
        for position, (column, dtype) in enumerate(reference.dtypes.items())
        if isinstance(dtype, np.dtype)
        and dtype.kind == "f"
        and (tolerance.columns is None or column in tolerance.columns)
    ]
    exact = [position for position in range(reference.shape[1]) if position not in close]
    # equals also compares the index, even when no column is exact.
    return (
        reference.columns.equals(candidate.columns)
        and reference.iloc[:, exact].equals(candidate.iloc[:, exact])
        and all(
            reference.dtypes.iloc[position] == candidate.dtypes.iloc[position]
            and within_tolerance(
                reference.iloc[:, position].to_numpy(),
                candidate.iloc[:, position].to_numpy(),
                tolerance,
            )
            for position in close
        )
    )


def _values_equal(reference: Any, candidate: Any, tolerance: Tolerance) -> bool:
    """Compare two values with ``==``, but compare floats with ``within_tolerance``.

    Floats inside lists, tuples, and dicts are also compared with it.
    """
    if isinstance(reference, WrittenNumber) and isinstance(candidate, WrittenNumber):
        if float(reference) == float(candidate):
            return reference.text == candidate.text
        return within_tolerance(reference, candidate, tolerance)
    if isinstance(reference, (float, np.floating)) and isinstance(
        candidate, (float, np.floating)
    ):
        return within_tolerance(reference, candidate, tolerance)
    if isinstance(reference, (list, tuple)) and type(reference) is type(candidate):
        return len(reference) == len(candidate) and all(
            _values_equal(r, c, tolerance) for r, c in zip(reference, candidate)
        )
    if isinstance(reference, dict) and isinstance(candidate, dict):
        return reference.keys() == candidate.keys() and all(
            _values_equal(reference[key], candidate[key], tolerance) for key in reference
        )
    return bool(reference == candidate)


def in_label_order(frame: pd.DataFrame, row_columns: list[str]) -> pd.DataFrame:
    """Return ``frame`` with its index levels, rows, and columns in a fixed order.

    Two frames that hold the same data in a different row, column, or index
    level order come out the same, so ``check_equality`` does not report the
    order. Values, dtypes, and index names are not changed.

    - Index levels: put in order of their names. A multi-level index whose
      levels are all unnamed, or that repeats a level name, keeps its level
      order.
    - Rows: sorted by their labels, which are the index levels and
      ``row_columns``. An unnamed ``RangeIndex`` holds only row positions, so it
      is not a label, and it is numbered from 0 again after the sort. A frame
      with no row labels keeps its row order. When rows repeat the same labels,
      the tied rows are also sorted by their other columns, taken in the
      sorted order of the column labels.
    - Columns: sorted by their labels. Artifacts and parquet files cannot hold
      repeated column labels, so tied columns are not ordered further.

    Labels and data are sorted by value. A categorical is sorted by its values,
    not by the order of its categories. NaN sorts last.

    Parameters
    ----------
    frame
        The data of one item on one side.
    row_columns
        Columns that, with the index levels, identify a row.

    Raises
    ------
    InvalidLabelsError
        If the labels cannot be put in order: a multi-level index mixes named
        and unnamed levels, labels of one index level, of one row column, or of
        the columns mix types that cannot be ordered, or tied rows hold data
        that cannot be ordered.
    """
    frame = _in_level_order(frame)
    frame = _in_column_order(frame)
    return _in_row_order(frame, row_columns)


def _in_level_order(frame: pd.DataFrame) -> pd.DataFrame:
    """Put the levels of a multi-level index in order of their names."""
    names = list(frame.index.names)
    if len(names) < 2:
        return frame
    named = [name is not None for name in names]
    if any(named) and not all(named):
        raise InvalidLabelsError(f"index mixes named and unnamed levels: {names}")
    if len(set(names)) < len(names):
        # All levels unnamed (every name is None) or a repeated name.
        return frame
    try:
        order = sorted(names)
    except TypeError as error:
        raise InvalidLabelsError(
            f"index level names cannot be put in order: {error}"
        ) from error
    return frame.reorder_levels(order)


def _in_row_order(frame: pd.DataFrame, row_columns: list[str]) -> pd.DataFrame:
    """Sort the rows by their labels, and tied rows by their other columns.

    The other columns break ties in their stored order, so the columns must
    already be in label order.
    """
    renumber = isinstance(frame.index, pd.RangeIndex) and frame.index.name is None
    labels: list[pd.Index | pd.Series] = []
    if not renumber:
        labels += _levels(frame.index)
    labels += [frame[column] for column in row_columns]
    if not labels:
        return frame
    keys, what = labels, "row labels"
    if _key_table(labels).duplicated().any():
        keys = labels + [
            frame.iloc[:, position]
            for position, column in enumerate(frame.columns)
            if column not in row_columns
        ]
        what = "row labels and tied rows"
    frame = frame.iloc[_sorted_positions(_key_table(keys), what)]
    if renumber:
        frame = frame.reset_index(drop=True)
    return frame


def _in_column_order(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort the columns by their labels."""
    labels = _key_table(_levels(frame.columns))
    return frame.iloc[:, _sorted_positions(labels, "column labels")]


def _levels(index: pd.Index) -> list[pd.Index]:
    """Return the values of each level of ``index``."""
    return [index.get_level_values(level) for level in range(index.nlevels)]


def _key_table(keys: Sequence[pd.Index | pd.Series]) -> pd.DataFrame:
    """Return a frame with one column per sort key, so that it sorts by value.

    A categorical becomes its values, so it does not sort by the order of its
    categories.
    """
    columns = {}
    for position, key in enumerate(keys):
        values = key.array
        if isinstance(key.dtype, pd.CategoricalDtype):
            values = values.astype(object)
        columns[position] = values
    return pd.DataFrame(columns)


def _sorted_positions(keys: pd.DataFrame, what: str) -> np.ndarray:
    """Return the row positions that sort ``keys``, with a stable sort and NaN last.

    ``what`` names the sorted labels or data, for the error message.

    Each key is first sorted on its own. A sort by more than one key orders
    mixed types without an error, but a sort by one key raises a ``TypeError``.
    Missing values are not compared, so they do not cause an error.
    """
    try:
        for column in keys.columns:
            keys[column].sort_values(kind="stable", na_position="last")
        ordered = keys.sort_values(by=list(keys.columns), kind="stable", na_position="last")
    except TypeError as error:
        raise InvalidLabelsError(f"{what} cannot be put in order: {error}") from error
    return ordered.index.to_numpy()
