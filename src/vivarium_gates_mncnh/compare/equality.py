"""Whether two values are equal, with float data equal within a tolerance."""

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RTOL = 1e-12
DEFAULT_ATOL = 0.0


def check_equality(
    reference: Any,
    candidate: Any,
    *,
    rtol: float = 0.0,
    atol: float = 0.0,
    tolerance_columns: list[Any] | None = None,
) -> bool:
    """Whether two values are equal, with float data equal within a tolerance.

    The two values must have the same type. With the defaults, they must be
    exactly equal.

    Frames and series must have the same index names, and their index and
    column labels must be equal by value, so the dtypes of labels are ignored.
    Labels never get the tolerance. Each column must have the same dtype on
    both sides. A float column gets the tolerance when ``tolerance_columns`` is
    ``None`` or holds its label: its values are compared with
    ``_within_tolerance``. Every other column must be exactly equal, and NaN in
    the same place counts as equal. In a float column, a missing value must be
    in the same place on both sides. For a pyarrow float dtype, a missing value
    and NaN are different values at any tolerance. For other float dtypes, they
    are the same value. A series must also have the same name, and
    a float series gets the tolerance when ``tolerance_columns`` is ``None`` or
    holds its name.

    A float, alone or inside a dict, list, or tuple, is compared with
    ``_within_tolerance``. A dict must have the same keys, and a list or tuple
    the same type and length, with its items compared in order. Any other value
    is compared with ``==``.

    Rows whose labels tie are paired by the order that ``in_label_order`` puts
    them in. A change within the tolerance can put two tied rows in a different
    order on the two sides. The rows are then paired wrongly and reported as
    different, so the change is not hidden.

    Parameters
    ----------
    reference, candidate
        The data of one item on each side.
    rtol, atol
        The relative and absolute tolerance. See ``_within_tolerance``.
    tolerance_columns
        The labels of the frame columns, or the names of the series, that get the
        tolerance. ``None`` means every float column and every float series.
    """
    if type(reference) is not type(candidate):
        return False
    if isinstance(reference, pd.DataFrame):
        return _frames_equal(
            reference=reference,
            candidate=candidate,
            rtol=rtol,
            atol=atol,
            tolerance_columns=tolerance_columns,
        )
    if isinstance(reference, pd.Series):
        return _series_equal(
            reference=reference,
            candidate=candidate,
            rtol=rtol,
            atol=atol,
            tolerance_columns=tolerance_columns,
        )
    return _values_equal(reference=reference, candidate=candidate, rtol=rtol, atol=atol)


def _frames_equal(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    rtol: float,
    atol: float,
    tolerance_columns: list[Any] | None,
) -> bool:
    """Whether two frames are equal, with the float columns that get the tolerance."""
    if not (
        _labels_equal(reference=reference, candidate=candidate)
        and reference.columns.equals(candidate.columns)
        and reference.dtypes.equals(candidate.dtypes)
    ):
        return False
    # A mask by position, not label, so that duplicate labels are compared in pairs.
    tolerance_mask = np.array(
        [
            pd.api.types.is_float_dtype(dtype)
            and (tolerance_columns is None or label in tolerance_columns)
            for label, dtype in zip(reference.columns, reference.dtypes)
        ],
        dtype=bool,
    )
    return _floats_equal(
        reference=reference.iloc[:, tolerance_mask],
        candidate=candidate.iloc[:, tolerance_mask],
        rtol=rtol,
        atol=atol,
    ) and reference.iloc[:, ~tolerance_mask].equals(candidate.iloc[:, ~tolerance_mask])


def _labels_equal(
    reference: pd.DataFrame | pd.Series, candidate: pd.DataFrame | pd.Series
) -> bool:
    """Whether two frames or series have the same index names and index labels by value."""
    return reference.index.names == candidate.index.names and reference.index.equals(
        candidate.index
    )


def _series_equal(
    reference: pd.Series,
    candidate: pd.Series,
    *,
    rtol: float,
    atol: float,
    tolerance_columns: list[Any] | None,
) -> bool:
    """Whether two series are equal, with the tolerance for a float series.

    The names, index labels, and dtypes must be equal. A float series, numpy or
    nullable, gets the tolerance when ``tolerance_columns`` is ``None`` or holds
    its name. Any other series must be exactly equal, with NaN in the same place
    equal.
    """
    if not (
        reference.name == candidate.name
        and _labels_equal(reference=reference, candidate=candidate)
        and reference.dtype == candidate.dtype
    ):
        return False
    use_tolerance = tolerance_columns is None or reference.name in tolerance_columns
    if pd.api.types.is_float_dtype(reference.dtype) and use_tolerance:
        return _floats_equal(reference=reference, candidate=candidate, rtol=rtol, atol=atol)
    return reference.equals(candidate)


def _floats_equal(
    reference: pd.DataFrame | pd.Series,
    candidate: pd.DataFrame | pd.Series,
    *,
    rtol: float,
    atol: float,
) -> bool:
    """Whether two float frames or series of one shape are equal within a tolerance.

    Missing values must be in the same places. For a pyarrow float dtype, a
    missing value and NaN are different values, and both become NaN below.
    """
    if not np.array_equal(reference.isna().to_numpy(), candidate.isna().to_numpy()):
        return False
    return _within_tolerance(
        reference=reference.to_numpy(dtype="float64", na_value=np.nan),
        candidate=candidate.to_numpy(dtype="float64", na_value=np.nan),
        rtol=rtol,
        atol=atol,
    )


def _values_equal(reference: Any, candidate: Any, *, rtol: float, atol: float) -> bool:
    """Whether two values that are not frames or series are equal.

    Floats get the tolerance, dicts and lists or tuples are compared item by
    item, and anything else with ``==``.
    """
    if isinstance(reference, (float, np.floating)) and isinstance(
        candidate, (float, np.floating)
    ):
        return _within_tolerance(
            reference=reference, candidate=candidate, rtol=rtol, atol=atol
        )
    if isinstance(reference, dict) and isinstance(candidate, dict):
        return reference.keys() == candidate.keys() and all(
            _values_equal(
                reference=reference[key], candidate=candidate[key], rtol=rtol, atol=atol
            )
            for key in reference
        )
    if isinstance(reference, (list, tuple)) and isinstance(candidate, (list, tuple)):
        return (
            type(reference) is type(candidate)
            and len(reference) == len(candidate)
            and all(
                _values_equal(reference=r, candidate=c, rtol=rtol, atol=atol)
                for r, c in zip(reference, candidate)
            )
        )
    return bool(reference == candidate)


def _within_tolerance(reference: Any, candidate: Any, rtol: float, atol: float) -> bool:
    """Whether two floats, or two float arrays of one shape, are equal within a tolerance.

    A candidate value ``c`` is equal to its reference value ``r`` when
    ``|c - r| <= atol + rtol * |r|``, as in ``numpy.isclose``. The reference
    value sets the scale. NaN is equal to NaN, and an infinity is equal only to
    the same infinity. Arrays of different shapes are not equal.
    """
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape:
        return False
    # numpy.isclose scales rtol by its second argument, so the reference goes second.
    return bool(np.isclose(candidate, reference, rtol=rtol, atol=atol, equal_nan=True).all())
