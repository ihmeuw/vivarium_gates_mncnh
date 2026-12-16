from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from vivarium_gates_mncnh.compare.equality import _within_tolerance, check_equality
from vivarium_gates_mncnh.compare.sorting import in_label_order

from .helpers import (
    above_tolerance,
    below_tolerance,
    floats_below_tolerance,
    labelled_frame,
    labelled_series,
    shard,
)


def test_series_renamed() -> None:
    series = pd.Series([0.1, 0.3], name="value")
    assert check_equality(series, series.copy())
    assert not check_equality(series, series.rename("count"))


def test_within_tolerance_below_and_above_rtol() -> None:
    """A value moved by less than rtol relative is equal, and one moved by more is not."""
    assert _within_tolerance(0.1, below_tolerance(0.1), rtol=1e-12, atol=0.0)
    assert not _within_tolerance(0.1, above_tolerance(0.1), rtol=1e-12, atol=0.0)

    reference = np.array([0.1, 0.3, 2.5])
    moved = np.nextafter(reference, np.inf)
    assert _within_tolerance(reference, moved, rtol=1e-12, atol=0.0)
    moved[1] = above_tolerance(0.3)
    assert not _within_tolerance(reference, moved, rtol=1e-12, atol=0.0)


def test_within_tolerance_atol_for_zero_reference() -> None:
    """With atol=0, a reference of 0 equals only 0. With atol set, a small value equals 0."""
    smallest = float(np.finfo(np.float64).smallest_subnormal)
    assert _within_tolerance(0.0, 0.0, rtol=1e-12, atol=0.0)
    assert not _within_tolerance(0.0, smallest, rtol=1e-12, atol=0.0)
    assert not _within_tolerance(0.0, 1e-15, rtol=1e-12, atol=0.0)

    assert _within_tolerance(0.0, 1e-15, rtol=1e-12, atol=1e-14)
    assert _within_tolerance(0.0, -1e-15, rtol=1e-12, atol=1e-14)
    assert not _within_tolerance(0.0, 1e-13, rtol=1e-12, atol=1e-14)


def test_within_tolerance_nan_and_infinity() -> None:
    """NaN equals NaN, NaN does not equal a number, and an infinity equals only the same infinity."""
    assert _within_tolerance(np.nan, np.nan, rtol=1e-12, atol=0.0)
    assert not _within_tolerance(np.nan, 0.1, rtol=1e-12, atol=0.0)
    assert not _within_tolerance(0.1, np.nan, rtol=1e-12, atol=0.0)

    assert _within_tolerance(np.inf, np.inf, rtol=1e-12, atol=0.0)
    assert _within_tolerance(-np.inf, -np.inf, rtol=1e-12, atol=0.0)
    assert not _within_tolerance(np.inf, -np.inf, rtol=1e-12, atol=0.0)
    assert not _within_tolerance(-np.inf, np.inf, rtol=1e-12, atol=0.0)
    # No tolerance makes a finite value equal to an infinity.
    for infinity, finite in [(np.inf, 1e308), (-np.inf, -1e308)]:
        assert not _within_tolerance(infinity, finite, rtol=1.0, atol=1.0)
        assert not _within_tolerance(finite, infinity, rtol=1.0, atol=1.0)

    reference = np.array([np.nan, np.inf, 0.1])
    assert _within_tolerance(reference, reference.copy(), rtol=1e-12, atol=0.0)
    assert not _within_tolerance(
        reference, np.array([0.1, np.inf, 0.1]), rtol=1e-12, atol=0.0
    )


def test_within_tolerance_scale_is_the_reference_value() -> None:
    """The relative tolerance is scaled by the reference value, not the candidate value."""
    # |1 - 2| = 1 is within 0.6 * |2| = 1.2, but not within 0.6 * |1| = 0.6.
    assert _within_tolerance(2.0, 1.0, rtol=0.6, atol=0.0)
    assert not _within_tolerance(1.0, 2.0, rtol=0.6, atol=0.0)


def test_within_tolerance_shape_mismatch_is_not_equal() -> None:
    """Two float arrays of different shapes are not equal."""
    # The tolerance is large, so only the shapes can make these unequal.
    one = np.array([0.1])
    two = np.array([0.1, 0.1])
    assert not _within_tolerance(two, one, rtol=1.0, atol=1.0)
    assert not _within_tolerance(one, two, rtol=1.0, atol=1.0)
    assert not _within_tolerance(two, two.reshape(1, 2), rtol=1.0, atol=1.0)


def test_check_equality_without_tolerance_is_exact() -> None:
    """Called without a tolerance, check_equality reports a one-ULP change, as on the base."""
    frame = labelled_frame()
    moved = floats_below_tolerance(frame)
    assert check_equality(frame, frame.copy())
    assert not check_equality(frame, moved)
    assert not check_equality(frame["draw_0"], moved["draw_0"])
    assert not check_equality(0.1, below_tolerance(0.1))
    assert not check_equality({"age_start": 7.0}, {"age_start": below_tolerance(7.0)})
    assert not check_equality([0.1], [below_tolerance(0.1)])


def test_check_equality_float_column_within_tolerance() -> None:
    """A frame whose float column moved by one ULP is equal with rtol=1e-12."""
    frame = labelled_frame()
    assert check_equality(frame, floats_below_tolerance(frame), rtol=1e-12)

    # A shard also has categorical, string, and integer columns, which are unchanged.
    frame = shard("deaths", 0)
    assert check_equality(frame, floats_below_tolerance(frame), rtol=1e-12)


def test_check_equality_float_column_above_tolerance() -> None:
    """A frame whose float column moved by 1e-9 relative is not equal with rtol=1e-12."""
    frame = labelled_frame()
    changed = frame.copy()
    changed.loc[(0, "Female"), "draw_0"] = above_tolerance(0.1)
    assert not check_equality(frame, changed, rtol=1e-12)


def test_check_equality_nan_in_same_place_and_nan_against_number() -> None:
    """With a tolerance, NaN in the same place is equal, and NaN against a number is not."""
    frame = pd.DataFrame({"sex": ["Female", "Male"], "value": [np.nan, 0.3]})
    number = frame.assign(value=[0.1, 0.3])
    assert check_equality(frame, frame.copy(), rtol=1e-12)
    assert not check_equality(frame, number, rtol=1e-12)
    assert not check_equality(number, frame, rtol=1e-12)
    assert not check_equality(frame, number, rtol=1.0, atol=1.0)


def test_check_equality_float_label_is_exact() -> None:
    """A float index label moved by one ULP is not equal, even with a tolerance."""
    frame = pd.DataFrame({"age_start": [0.0, 0.5], "draw_0": [0.1, 0.3]}).set_index(
        "age_start"
    )
    moved = frame.set_axis(pd.Index([0.0, below_tolerance(0.5)], name="age_start"))
    assert not check_equality(frame, moved, rtol=1e-12)
    assert not check_equality(frame, moved, rtol=1.0, atol=1.0)


def test_check_equality_dtype_change_still_differs() -> None:
    """A float64 column that becomes float32 with equal values is not equal, even with a tolerance."""
    # 0.5 and 0.25 are exact in float32, so the values are equal.
    frame = pd.DataFrame({"sex": ["Female", "Male"], "draw_0": [0.5, 0.25]})
    as_float32 = frame.astype({"draw_0": "float32"})
    assert (as_float32["draw_0"] == frame["draw_0"]).all()
    assert not check_equality(frame, as_float32, rtol=1e-12)
    assert not check_equality(frame, as_float32, rtol=1.0, atol=1.0)


def test_check_equality_integer_and_string_columns_are_exact() -> None:
    """Integer and string columns must be exactly equal, even with a tolerance."""
    frame = pd.DataFrame({"sex": ["Female", "Male"], "count": [3, 4], "value": [0.1, 0.3]})
    # This tolerance lets a float column move by 1, so only exactness can report a change.
    assert check_equality(frame, frame.assign(value=[1.1, 0.3]), rtol=1.0, atol=1.0)
    assert not check_equality(frame, frame.assign(count=[3, 5]), rtol=1.0, atol=1.0)
    assert not check_equality(frame, frame.assign(sex=["Female", "male"]), rtol=1.0, atol=1.0)


def test_check_equality_tolerance_columns_limits_the_tolerance() -> None:
    """With tolerance_columns set, only those float columns get the tolerance, and other float columns are exact."""
    frame = labelled_frame()
    moved_0 = frame.assign(draw_0=np.nextafter(frame["draw_0"].to_numpy(), np.inf))
    moved_1 = frame.assign(draw_1=np.nextafter(frame["draw_1"].to_numpy(), np.inf))
    assert check_equality(frame, moved_0, rtol=1e-12, tolerance_columns=["draw_0"])
    assert not check_equality(frame, moved_1, rtol=1e-12, tolerance_columns=["draw_0"])
    assert check_equality(
        frame,
        floats_below_tolerance(frame),
        rtol=1e-12,
        tolerance_columns=["draw_0", "draw_1"],
    )
    assert not check_equality(frame, moved_0, rtol=1e-12, tolerance_columns=[])


def test_check_equality_duplicate_column_labels_compared_in_pairs() -> None:
    """Columns with the same label are compared in pairs, each with its own tolerance."""
    frame = labelled_frame()
    doubled = pd.concat([frame, frame], axis=1)
    assert list(doubled.columns) == ["draw_0", "draw_1", "draw_0", "draw_1"]

    # Move only the second copy of draw_0, at position 2, by one ULP.
    moved = doubled.copy()
    moved.iloc[:, 2] = np.nextafter(doubled.iloc[:, 2].to_numpy(), np.inf)
    assert check_equality(doubled, moved, rtol=1e-12)
    assert not check_equality(doubled, moved, rtol=1e-12, tolerance_columns=["draw_1"])

    # Move only the second copy of draw_1, at position 3, by 1e-9 relative.
    changed = doubled.copy()
    changed.iloc[:, 3] = doubled.iloc[:, 3].to_numpy() * (1 + 1e-9)
    assert not check_equality(doubled, changed, rtol=1e-12)


def test_check_equality_nullable_float_column_within_tolerance() -> None:
    """A nullable Float64 column or series gets the tolerance, and <NA> is equal only to <NA>."""

    def nullable(values: list[Any]) -> pd.DataFrame:
        return pd.DataFrame(
            {"sex": ["Female", "Male"], "value": pd.array(values, dtype="Float64")}
        )

    frame = nullable([0.1, 0.3])
    assert check_equality(frame, nullable([below_tolerance(0.1), 0.3]), rtol=1e-12)
    assert not check_equality(frame, nullable([above_tolerance(0.1), 0.3]), rtol=1e-12)

    missing = nullable([pd.NA, 0.3])
    assert check_equality(missing, nullable([pd.NA, 0.3]), rtol=1e-12)
    assert not check_equality(missing, frame, rtol=1e-12)
    assert not check_equality(frame, missing, rtol=1e-12)

    series = pd.Series(pd.array([0.1, 0.3], dtype="Float64"), name="value")
    moved = pd.Series(pd.array([below_tolerance(0.1), 0.3], dtype="Float64"), name="value")
    assert check_equality(series, moved, rtol=1e-12)


def test_check_equality_missing_value_differs_from_nan() -> None:
    """For a pyarrow float column or series, a missing value differs from NaN at any tolerance."""

    def arrow_floats(values: list[float | None]) -> pd.api.extensions.ExtensionArray:
        return pd.array(pa.array(values), dtype=pd.ArrowDtype(pa.float64()))

    def as_frame(values: pd.api.extensions.ExtensionArray) -> pd.DataFrame:
        return pd.DataFrame({"sex": ["Female", "Male"], "value": values})

    missing = arrow_floats([None, 0.3])
    nan = arrow_floats([float("nan"), 0.3])
    for reference, candidate in [
        (as_frame(missing), as_frame(nan)),
        (pd.Series(missing, name="value"), pd.Series(nan, name="value")),
    ]:
        assert not check_equality(reference, candidate)
        assert not check_equality(reference, candidate, rtol=1.0, atol=1.0)

    moved = arrow_floats([None, below_tolerance(0.3)])
    assert check_equality(as_frame(missing), as_frame(moved), rtol=1e-12)
    assert check_equality(
        pd.Series(missing, name="value"), pd.Series(moved, name="value"), rtol=1e-12
    )


def test_check_equality_float_series_within_tolerance() -> None:
    """A float series moved by one ULP is equal with a tolerance, and its name and index still count."""
    series = labelled_series()
    moved = pd.Series(
        np.nextafter(series.to_numpy(), np.inf), index=series.index, name=series.name
    )
    assert check_equality(series, moved, rtol=1e-12)
    assert not check_equality(series, moved.rename("other"), rtol=1e-12)
    assert not check_equality(series, moved.rename_axis(["age", "sex_id"]), rtol=1e-12)
    assert not check_equality(series, moved.rename(index={"Male": "male"}), rtol=1e-12)

    # With tolerance_columns set, a series gets the tolerance only if the list holds its name.
    assert check_equality(series, moved, rtol=1e-12, tolerance_columns=["value"])
    assert not check_equality(series, moved, rtol=1e-12, tolerance_columns=[])
    assert not check_equality(series, moved, rtol=1e-12, tolerance_columns=["other"])


def test_check_equality_single_float_within_tolerance() -> None:
    """A single float moved by one ULP is equal with a tolerance, and one moved by 1e-9 relative is not."""
    assert check_equality(0.1, below_tolerance(0.1), rtol=1e-12)
    assert not check_equality(0.1, above_tolerance(0.1), rtol=1e-12)

    reference = np.float64(0.1)
    assert check_equality(reference, np.nextafter(reference, np.inf), rtol=1e-12)
    assert not check_equality(reference, reference * (1 + 1e-9), rtol=1e-12)


def test_check_equality_floats_in_dicts_and_lists_within_tolerance() -> None:
    """Floats inside dicts and lists, also nested, are equal within the tolerance."""
    reference = {
        "yld_only": False,
        "age_start": 7.0,
        "bounds": [0.1, 0.3],
        "nested": {"rates": (0.2, [0.4])},
    }
    candidate = {
        "yld_only": False,
        "age_start": below_tolerance(7.0),
        "bounds": [below_tolerance(0.1), below_tolerance(0.3)],
        "nested": {"rates": (below_tolerance(0.2), [below_tolerance(0.4)])},
    }
    assert check_equality(reference, candidate, rtol=1e-12)
    changed = {
        **candidate,
        "nested": {"rates": (below_tolerance(0.2), [above_tolerance(0.4)])},
    }
    assert not check_equality(reference, changed, rtol=1e-12)

    # numpy floats inside a list get the tolerance too.
    assert check_equality(
        [np.float64(0.1), {"x": 0.3}],
        [np.nextafter(np.float64(0.1), np.inf), {"x": below_tolerance(0.3)}],
        rtol=1e-12,
    )


def test_check_equality_list_order_and_other_values_stay_exact() -> None:
    """List order, dict keys, strings, and integers stay exact, and an int and an equal float compare as with ==."""
    assert not check_equality(["sex", "year_start"], ["year_start", "sex"], rtol=1e-12)
    assert not check_equality([0.1, 0.3], [0.3, 0.1], rtol=1e-12)
    assert not check_equality({"x": [0.1]}, {"x": (0.1,)}, rtol=1e-12)
    assert not check_equality([0.1], [0.1, 0.1], rtol=1e-12)
    assert not check_equality({"a": 0.1}, {"b": 0.1}, rtol=1e-12)
    assert not check_equality({"a": 0.1}, {"a": 0.1, "b": 0.1}, rtol=1e-12)

    # Within atol=1, floats this far apart would be equal, so only exactness reports these.
    assert not check_equality(["Female"], ["female"], rtol=1e-12, atol=1.0)
    assert not check_equality({"draws": 7}, {"draws": 8}, rtol=1e-12, atol=1.0)
    assert not check_equality({"yld_only": False}, {"yld_only": True}, rtol=1e-12, atol=1.0)

    assert check_equality({"draws": 7}, {"draws": 7.0}, rtol=1e-12)
    assert check_equality({"draws": 7.0}, {"draws": 7}, rtol=1e-12)


def test_check_equality_tied_rows_swapped_within_tolerance_differ() -> None:
    """Two rows with tied labels whose order swaps after a change within the tolerance are reported as different."""
    low, high = 0.1, below_tolerance(0.1)
    reference = pd.DataFrame(
        {"draw_0": [low, high], "draw_1": [1.0, 2.0]},
        index=pd.Index(["Female", "Female"], name="sex"),
    )
    # Each draw_0 value moves by one ULP, so the two rows trade places when sorted.
    candidate = reference.assign(draw_0=[high, low])
    # Paired by position, the change is within the tolerance.
    assert check_equality(reference, candidate, rtol=1e-12)
    # Sorted, the rows pair wrongly, and draw_1 differs.
    assert not check_equality(
        in_label_order(reference), in_label_order(candidate), rtol=1e-12
    )
