from typing import Any

import numpy as np
import pandas as pd
import pytest

from vivarium_gates_mncnh.compare.ordering import in_label_order
from vivarium_gates_mncnh.compare.utilities import check_equality

from .helpers import (
    in_other_order,
    labelled_frame,
    labelled_series,
    shard,
    shard_in_other_order,
)


def test_in_label_order_other_order_comes_out_the_same() -> None:
    """Frames that differ only in row, column, and index level order come out equal."""
    frame = labelled_frame()
    result = in_label_order(in_other_order(frame))
    assert list(result.index.names) == ["age", "sex"]
    assert list(result.columns) == ["draw_0", "draw_1"]
    assert check_equality(result, frame)

    frame = shard("deaths", 0)
    result = in_label_order(shard_in_other_order(frame))
    assert list(result.columns) == sorted(frame.columns)
    assert check_equality(result, in_label_order(frame))


def test_in_label_order_keeps_values_dtypes_and_index_names() -> None:
    """Sorting changes no value, no dtype, and no index name."""
    frame = pd.DataFrame(
        {
            "year": np.array([2024, 2023], dtype="int32"),
            "sex": ["Male", "Female"],
            "rate": np.array([0.3, 0.1], dtype="float32"),
            "count": np.array([3, 1], dtype="int16"),
        }
    ).set_index(["year", "sex"])
    expected = pd.DataFrame(
        {
            "sex": ["Female", "Male"],
            "year": np.array([2023, 2024], dtype="int32"),
            "count": np.array([1, 3], dtype="int16"),
            "rate": np.array([0.1, 0.3], dtype="float32"),
        }
    ).set_index(["sex", "year"])
    result = in_label_order(frame)
    assert list(result.index.names) == ["sex", "year"]
    assert result.dtypes.to_dict() == frame.dtypes.to_dict()
    for name in ["sex", "year"]:
        assert (
            result.index.get_level_values(name).dtype
            == frame.index.get_level_values(name).dtype
        )
    assert check_equality(result, expected)

    frame = shard_in_other_order(shard("deaths", 0))
    result = in_label_order(frame)
    assert result.dtypes.to_dict() == frame.dtypes.to_dict()
    assert result.index.names == [None]
    assert result["value"].tolist() == [0.1, 0.1 * 3]


@pytest.mark.parametrize(
    "index",
    [
        pytest.param(pd.RangeIndex(2), id="from_zero"),
        pytest.param(pd.RangeIndex(1, -1, -1), id="reversed"),
        pytest.param(pd.RangeIndex(10, 12), id="from_ten"),
    ],
)
def test_in_label_order_renumbers_unnamed_range_index(index: pd.RangeIndex) -> None:
    """An unnamed RangeIndex is not a row label and is numbered from 0 after the sort."""
    frame = pd.DataFrame({"sex": ["Male", "Female"], "value": [0.3, 0.1]}, index=index)
    result = in_label_order(frame)
    expected = pd.DataFrame({"sex": ["Female", "Male"], "value": [0.1, 0.3]})
    assert isinstance(result.index, pd.RangeIndex)
    assert list(result.index) == [0, 1]
    assert check_equality(result, expected)


def test_in_label_order_keeps_named_index_as_row_labels() -> None:
    """A named or non-range index stays and is sorted with the rows, before the columns."""
    # A named RangeIndex is a row label, so its values are kept and sorted.
    frame = pd.DataFrame({"value": [0.3, 0.1]}, index=pd.RangeIndex(1, -1, -1, name="row"))
    result = in_label_order(frame)
    assert result.index.name == "row"
    assert list(result.index) == [0, 1]
    assert result["value"].tolist() == [0.1, 0.3]

    # An unnamed index that is not a RangeIndex is a row label too, and is not renumbered.
    for labels, expected in [(["b", "a"], ["a", "b"]), ([5, 3], [3, 5])]:
        frame = pd.DataFrame({"value": [0.3, 0.1]}, index=pd.Index(labels))
        result = in_label_order(frame)
        assert list(result.index) == expected
        assert result["value"].tolist() == [0.1, 0.3]

    # The index is sorted first, then the columns.
    frame = pd.DataFrame(
        {"age": [1, 0, 1, 0], "value": [0.4, 0.3, 0.2, 0.1]},
        index=pd.Index(["Male", "Male", "Female", "Female"], name="sex"),
    )
    other = frame.iloc[[1, 2, 0, 3]]
    result = in_label_order(frame)
    assert result.index.name == "sex"
    assert sorted(zip(result.index, result["age"], result["value"])) == sorted(
        zip(frame.index, frame["age"], frame["value"])
    )
    assert check_equality(in_label_order(other), result)


def test_in_label_order_sorts_unordered_categorical_by_value() -> None:
    """Unordered categoricals whose categories are listed in another order come out equal."""
    reference = pd.DataFrame(
        {
            "sex": pd.Categorical(["Female", "Male"], categories=["Female", "Male"]),
            "value": [0.1, 0.3],
        }
    )
    candidate = pd.DataFrame(
        {
            "sex": pd.Categorical(["Male", "Female"], categories=["Male", "Female"]),
            "value": [0.3, 0.1],
        }
    )
    assert check_equality(
        in_label_order(reference),
        in_label_order(candidate),
    )
    assert check_equality(
        in_label_order(reference.set_index("sex")),
        in_label_order(candidate.set_index("sex")),
    )


def test_in_label_order_ordered_categorical_with_other_category_order_differs() -> None:
    """Ordered categoricals whose categories are listed in another order still differ."""
    reference = pd.DataFrame(
        {
            "sex": pd.Categorical(
                ["Female", "Male"], categories=["Female", "Male"], ordered=True
            ),
            "value": [0.1, 0.3],
        }
    )
    candidate = pd.DataFrame(
        {
            "sex": pd.Categorical(
                ["Male", "Female"], categories=["Male", "Female"], ordered=True
            ),
            "value": [0.3, 0.1],
        }
    )
    assert not check_equality(
        in_label_order(reference),
        in_label_order(candidate),
    )


def test_in_label_order_nan_row_label_sorts_last() -> None:
    """A row with NaN in a label sorts last, so the same rows in another order come out equal."""
    frame = pd.DataFrame({"age": [0.0, 1.0, np.nan], "value": [0.1, 0.2, 0.3]})
    other = frame.iloc[[2, 0, 1]].reset_index(drop=True)
    assert check_equality(in_label_order(other), frame)

    indexed = frame.set_index("age")
    assert check_equality(in_label_order(indexed.iloc[[2, 0, 1]]), indexed)


def test_in_label_order_without_index_labels_sorts_rows_by_columns() -> None:
    """A frame with an unnamed RangeIndex has its rows sorted by its columns, in label order."""
    frame = pd.DataFrame({"b": [0.3, 0.1], "a": [2, 1]})
    expected = pd.DataFrame({"a": [1, 2], "b": [0.1, 0.3]})
    assert check_equality(in_label_order(frame), expected)
    assert check_equality(in_label_order(frame.iloc[::-1].reset_index(drop=True)), expected)


def test_in_label_order_sorts_repeated_row_labels_by_data() -> None:
    """Rows with the same labels are also sorted by their other columns."""
    frame = pd.DataFrame(
        {"draw_0": [0.1, 0.1, 0.2, 0.3], "draw_1": [1.0, 2.0, 0.5, 0.0]},
        index=pd.Index(["Female", "Female", "Female", "Male"], name="sex"),
    )
    other = frame.iloc[[3, 1, 2, 0]]
    assert check_equality(in_label_order(other), frame)

    flat = frame.reset_index()[["draw_0", "draw_1", "sex"]]
    other = flat.iloc[[3, 1, 2, 0]].reset_index(drop=True)
    assert check_equality(in_label_order(other), flat)


def test_in_label_order_nan_in_string_labels_is_valid() -> None:
    """A string label with NaN does not raise, sorts last, and other row orders come out equal."""
    frame = pd.DataFrame({"sex": ["Female", "Male", np.nan], "value": [0.1, 0.2, 0.3]})
    other = frame.iloc[[2, 1, 0]].reset_index(drop=True)
    result = in_label_order(other)
    assert result["sex"].iloc[:2].tolist() == ["Female", "Male"]
    assert pd.isna(result["sex"].iloc[2])
    assert check_equality(result, frame)

    indexed = frame.set_index("sex")
    result = in_label_order(indexed.iloc[[2, 1, 0]])
    assert list(result.index[:2]) == ["Female", "Male"]
    assert pd.isna(result.index[2])
    assert check_equality(result, indexed)


@pytest.mark.parametrize(
    "names",
    [pytest.param([None, None], id="all_unnamed"), pytest.param(["x", "x"], id="repeated")],
)
def test_in_label_order_keeps_level_order_without_distinct_names(names: list[Any]) -> None:
    """A multi-level index with all levels unnamed, or a repeated level name, keeps its level order."""
    frame = pd.DataFrame(
        {"draw_0": [0.1, 0.3]},
        index=pd.MultiIndex.from_arrays([["Female", "Male"], [2024, 2023]], names=names),
    )
    result = in_label_order(frame.iloc[::-1])
    assert list(result.index.names) == names
    assert check_equality(result, frame)

    swapped = frame.swaplevel(0, 1)
    assert not check_equality(in_label_order(swapped), result)


def test_in_label_order_keeps_level_order_with_mixed_named_and_unnamed_levels() -> None:
    """A multi-level index that mixes named and unnamed levels keeps its level order and is sorted."""
    frame = pd.DataFrame(
        {"draw_0": [0.1, 0.3]},
        index=pd.MultiIndex.from_arrays(
            [["Female", "Male"], [2023, 2023]], names=["sex", None]
        ),
    )
    result = in_label_order(frame.iloc[::-1])
    assert list(result.index.names) == ["sex", None]
    assert check_equality(result, frame)
    assert not check_equality(in_label_order(frame.swaplevel(0, 1)), result)


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param(
            pd.DataFrame(
                {"value": [0.1, 0.3, 0.5]},
                index=pd.Index(["a", 1, "b"], dtype=object, name="key"),
            ),
            id="index",
        ),
        pytest.param(
            pd.DataFrame(
                {"value": [0.1, 0.3, 0.5]},
                index=pd.MultiIndex.from_arrays(
                    [["a", 1, "b"], [2023, 2023, 2023]], names=["key", "year"]
                ),
            ),
            id="index_level",
        ),
        pytest.param(
            pd.DataFrame(
                {"key": pd.Series(["a", 1, "b"], dtype=object), "value": [0.1, 0.3, 0.5]}
            ),
            id="column",
        ),
        pytest.param(
            pd.DataFrame([[0.1, 0.3, 0.5]], columns=pd.Index(["a", 1, "b"], dtype=object)),
            id="column_labels",
        ),
    ],
)
def test_in_label_order_sorts_mixed_types(frame: pd.DataFrame) -> None:
    """Labels or values of mixed types get one fixed order, so other orders come out equal."""
    other = frame.iloc[::-1, ::-1]
    if isinstance(frame.index, pd.RangeIndex):
        other = other.reset_index(drop=True)
    assert check_equality(in_label_order(other), in_label_order(frame))


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param(
            pd.DataFrame(
                {"data": pd.Series(["x", 1, "y"], dtype=object, index=["a", "a", "a"])}
            ).rename_axis("key"),
            id="tied_index",
        ),
        pytest.param(
            pd.DataFrame(
                {"key": ["a", "a", "a"], "data": pd.Series(["x", 1, "y"], dtype=object)}
            ),
            id="tied_column",
        ),
    ],
)
def test_in_label_order_sorts_tied_rows_with_mixed_types(frame: pd.DataFrame) -> None:
    """Rows with the same labels and data of mixed types get one fixed order."""
    other = frame.iloc[[2, 0, 1]]
    if isinstance(frame.index, pd.RangeIndex):
        other = other.reset_index(drop=True)
    assert check_equality(in_label_order(other), in_label_order(frame))


def test_in_label_order_tied_rows_ignore_column_order() -> None:
    """Rows with repeated labels come out in the same order when the columns are stored in another order."""
    # Sorting tied rows by draw_0 first gives rows [0, 1]; by draw_1 first gives [1, 0].
    indexed = pd.DataFrame(
        {"draw_0": [1.0, 2.0], "draw_1": [2.0, 1.0]}, index=pd.Index(["a", "a"])
    )
    swapped = indexed[["draw_1", "draw_0"]]
    assert check_equality(in_label_order(swapped), in_label_order(indexed))

    # Sorting tied rows by value first gives rows [0, 1]; by extra first gives [1, 0].
    flat = pd.DataFrame(
        {"measure": ["deaths", "deaths"], "value": [0.1, 0.3], "extra": [5, 4]}
    )
    reordered = flat[["extra", "value", "measure"]]
    assert check_equality(
        in_label_order(reordered),
        in_label_order(flat),
    )


def test_in_label_order_series_in_other_order_comes_out_the_same() -> None:
    """A series in another index level and row order comes out equal, with its name kept."""
    series = labelled_series()
    other = series.reorder_levels(["sex", "age"]).iloc[::-1]
    result = in_label_order(other)
    assert list(result.index.names) == ["age", "sex"]
    assert result.name == "value"
    assert check_equality(result, series)


def test_in_label_order_series_without_index_labels_sorts_by_values() -> None:
    """A series with an unnamed RangeIndex is sorted by its values and numbered again."""
    result = in_label_order(pd.Series([0.3, 0.1, 0.2], name="value"))
    assert check_equality(result, pd.Series([0.1, 0.2, 0.3], name="value"))


def test_in_label_order_puts_mixed_type_level_names_in_one_order() -> None:
    """Index level names of mixed types get one fixed order, so other level orders come out equal."""
    frame = pd.DataFrame(
        {"draw_0": [0.1, 0.3]},
        index=pd.MultiIndex.from_arrays([["Female", "Male"], [2023, 2023]], names=["sex", 1]),
    )
    result = in_label_order(frame.swaplevel(0, 1))
    assert list(result.index.names) == [1, "sex"]
    assert check_equality(result, in_label_order(frame))


@pytest.mark.parametrize(
    "frame",
    [
        pytest.param(pd.DataFrame({"value": pd.Series([], dtype=float)}), id="empty"),
        pytest.param(pd.DataFrame({"value": [0.1]}), id="one_row"),
        pytest.param(
            pd.DataFrame({"value": [0.1]}, index=pd.Index(["Female"], name="sex")),
            id="one_labelled_row",
        ),
        pytest.param(pd.DataFrame(index=pd.RangeIndex(2)), id="no_sort_keys"),
    ],
)
def test_in_label_order_keeps_frames_with_nothing_to_sort(frame: pd.DataFrame) -> None:
    """An empty frame, a one-row frame, or a frame with no sort keys comes back unchanged."""
    assert check_equality(in_label_order(frame), frame)


def test_in_label_order_sorts_multi_level_column_labels_level_by_level() -> None:
    """Columns with multi-level labels are sorted by the first level, then the next."""
    columns = pd.MultiIndex.from_tuples(
        [("draw", 1), ("age", 0), ("draw", 0), ("age", 1)], names=["kind", "number"]
    )
    frame = pd.DataFrame([[0.4, 0.1, 0.3, 0.2]], columns=columns)
    result = in_label_order(frame)
    assert list(result.columns) == [("age", 0), ("age", 1), ("draw", 0), ("draw", 1)]
    assert result.iloc[0].tolist() == [0.1, 0.2, 0.3, 0.4]
    assert check_equality(in_label_order(frame.iloc[:, [2, 0, 3, 1]]), result)
