import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from vivarium.artifact import Artifact

from vivarium_gates_mncnh.compare import Comparison, ComparisonError, compare_artifacts

from .helpers import (
    BAD_TOLERANCES,
    above_tolerance,
    below_tolerance,
    floats_below_tolerance,
    in_other_order,
    labelled_series,
    same_bytes,
    write_files,
)


def artifact_data() -> dict[str, Any]:
    """Artifact keys with the kinds of data a real artifact holds."""
    return {
        "population.structure": pd.DataFrame(
            {
                "sex": ["Female", "Male"],
                "year_start": [2023, 2023],
                "draw_0": [0.1, 0.3],
            }
        ).set_index(["sex", "year_start"]),
        "population.demographic_dimensions": ["sex", "year_start"],
        "cause.maternal_disorders.restrictions": {"yld_only": False, "age_start": 7.0},
    }


def write_artifact(path: Path, data: dict[str, Any]) -> Path:
    """Write keys with vivarium's Artifact, in the order given."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="No artifact found")
        artifact = Artifact(path)
    for key, value in data.items():
        artifact.write(key, value)
    return path


def write_artifact_other_layout(path: Path, data: dict[str, Any]) -> Path:
    """Write the same keys in reverse order, with a key written and removed first.

    The data is the same, but the HDF file and the keyspace order differ.
    """
    artifact = Artifact(write_artifact(path, {"scratch.key": [1, 2, 3]}))
    for key, value in reversed(data.items()):
        artifact.write(key, value)
    artifact.remove("scratch.key")
    return path


def test_artifacts_same_with_other_name(tmp_path: Path) -> None:
    reference = write_artifact(tmp_path / "old/ethiopia.hdf", artifact_data())
    candidate = write_artifact(tmp_path / "new/renamed.hdf", artifact_data())
    assert compare_artifacts(reference, candidate) == Comparison()


def test_artifacts_same_data_with_other_layout(tmp_path: Path) -> None:
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    candidate = write_artifact_other_layout(tmp_path / "candidate.hdf", artifact_data())
    assert not same_bytes(reference, candidate)
    assert compare_artifacts(reference, candidate) == Comparison()


def test_artifacts_one_value_differs_with_other_layout(tmp_path: Path) -> None:
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    data = artifact_data()
    data["population.structure"].iloc[0, 0] = 0.1 * (1 + 1e-9)
    candidate = write_artifact_other_layout(tmp_path / "candidate.hdf", data)
    assert compare_artifacts(reference, candidate) == Comparison(
        different=["population.structure"]
    )


def test_artifacts_key_on_one_side(tmp_path: Path) -> None:
    data = artifact_data()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    del data["population.demographic_dimensions"]
    data["cause.other.restrictions"] = {"yld_only": True}
    candidate = write_artifact(tmp_path / "candidate.hdf", data)
    assert compare_artifacts(reference, candidate) == Comparison(
        only_in_reference=["population.demographic_dimensions"],
        only_in_candidate=["cause.other.restrictions"],
    )


@pytest.mark.parametrize(
    "key, value",
    [
        ("population.demographic_dimensions", ["sex", "year_end"]),
        ("cause.maternal_disorders.restrictions", {"yld_only": True, "age_start": 7.0}),
        (
            "population.structure",
            artifact_data()["population.structure"].astype({"draw_0": "float32"}),
        ),
    ],
    ids=["list", "dict", "float64_to_float32"],
)
def test_artifacts_key_data_differs(tmp_path: Path, key: str, value: Any) -> None:
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    candidate = write_artifact(tmp_path / "candidate.hdf", {**artifact_data(), key: value})
    assert compare_artifacts(reference, candidate) == Comparison(different=[key])


def test_artifact_with_no_keys_is_an_error(tmp_path: Path) -> None:
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    candidate = write_artifact(tmp_path / "candidate.hdf", {})
    with pytest.raises(ComparisonError, match="candidate artifact has no keys"):
        compare_artifacts(reference, candidate)


def test_artifact_not_written_by_vivarium_is_an_error(tmp_path: Path) -> None:
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    not_hdf = write_files(tmp_path, {"not_hdf.hdf": b"data"}) / "not_hdf.hdf"
    pandas_hdf = tmp_path / "pandas.hdf"
    pd.DataFrame({"x": [1]}).to_hdf(pandas_hdf, key="x")
    for candidate in (not_hdf, pandas_hdf):
        with pytest.raises(ComparisonError, match="cannot read candidate artifact"):
            compare_artifacts(reference, candidate)


def test_artifact_must_be_a_file(tmp_path: Path) -> None:
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    with pytest.raises(ComparisonError, match="candidate artifact is not a file"):
        compare_artifacts(reference, tmp_path)


def artifact_data_with_draws() -> dict[str, Any]:
    """Artifact keys whose frame has two draw columns, so column order can change."""
    data = artifact_data()
    data["population.structure"] = data["population.structure"].assign(draw_1=[0.2, 0.4])
    return data


def test_artifacts_same_data_in_other_order(tmp_path: Path) -> None:
    """Fixture A: an artifact frame with rows, columns, and index levels in another order is not reported."""
    data = artifact_data_with_draws()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    key = "population.structure"
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**data, key: in_other_order(data[key])}
    )
    assert compare_artifacts(reference, candidate) == Comparison()


def test_artifacts_one_value_differs_in_other_order(tmp_path: Path) -> None:
    """Fixture B: fixture A with one value changed by 1e-9 relative is reported as different."""
    data = artifact_data_with_draws()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    key = "population.structure"
    changed = data[key].copy()
    changed.loc[("Female", 2023), "draw_0"] = 0.1 * (1 + 1e-9)
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**data, key: in_other_order(changed)}
    )
    assert compare_artifacts(reference, candidate) == Comparison(different=[key])


def test_artifacts_values_swapped_between_labels_in_other_order(tmp_path: Path) -> None:
    """Values swapped between two row labels, in another order, are reported as different."""
    data = artifact_data_with_draws()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    key = "population.structure"
    swapped = data[key].assign(draw_0=data[key]["draw_0"].to_numpy()[::-1])
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**data, key: in_other_order(swapped)}
    )
    assert compare_artifacts(reference, candidate) == Comparison(different=[key])


def test_artifacts_renamed_index_level_in_other_order_differs(tmp_path: Path) -> None:
    """A renamed index level is still reported as different after reordering."""
    data = artifact_data_with_draws()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    key = "population.structure"
    renamed = data[key].rename_axis(["sex", "year"])
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**data, key: in_other_order(renamed)}
    )
    assert compare_artifacts(reference, candidate) == Comparison(different=[key])


def test_artifacts_repeated_labels_in_other_order_are_equal(tmp_path: Path) -> None:
    """An artifact frame with repeated row labels compares equal when only the order differs."""
    frame = pd.DataFrame(
        {
            "sex": ["Female", "Female", "Male"],
            "year_start": [2023, 2023, 2023],
            "draw_0": [0.1, 0.2, 0.3],
        }
    ).set_index(["sex", "year_start"])
    key = "population.structure"
    reference = write_artifact(tmp_path / "reference.hdf", {**artifact_data(), key: frame})
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**artifact_data(), key: in_other_order(frame)}
    )
    assert compare_artifacts(reference, candidate) == Comparison()


def test_artifacts_list_order_still_counts(tmp_path: Path) -> None:
    """A list value with the same items in another order is reported as different."""
    data = artifact_data()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    key = "population.demographic_dimensions"
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**data, key: data[key][::-1]}
    )
    assert compare_artifacts(reference, candidate) == Comparison(different=[key])


def test_artifacts_mixed_named_and_unnamed_levels_are_compared(tmp_path: Path) -> None:
    """A frame whose index mixes named and unnamed levels is compared with its rows in order."""
    data = artifact_data()
    key = "population.structure"
    mixed = data[key].rename_axis(["sex", None])
    reference = write_artifact(tmp_path / "reference.hdf", {**data, key: mixed})
    candidate_data = {
        **data,
        key: mixed.iloc[::-1],
        "population.demographic_dimensions": ["sex", "year_end"],
    }
    candidate = write_artifact_other_layout(tmp_path / "candidate.hdf", candidate_data)
    assert compare_artifacts(reference, candidate) == Comparison(
        different=["population.demographic_dimensions"]
    )


@pytest.mark.parametrize(
    "change, expected",
    [
        pytest.param(lambda s: s, [], id="same"),
        pytest.param(
            lambda s: s.where(s != 0.1, 0.1 * (1 + 1e-9)),
            ["risk_factor.series"],
            id="value_changed",
        ),
        pytest.param(lambda s: s.rename("other"), ["risk_factor.series"], id="renamed"),
    ],
)
def test_artifacts_series_in_other_order(
    tmp_path: Path, change: Any, expected: list[str]
) -> None:
    """A series key is compared without regard to index level and row order."""
    key = "risk_factor.series"
    series = labelled_series()
    reference = write_artifact(tmp_path / "reference.hdf", {**artifact_data(), key: series})
    other = change(series).reorder_levels(["sex", "age"]).iloc[::-1]
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**artifact_data(), key: other}
    )
    assert compare_artifacts(reference, candidate) == Comparison(different=expected)


STRUCTURE = "population.structure"
RESTRICTIONS = "cause.maternal_disorders.restrictions"


def artifact_data_below_tolerance() -> dict[str, Any]:
    """Fixture A3-A data: ``artifact_data_with_draws`` with every float moved by one ULP."""
    data = artifact_data_with_draws()
    data[STRUCTURE] = floats_below_tolerance(data[STRUCTURE])
    data[RESTRICTIONS] = {**data[RESTRICTIONS], "age_start": below_tolerance(7.0)}
    return data


def write_artifact_in_other_order(path: Path, data: dict[str, Any]) -> Path:
    """Write ``data`` with its frame in another order and its keys in another layout."""
    return write_artifact_other_layout(
        path, {**data, STRUCTURE: in_other_order(data[STRUCTURE])}
    )


def test_artifacts_values_below_tolerance_in_other_order(tmp_path: Path) -> None:
    """Fixture A3-A: an artifact frame whose float values moved by one ULP, in another order, is not reported."""
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data_with_draws())
    candidate = write_artifact_in_other_order(
        tmp_path / "candidate.hdf", artifact_data_below_tolerance()
    )
    assert compare_artifacts(reference, candidate) == Comparison()


def test_artifacts_one_value_above_tolerance(tmp_path: Path) -> None:
    """Fixture A3-B: fixture A3-A with one value moved by 1e-9 relative reports that key as different."""
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data_with_draws())
    data = artifact_data_below_tolerance()
    data[STRUCTURE].loc[("Female", 2023), "draw_0"] = above_tolerance(0.1)
    candidate = write_artifact_in_other_order(tmp_path / "candidate.hdf", data)
    assert compare_artifacts(reference, candidate) == Comparison(different=[STRUCTURE])


def test_artifacts_single_float_and_dict_below_tolerance(tmp_path: Path) -> None:
    """A single float key and a dict key whose floats moved by one ULP are not reported."""
    key = "population.scaling_factor"
    reference = write_artifact(tmp_path / "reference.hdf", {**artifact_data(), key: 0.1})
    candidate_data = {
        **artifact_data(),
        key: below_tolerance(0.1),
        RESTRICTIONS: {"yld_only": False, "age_start": below_tolerance(7.0)},
    }
    candidate = write_artifact_other_layout(tmp_path / "candidate.hdf", candidate_data)
    assert compare_artifacts(reference, candidate) == Comparison()


def test_artifacts_float_series_below_tolerance_in_other_order(tmp_path: Path) -> None:
    """A float series key whose values moved by one ULP, in another order, is not reported."""
    key = "risk_factor.series"
    series = labelled_series()
    reference = write_artifact(tmp_path / "reference.hdf", {**artifact_data(), key: series})
    moved = pd.Series(
        np.nextafter(series.to_numpy(), np.inf), index=series.index, name=series.name
    )
    other = moved.reorder_levels(["sex", "age"]).iloc[::-1]
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**artifact_data(), key: other}
    )
    assert compare_artifacts(reference, candidate) == Comparison()


def test_artifacts_float_list_below_tolerance(tmp_path: Path) -> None:
    """A list key whose floats moved by one ULP is not reported."""
    key = "population.age_bounds"
    values = [0.1, 0.5, 7.0]
    reference = write_artifact(tmp_path / "reference.hdf", {**artifact_data(), key: values})
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf",
        {**artifact_data(), key: [below_tolerance(value) for value in values]},
    )
    assert compare_artifacts(reference, candidate) == Comparison()


def test_artifacts_float_index_label_moved_differs(tmp_path: Path) -> None:
    """An artifact frame whose float index label moved by one ULP is reported as different."""

    def by_age(age_start: list[float]) -> pd.DataFrame:
        return pd.DataFrame(
            {"sex": ["Female", "Female"], "age_start": age_start, "draw_0": [0.1, 0.3]}
        ).set_index(["sex", "age_start"])

    reference = write_artifact(
        tmp_path / "reference.hdf", {**artifact_data(), STRUCTURE: by_age([0.0, 0.5])}
    )
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf",
        {**artifact_data(), STRUCTURE: by_age([0.0, below_tolerance(0.5)])},
    )
    assert compare_artifacts(reference, candidate) == Comparison(different=[STRUCTURE])


def test_artifacts_rtol_zero_is_exact(tmp_path: Path) -> None:
    """Fixture A3-A compared with rtol=0 reports every key whose floats moved."""
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data_with_draws())
    candidate = write_artifact_in_other_order(
        tmp_path / "candidate.hdf", artifact_data_below_tolerance()
    )
    assert compare_artifacts(reference, candidate, rtol=0.0) == Comparison(
        different=[RESTRICTIONS, STRUCTURE]
    )


def test_artifacts_tolerance_arguments(tmp_path: Path) -> None:
    """A larger rtol or atol passed to compare_artifacts accepts a change of 1e-9 relative."""
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    data = artifact_data()
    data[STRUCTURE].iloc[0, 0] = above_tolerance(0.1)
    candidate = write_artifact_other_layout(tmp_path / "candidate.hdf", data)
    assert compare_artifacts(reference, candidate) == Comparison(different=[STRUCTURE])
    assert compare_artifacts(reference, candidate, rtol=1e-8) == Comparison()
    assert compare_artifacts(reference, candidate, rtol=0.0, atol=1e-9) == Comparison()


@pytest.mark.parametrize("rtol, atol, name", BAD_TOLERANCES)
def test_artifacts_bad_tolerance_raises(
    tmp_path: Path, rtol: float, atol: float, name: str
) -> None:
    """compare_artifacts with a negative or NaN rtol or atol raises ValueError that names it."""
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    candidate = write_artifact(tmp_path / "candidate.hdf", artifact_data())
    with pytest.raises(ValueError, match=name):
        compare_artifacts(reference, candidate, rtol=rtol, atol=atol)
