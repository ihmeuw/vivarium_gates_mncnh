import filecmp
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from vivarium.artifact import Artifact

from vivarium_gates_mncnh.compare import (
    Comparison,
    ComparisonError,
    compare_artifacts,
    compare_notebooks,
    compare_results,
)
from vivarium_gates_mncnh.compare.notebooks import _split_numbers
from vivarium_gates_mncnh.compare.results import _load_shard
from vivarium_gates_mncnh.compare.utilities import (
    DEFAULT_RTOL,
    InvalidLabelsError,
    Tolerance,
    WrittenNumber,
    check_equality,
    compare_items,
    in_label_order,
    within_tolerance,
)


def above_tolerance(value: float) -> float:
    """``value`` moved by 1e-9 relative, which is above the default tolerance."""
    return value * (1 + 1e-9)


def below_tolerance(value: float) -> float:
    """``value`` moved by one unit in the last place, which is below the default tolerance."""
    return float(np.nextafter(value, np.inf))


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


def write_shards_other_metadata(root: Path, shards: dict[str, pd.DataFrame]) -> Path:
    """Write shards with the same content and different file metadata.

    The files differ in compression, row groups, statistics, string width,
    key-value metadata, and the pandas metadata, so their bytes differ too.
    """
    for name, frame in shards.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.Table.from_pandas(frame, preserve_index=False)
        table = table.cast(
            pa.schema(
                pa.field(f.name, pa.large_string()) if f.type == pa.string() else f
                for f in table.schema
            )
        ).replace_schema_metadata({"written_by": "another environment"})
        pq.write_table(
            table, path, compression="zstd", row_group_size=1, write_statistics=False
        )
    return root


def write_one(path: Path, frame: pd.DataFrame, **kwargs: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, **kwargs)
    return path


@pytest.fixture
def reference(tmp_path: Path) -> Path:
    return write_shards(tmp_path / "reference", SHARDS)


def test_results_same(reference: Path, tmp_path: Path) -> None:
    candidate = write_shards(tmp_path / "candidate", SHARDS)
    assert compare_results(reference, candidate) == Comparison()


def test_results_same_content_with_other_metadata(reference: Path, tmp_path: Path) -> None:
    candidate = write_shards_other_metadata(tmp_path / "candidate", SHARDS)
    name = "deaths/aaaa.parquet"
    assert not same_bytes(reference / name, candidate / name)
    assert compare_results(reference, candidate) == Comparison()


def test_results_one_value_differs_with_other_metadata(
    reference: Path, tmp_path: Path
) -> None:
    changed = shard("deaths", 1, value=above_tolerance(0.1))
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", {**SHARDS, "deaths/bbbb.parquet": changed}
    )
    assert compare_results(reference, candidate) == Comparison(
        different=["deaths/bbbb.parquet"]
    )


def test_results_shard_on_one_side(reference: Path, tmp_path: Path) -> None:
    candidate_shards = {**SHARDS, "births/bbbb.parquet": shard("births", 1)}
    del candidate_shards["deaths/aaaa.parquet"]
    candidate = write_shards(tmp_path / "candidate", candidate_shards)
    assert compare_results(reference, candidate) == Comparison(
        only_in_reference=["deaths/aaaa.parquet"],
        only_in_candidate=["births/bbbb.parquet"],
    )


def test_results_ignore_files_outside_measure_shards(reference: Path, tmp_path: Path) -> None:
    candidate = write_shards(tmp_path / "candidate", SHARDS)
    write_files(
        candidate,
        {
            "flat.parquet": b"not a shard",
            "deaths/notes.txt": b"not parquet",
            "deaths/nested/cccc.parquet": b"too deep",
        },
    )
    assert compare_results(reference, candidate).equal


def test_results_unreadable_shard_is_an_error(reference: Path, tmp_path: Path) -> None:
    candidate = write_shards(tmp_path / "candidate", SHARDS)
    write_files(candidate, {"deaths/aaaa.parquet": b"not parquet"})
    with pytest.raises(ComparisonError, match="cannot read .*deaths/aaaa.parquet"):
        compare_results(reference, candidate)


def equal_shards(reference: Path, candidate: Path) -> bool:
    """Whether two shards read into equal frames, as ``compare_results`` reads them."""
    return check_equality(
        _load_shard(reference, reference.name), _load_shard(candidate, candidate.name)
    )


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda f: f.assign(value=[np.nan, 0.3]), id="nan_in_same_place"),
        pytest.param(lambda f: f, id="identical"),
        pytest.param(lambda f: f[["value", *f.columns[:-1]]], id="column_order"),
        pytest.param(lambda f: f.iloc[::-1].reset_index(drop=True), id="row_order"),
    ],
)
def test_equal_frames(tmp_path: Path, change: Any) -> None:
    frame = change(shard("deaths", 0))
    reference = write_one(tmp_path / "reference.parquet", frame)
    candidate = write_one(tmp_path / "candidate.parquet", frame, compression="gzip")
    assert equal_shards(reference, candidate)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda f: f.assign(value=[np.nextafter(0.1, 1.0), 0.3]), id="value_one_ulp"
        ),
        pytest.param(lambda f: f.astype({"input_draw": "int32"}), id="int64_to_int32"),
        pytest.param(lambda f: f.rename(columns={"value": "count"}), id="column_renamed"),
        pytest.param(lambda f: f.rename_axis("row"), id="index_renamed"),
        pytest.param(lambda f: f.iloc[:1], id="row_removed"),
        pytest.param(
            lambda f: f.assign(child_sex=f["child_sex"].astype(str)), id="category_to_string"
        ),
    ],
)
def test_unequal_frames(tmp_path: Path, change: Any) -> None:
    frame = shard("deaths", 0)
    reference = write_one(tmp_path / "reference.parquet", frame)
    candidate = write_one(tmp_path / "candidate.parquet", change(frame))
    assert not equal_shards(reference, candidate)


def test_index_level_renamed(tmp_path: Path) -> None:
    frame = shard("deaths", 0).set_index(["measure", "child_sex"])
    reference = write_one(tmp_path / "reference.parquet", frame)
    candidate = write_one(
        tmp_path / "candidate.parquet", frame.rename_axis(["measure", "sex"])
    )
    assert not equal_shards(reference, candidate)


def test_series_renamed() -> None:
    series = pd.Series([0.1, 0.3], name="value")
    assert check_equality(series, series.copy())
    assert not check_equality(series, series.rename("count"))


def notebook(cells: list[dict[str, Any]], **metadata: Any) -> dict[str, Any]:
    return {"cells": cells, "metadata": metadata, "nbformat": 4, "nbformat_minor": 5}


def code_cell(source: str, output: str, count: int, cell_id: str = "a1") -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": count,
        "id": cell_id,
        "metadata": {},
        "source": source,
        "outputs": [
            {"name": "stdout", "output_type": "stream", "text": output},
            {
                "output_type": "display_data",
                "data": {"image/png": "iVBORw0KGgo=", "text/plain": "<Figure>"},
                "metadata": {"image/png": {"width": 400}},
            },
        ],
    }


def notebook_cells() -> list[dict[str, Any]]:
    """The cells of a small executed notebook."""
    return [
        {"cell_type": "markdown", "id": "m1", "metadata": {}, "source": "# Deaths\n"},
        code_cell("deaths = 1.5\nprint(deaths)\n", "1.5\n", 1, "c1"),
        code_cell("print(deaths * 2)\n", "3.0\n", 2, "c2"),
    ]


def as_other_layout(nb: dict[str, Any]) -> dict[str, Any]:
    """The same notebook with other metadata and cell IDs."""
    other = json.loads(json.dumps(nb))
    other["metadata"] = {
        "kernelspec": {"name": "python3"},
        "language_info": {"version": "3.12"},
    }
    other["nbformat_minor"] = 4
    for index, cell in enumerate(other["cells"]):
        cell["id"] = f"other-{index}"
        cell["metadata"] = {"tags": ["new"], "execution": {"time": "2026-11-20"}}
        for output in cell.get("outputs", []):
            if "metadata" in output:
                output["metadata"] = {"image/png": {"width": 640}}
    return other


def write_notebooks(
    root: Path, notebooks: dict[str, dict[str, Any]], indent: int = 1
) -> Path:
    for name, nb in notebooks.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(nb, indent=indent, sort_keys=indent == 1))
    return root


NOTEBOOKS = {
    "results/executed/maternal.ipynb": notebook(notebook_cells()),
    "interactive/executed/sim.ipynb": notebook(notebook_cells()[:2]),
}


def changed_output(nb: dict[str, Any]) -> dict[str, Any]:
    changed = json.loads(json.dumps(nb))
    changed["cells"][2]["outputs"][0]["text"] = "3.1\n"
    return changed


def test_notebooks_same(tmp_path: Path) -> None:
    reference = write_notebooks(tmp_path / "reference", NOTEBOOKS)
    candidate = write_notebooks(tmp_path / "candidate", NOTEBOOKS)
    assert compare_notebooks(reference, candidate) == Comparison()


def test_notebooks_same_content_with_other_layout(tmp_path: Path) -> None:
    reference = write_notebooks(tmp_path / "reference", NOTEBOOKS)
    candidate = write_notebooks(
        tmp_path / "candidate",
        {name: as_other_layout(nb) for name, nb in NOTEBOOKS.items()},
        indent=2,
    )
    name = "results/executed/maternal.ipynb"
    assert not same_bytes(reference / name, candidate / name)
    assert compare_notebooks(reference, candidate) == Comparison()


def test_notebooks_one_output_differs_with_other_layout(tmp_path: Path) -> None:
    reference = write_notebooks(tmp_path / "reference", NOTEBOOKS)
    name = "results/executed/maternal.ipynb"
    candidate_notebooks = {nb_name: as_other_layout(nb) for nb_name, nb in NOTEBOOKS.items()}
    candidate_notebooks[name] = as_other_layout(changed_output(NOTEBOOKS[name]))
    candidate = write_notebooks(tmp_path / "candidate", candidate_notebooks, indent=2)
    assert compare_notebooks(reference, candidate) == Comparison(different=[name])


def change_source(nb: dict[str, Any]) -> None:
    nb["cells"][1]["source"] = "deaths = 1.6\nprint(deaths)\n"


def change_count(nb: dict[str, Any]) -> None:
    nb["cells"][1]["execution_count"] = 5


def change_image(nb: dict[str, Any]) -> None:
    nb["cells"][1]["outputs"][1]["data"]["image/png"] = "iVBORw0KGgp="


def change_cell_type(nb: dict[str, Any]) -> None:
    nb["cells"][0]["cell_type"] = "raw"


def swap_cells(nb: dict[str, Any]) -> None:
    nb["cells"][1], nb["cells"][2] = nb["cells"][2], nb["cells"][1]


def drop_cell(nb: dict[str, Any]) -> None:
    del nb["cells"][2]


def add_output(nb: dict[str, Any]) -> None:
    nb["cells"][2]["outputs"].append(
        {"name": "stderr", "output_type": "stream", "text": "warning\n"}
    )


@pytest.mark.parametrize(
    "change",
    [
        change_source,
        change_count,
        change_image,
        change_cell_type,
        swap_cells,
        drop_cell,
        add_output,
    ],
)
def test_notebooks_content_differs(tmp_path: Path, change: Any) -> None:
    name = "results/executed/maternal.ipynb"
    reference = write_notebooks(tmp_path / "reference", NOTEBOOKS)
    nb = json.loads(json.dumps(NOTEBOOKS[name]))
    change(nb)
    candidate = write_notebooks(tmp_path / "candidate", {**NOTEBOOKS, name: nb})
    assert compare_notebooks(reference, candidate) == Comparison(different=[name])


def test_notebooks_ignore_source_notebooks(tmp_path: Path) -> None:
    reference = write_notebooks(
        tmp_path / "reference", {**NOTEBOOKS, "results/maternal.ipynb": notebook([])}
    )
    candidate = write_notebooks(
        tmp_path / "candidate",
        {**NOTEBOOKS, "results/maternal.ipynb": notebook(notebook_cells())},
    )
    assert compare_notebooks(reference, candidate) == Comparison()


def test_notebook_on_one_side(tmp_path: Path) -> None:
    reference = write_notebooks(tmp_path / "reference", NOTEBOOKS)
    candidate = write_notebooks(
        tmp_path / "candidate",
        {"results/executed/maternal.ipynb": NOTEBOOKS["results/executed/maternal.ipynb"]},
    )
    assert compare_notebooks(reference, candidate) == Comparison(
        only_in_reference=["interactive/executed/sim.ipynb"]
    )


@pytest.mark.parametrize(
    "content, message",
    [
        (b"not json", "cannot read results/executed/maternal.ipynb"),
        (b'{"no": "cells"}', "cannot read results/executed/maternal.ipynb: not a notebook"),
    ],
)
def test_unreadable_notebook_is_an_error(
    tmp_path: Path, content: bytes, message: str
) -> None:
    reference = write_notebooks(tmp_path / "reference", NOTEBOOKS)
    candidate = write_notebooks(tmp_path / "candidate", NOTEBOOKS)
    write_files(candidate, {"results/executed/maternal.ipynb": content})
    with pytest.raises(ComparisonError, match=message):
        compare_notebooks(reference, candidate)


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
    data["population.structure"].iloc[0, 0] = above_tolerance(0.1)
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


def test_missing_directory(reference: Path, tmp_path: Path) -> None:
    with pytest.raises(ComparisonError, match="candidate path is not a directory"):
        compare_results(reference, tmp_path / "missing")


def test_no_matching_files(reference: Path, tmp_path: Path) -> None:
    candidate = write_files(tmp_path / "candidate", {"metadata/aaaa.json": b"{}"})
    with pytest.raises(
        ComparisonError, match=r"no files match '\*/\*.parquet' in candidate path"
    ):
        compare_results(reference, candidate)


def test_artifact_must_be_a_file(tmp_path: Path) -> None:
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data())
    with pytest.raises(ComparisonError, match="candidate artifact is not a file"):
        compare_artifacts(reference, tmp_path)


# MIC-7830: row, column, and index level order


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


SHARD_ROW_COLUMNS = ["measure", "child_sex", "input_draw"]


def test_in_label_order_other_order_comes_out_the_same() -> None:
    """Frames that differ only in row, column, and index level order come out equal."""
    frame = labelled_frame()
    result = in_label_order(in_other_order(frame), row_columns=[])
    assert list(result.index.names) == ["age", "sex"]
    assert list(result.columns) == ["draw_0", "draw_1"]
    assert check_equality(result, frame)

    frame = shard("deaths", 0)
    result = in_label_order(shard_in_other_order(frame), row_columns=SHARD_ROW_COLUMNS)
    assert list(result.columns) == sorted(frame.columns)
    assert check_equality(result, in_label_order(frame, row_columns=SHARD_ROW_COLUMNS))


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
    result = in_label_order(frame, row_columns=[])
    assert list(result.index.names) == ["sex", "year"]
    assert result.dtypes.to_dict() == frame.dtypes.to_dict()
    for name in ["sex", "year"]:
        assert (
            result.index.get_level_values(name).dtype
            == frame.index.get_level_values(name).dtype
        )
    assert check_equality(result, expected)

    frame = shard_in_other_order(shard("deaths", 0))
    result = in_label_order(frame, row_columns=SHARD_ROW_COLUMNS)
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
    result = in_label_order(frame, row_columns=["sex"])
    expected = pd.DataFrame({"sex": ["Female", "Male"], "value": [0.1, 0.3]})
    assert isinstance(result.index, pd.RangeIndex)
    assert list(result.index) == [0, 1]
    assert check_equality(result, expected)


def test_in_label_order_keeps_named_index_as_row_labels() -> None:
    """A named or non-range index stays and is used as row labels with the row columns."""
    # A named RangeIndex is a row label, so its values are kept and sorted.
    frame = pd.DataFrame({"value": [0.3, 0.1]}, index=pd.RangeIndex(1, -1, -1, name="row"))
    result = in_label_order(frame, row_columns=[])
    assert result.index.name == "row"
    assert list(result.index) == [0, 1]
    assert result["value"].tolist() == [0.1, 0.3]

    # An unnamed index that is not a RangeIndex is a row label too, and is not renumbered.
    for labels, expected in [(["b", "a"], ["a", "b"]), ([5, 3], [3, 5])]:
        frame = pd.DataFrame({"value": [0.3, 0.1]}, index=pd.Index(labels))
        result = in_label_order(frame, row_columns=[])
        assert list(result.index) == expected
        assert result["value"].tolist() == [0.1, 0.3]

    # The index and the row columns identify a row together.
    frame = pd.DataFrame(
        {"age": [1, 0, 1, 0], "value": [0.4, 0.3, 0.2, 0.1]},
        index=pd.Index(["Male", "Male", "Female", "Female"], name="sex"),
    )
    other = frame.iloc[[1, 2, 0, 3]]
    result = in_label_order(frame, row_columns=["age"])
    assert result.index.name == "sex"
    assert sorted(zip(result.index, result["age"], result["value"])) == sorted(
        zip(frame.index, frame["age"], frame["value"])
    )
    assert check_equality(in_label_order(other, row_columns=["age"]), result)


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
        in_label_order(reference, row_columns=["sex"]),
        in_label_order(candidate, row_columns=["sex"]),
    )
    assert check_equality(
        in_label_order(reference.set_index("sex"), row_columns=[]),
        in_label_order(candidate.set_index("sex"), row_columns=[]),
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
        in_label_order(reference, row_columns=["sex"]),
        in_label_order(candidate, row_columns=["sex"]),
    )


def test_in_label_order_nan_row_label_sorts_last() -> None:
    """A row with NaN in a label sorts last, so the same rows in another order come out equal."""
    frame = pd.DataFrame({"age": [0.0, 1.0, np.nan], "value": [0.1, 0.2, 0.3]})
    other = frame.iloc[[2, 0, 1]].reset_index(drop=True)
    assert check_equality(in_label_order(other, row_columns=["age"]), frame)

    indexed = frame.set_index("age")
    assert check_equality(in_label_order(indexed.iloc[[2, 0, 1]], row_columns=[]), indexed)


def test_in_label_order_without_row_labels_keeps_row_order() -> None:
    """A frame with an unnamed RangeIndex and no row columns keeps its row order."""
    frame = pd.DataFrame({"b": [0.3, 0.1], "a": [2, 1]})
    result = in_label_order(frame, row_columns=[])
    assert check_equality(result, pd.DataFrame({"a": [2, 1], "b": [0.3, 0.1]}))

    reversed_rows = frame.iloc[::-1].reset_index(drop=True)
    assert not check_equality(in_label_order(reversed_rows, row_columns=[]), result)


def test_in_label_order_sorts_repeated_row_labels_by_data() -> None:
    """Rows with the same labels are also sorted by their other columns."""
    frame = pd.DataFrame(
        {"draw_0": [0.1, 0.1, 0.2, 0.3], "draw_1": [1.0, 2.0, 0.5, 0.0]},
        index=pd.Index(["Female", "Female", "Female", "Male"], name="sex"),
    )
    other = frame.iloc[[3, 1, 2, 0]]
    assert check_equality(in_label_order(other, row_columns=[]), frame)

    flat = frame.reset_index()[["draw_0", "draw_1", "sex"]]
    other = flat.iloc[[3, 1, 2, 0]].reset_index(drop=True)
    assert check_equality(in_label_order(other, row_columns=["sex"]), flat)


def test_in_label_order_nan_in_string_labels_is_valid() -> None:
    """A string label with NaN does not raise, sorts last, and other row orders come out equal."""
    frame = pd.DataFrame({"sex": ["Female", "Male", np.nan], "value": [0.1, 0.2, 0.3]})
    other = frame.iloc[[2, 1, 0]].reset_index(drop=True)
    result = in_label_order(other, row_columns=["sex"])
    assert result["sex"].iloc[:2].tolist() == ["Female", "Male"]
    assert pd.isna(result["sex"].iloc[2])
    assert check_equality(result, frame)

    indexed = frame.set_index("sex")
    result = in_label_order(indexed.iloc[[2, 1, 0]], row_columns=[])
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
    result = in_label_order(frame.iloc[::-1], row_columns=[])
    assert list(result.index.names) == names
    assert check_equality(result, frame)

    swapped = frame.swaplevel(0, 1)
    assert not check_equality(in_label_order(swapped, row_columns=[]), result)


def test_in_label_order_mixed_named_and_unnamed_levels_is_invalid() -> None:
    """A multi-level index that mixes named and unnamed levels raises InvalidLabelsError."""
    frame = pd.DataFrame(
        {"draw_0": [0.1, 0.3]},
        index=pd.MultiIndex.from_arrays(
            [["Female", "Male"], [2023, 2023]], names=["sex", None]
        ),
    )
    with pytest.raises(InvalidLabelsError):
        in_label_order(frame, row_columns=[])


@pytest.mark.parametrize(
    "frame, row_columns",
    [
        pytest.param(
            pd.DataFrame(
                {"value": [0.1, 0.3]}, index=pd.Index(["a", 1], dtype=object, name="key")
            ),
            [],
            id="index",
        ),
        pytest.param(
            pd.DataFrame(
                {"value": [0.1, 0.3]},
                index=pd.MultiIndex.from_arrays(
                    [["a", 1], [2023, 2023]], names=["key", "year"]
                ),
            ),
            [],
            id="index_level",
        ),
        pytest.param(
            pd.DataFrame({"key": pd.Series(["a", 1], dtype=object), "value": [0.1, 0.3]}),
            ["key"],
            id="row_column",
        ),
        pytest.param(
            pd.DataFrame([[0.1, 0.3]], columns=pd.Index(["a", 1], dtype=object)),
            [],
            id="columns",
        ),
    ],
)
def test_in_label_order_mixed_type_labels_is_invalid(
    frame: pd.DataFrame, row_columns: list[str]
) -> None:
    """Labels of mixed types in an index level, a row column, or the columns raise InvalidLabelsError."""
    with pytest.raises(InvalidLabelsError):
        in_label_order(frame, row_columns=row_columns)


@pytest.mark.parametrize(
    "frame, row_columns",
    [
        pytest.param(
            pd.DataFrame(
                {"data": pd.Series(["x", 1], dtype=object, index=["a", "a"])},
            ).rename_axis("key"),
            [],
            id="tied_index",
        ),
        pytest.param(
            pd.DataFrame({"key": ["a", "a"], "data": pd.Series(["x", 1], dtype=object)}),
            ["key"],
            id="tied_row_column",
        ),
    ],
)
def test_in_label_order_unorderable_tied_data_is_invalid(
    frame: pd.DataFrame, row_columns: list[str]
) -> None:
    """Tied rows whose data cannot be ordered raise InvalidLabelsError."""
    with pytest.raises(InvalidLabelsError):
        in_label_order(frame, row_columns=row_columns)


def test_in_label_order_unique_labels_do_not_sort_data() -> None:
    """With unique labels, a data column of mixed types does not make the frame invalid."""
    data = pd.Series(["x", 1], dtype=object)

    frame = pd.DataFrame({"data": data.set_axis(pd.Index(["b", "a"], name="key"))})
    result = in_label_order(frame, row_columns=[])
    assert list(result.index) == ["a", "b"]
    assert result["data"].tolist() == [1, "x"]

    frame = pd.DataFrame({"key": ["b", "a"], "data": data})
    result = in_label_order(frame, row_columns=["key"])
    assert result["key"].tolist() == ["a", "b"]
    assert result["data"].tolist() == [1, "x"]

    frame = pd.DataFrame([["x", 1]], columns=["b", "a"])
    result = in_label_order(frame, row_columns=[])
    assert list(result.columns) == ["a", "b"]
    assert result.iloc[0].tolist() == [1, "x"]


def test_comparison_with_invalid_item_is_not_equal() -> None:
    """Comparison.equal is false when invalid holds an item."""
    assert Comparison().equal
    assert not Comparison(invalid=["population.structure"]).equal


def test_compare_items_reports_invalid_item_and_compares_the_rest() -> None:
    """An item whose load raises InvalidLabelsError on either side goes in invalid, and the others are compared."""

    def load(source: Any, item: str) -> Any:
        if source == "unorderable":
            raise InvalidLabelsError(item)
        if source == "unreadable":
            raise ValueError("not readable")
        return source

    reference = {
        "a_same": 1,
        "b_reference_invalid": "unorderable",
        "c_candidate_invalid": 3,
        "d_both_invalid": "unorderable",
        "e_different": 5,
    }
    candidate = {
        "a_same": 1,
        "b_reference_invalid": 2,
        "c_candidate_invalid": "unorderable",
        "d_both_invalid": "unorderable",
        "e_different": 6,
    }
    assert compare_items(reference, candidate, load) == Comparison(
        different=["e_different"],
        invalid=["b_reference_invalid", "c_candidate_invalid", "d_both_invalid"],
    )

    # Other read errors still stop the comparison.
    with pytest.raises(ComparisonError, match="e_different"):
        compare_items(reference, {**candidate, "e_different": "unreadable"}, load)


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
    """Fixture B: fixture A with one value changed above the tolerance is reported as different."""
    data = artifact_data_with_draws()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    key = "population.structure"
    changed = data[key].copy()
    changed.loc[("Female", 2023), "draw_0"] = above_tolerance(0.1)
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


def test_artifacts_invalid_key_is_reported(tmp_path: Path) -> None:
    """A key whose frame has labels that cannot be put in order is reported in invalid, and other keys are compared."""
    data = artifact_data()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    candidate_data = {
        **data,
        "population.structure": data["population.structure"].rename_axis(["sex", None]),
        "population.demographic_dimensions": ["sex", "year_end"],
    }
    candidate = write_artifact_other_layout(tmp_path / "candidate.hdf", candidate_data)
    assert compare_artifacts(reference, candidate) == Comparison(
        different=["population.demographic_dimensions"],
        invalid=["population.structure"],
    )


def shards_in_other_order(shards: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {name: shard_in_other_order(frame) for name, frame in shards.items()}


def test_results_same_content_in_other_order(reference: Path, tmp_path: Path) -> None:
    """Fixture A: shards with rows and columns in another order and a renumbered RangeIndex are not reported."""
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", shards_in_other_order(SHARDS)
    )
    assert compare_results(reference, candidate) == Comparison()


def test_results_one_value_differs_in_other_order(reference: Path, tmp_path: Path) -> None:
    """Fixture B: fixture A with one value changed by one unit in the last place is reported as different."""
    changed = shard("deaths", 1, value=above_tolerance(0.1))
    candidate = write_shards_other_metadata(
        tmp_path / "candidate",
        shards_in_other_order({**SHARDS, "deaths/bbbb.parquet": changed}),
    )
    assert compare_results(reference, candidate) == Comparison(
        different=["deaths/bbbb.parquet"]
    )


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda f: f.astype({"input_draw": "int32"}), id="int64_to_int32"),
        pytest.param(
            lambda f: f.assign(child_sex=f["child_sex"].astype(str)), id="category_to_string"
        ),
    ],
)
def test_results_identifying_dtype_change_in_other_order_differs(
    reference: Path, tmp_path: Path, change: Any
) -> None:
    """A dtype change in an identifying column (int64 to int32, categorical to string), in another order, is reported."""
    name = "deaths/aaaa.parquet"
    candidate = write_shards(
        tmp_path / "candidate",
        shards_in_other_order({**SHARDS, name: change(SHARDS[name])}),
    )
    assert compare_results(reference, candidate) == Comparison(different=[name])


def test_results_values_swapped_between_labels_in_other_order(
    reference: Path, tmp_path: Path
) -> None:
    """Values swapped between two rows' labels, in another order, are reported as different."""
    name = "deaths/aaaa.parquet"
    swapped = SHARDS[name].assign(value=SHARDS[name]["value"].to_numpy()[::-1])
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", shards_in_other_order({**SHARDS, name: swapped})
    )
    assert compare_results(reference, candidate) == Comparison(different=[name])


def test_results_named_index_still_differs(reference: Path, tmp_path: Path) -> None:
    """A shard with a named index is still reported as different from one with the unnamed RangeIndex."""
    name = "deaths/aaaa.parquet"
    candidate = write_shards(
        tmp_path / "candidate", {**SHARDS, name: SHARDS[name].rename_axis("row")}
    )
    assert compare_results(reference, candidate) == Comparison(different=[name])


def repeated_label_shard(values: list[float]) -> pd.DataFrame:
    """A shard whose first two rows have the same labels."""
    return pd.DataFrame(
        {
            "measure": "deaths",
            "child_sex": pd.Categorical(["Female", "Female", "Male"], ordered=True),
            "input_draw": np.int64(0),
            "value": values,
        }
    )


def test_results_repeated_row_labels_in_other_order_are_equal(tmp_path: Path) -> None:
    """A shard whose rows repeat the same labels compares equal when only the order differs."""
    name = "deaths/aaaa.parquet"
    frame = repeated_label_shard([0.1, 0.2, 0.3])
    reference = write_shards(tmp_path / "reference", {name: frame})
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", {name: shard_in_other_order(frame)}
    )
    assert compare_results(reference, candidate) == Comparison()


def test_results_repeated_row_labels_one_value_changed_differs(tmp_path: Path) -> None:
    """A shard with repeated row labels and one changed value is reported as different."""
    name = "deaths/aaaa.parquet"
    reference = write_shards(
        tmp_path / "reference", {name: repeated_label_shard([0.1, 0.2, 0.3])}
    )
    changed = repeated_label_shard([0.1, above_tolerance(0.2), 0.3])
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", {name: shard_in_other_order(changed)}
    )
    assert compare_results(reference, candidate) == Comparison(different=[name])


def test_results_invalid_shard_is_reported(reference: Path, tmp_path: Path) -> None:
    """A shard with labels that cannot be put in order is reported in invalid, and other shards are compared."""
    invalid = (
        SHARDS["deaths/aaaa.parquet"]
        .set_index(["measure", "child_sex"])
        .rename_axis(["measure", None])
    )
    candidate = write_shards(
        tmp_path / "candidate",
        {
            **SHARDS,
            "deaths/aaaa.parquet": invalid,
            "deaths/bbbb.parquet": shard("deaths", 1, value=above_tolerance(0.1)),
        },
    )
    assert compare_results(reference, candidate) == Comparison(
        different=["deaths/bbbb.parquet"], invalid=["deaths/aaaa.parquet"]
    )


def test_in_label_order_tied_rows_ignore_column_order() -> None:
    """Rows with repeated labels come out in the same order when the columns are stored in another order."""
    # Sorting tied rows by draw_0 first gives rows [0, 1]; by draw_1 first gives [1, 0].
    indexed = pd.DataFrame(
        {"draw_0": [1.0, 2.0], "draw_1": [2.0, 1.0]}, index=pd.Index(["a", "a"])
    )
    swapped = indexed[["draw_1", "draw_0"]]
    assert check_equality(
        in_label_order(swapped, row_columns=[]), in_label_order(indexed, row_columns=[])
    )

    # Sorting tied rows by value first gives rows [0, 1]; by extra first gives [1, 0].
    flat = pd.DataFrame(
        {"measure": ["deaths", "deaths"], "value": [0.1, 0.3], "extra": [5, 4]}
    )
    reordered = flat[["extra", "value", "measure"]]
    assert check_equality(
        in_label_order(reordered, row_columns=["measure"]),
        in_label_order(flat, row_columns=["measure"]),
    )


# MIC-7831: values within a tolerance


@pytest.mark.parametrize(
    "reference, candidate, tolerance, expected",
    [
        pytest.param(0.1, 0.1, Tolerance(), True, id="exact_equal"),
        pytest.param(0.1, below_tolerance(0.1), Tolerance(), False, id="exact_one_ulp"),
        pytest.param(1.0, 1.0 + 1e-13, Tolerance(rtol=1e-12), True, id="below_rtol"),
        pytest.param(1.0, 1.0 + 1e-11, Tolerance(rtol=1e-12), False, id="above_rtol"),
        pytest.param(0.0, 1e-13, Tolerance(rtol=1e-12), False, id="zero_needs_atol"),
        pytest.param(0.0, 1e-13, Tolerance(atol=1e-12), True, id="below_atol"),
        pytest.param(0.0, 1e-11, Tolerance(atol=1e-12), False, id="above_atol"),
        pytest.param(np.nan, np.nan, Tolerance(), True, id="nan_equals_nan"),
        pytest.param(np.nan, 0.0, Tolerance(rtol=1.0), False, id="nan_versus_number"),
        pytest.param(np.inf, np.inf, Tolerance(), True, id="same_infinity"),
        pytest.param(np.inf, -np.inf, Tolerance(rtol=1.0), False, id="other_infinity"),
        pytest.param([0.1, 0.2], [0.1, 0.2, 0.3], Tolerance(rtol=1.0), False, id="shape"),
    ],
)
def test_within_tolerance(
    reference: Any, candidate: Any, tolerance: Tolerance, expected: bool
) -> None:
    """A candidate value is equal when |c - r| <= atol + rtol * |r|, NaN equals NaN, and shapes must match."""
    assert within_tolerance(reference, candidate, tolerance) is expected


def test_within_tolerance_scale_is_the_reference_value() -> None:
    """The reference value sets the scale of the relative tolerance."""
    tolerance = Tolerance(rtol=0.5)
    assert within_tolerance(2.0, 1.0, tolerance)
    assert not within_tolerance(1.0, 2.0, tolerance)


@pytest.mark.parametrize("rtol, atol", [(-1e-12, 0.0), (0.0, -1.0), (np.nan, 0.0)])
def test_tolerance_must_not_be_negative(rtol: float, atol: float) -> None:
    with pytest.raises(ValueError, match="rtol and atol must be zero or more"):
        Tolerance(rtol=rtol, atol=atol)


TOLERANCE = Tolerance(rtol=DEFAULT_RTOL)


@pytest.mark.parametrize(
    "change, expected",
    [
        pytest.param(lambda f: f, True, id="identical"),
        pytest.param(
            lambda f: f.assign(draw_0=[below_tolerance(0.1), 0.2, 0.3, 0.4]),
            True,
            id="float_below_tolerance",
        ),
        pytest.param(
            lambda f: f.assign(draw_0=[above_tolerance(0.1), 0.2, 0.3, 0.4]),
            False,
            id="float_above_tolerance",
        ),
        pytest.param(
            lambda f: f.assign(draw_0=[np.nan, 0.2, 0.3, 0.4]), False, id="number_to_nan"
        ),
        pytest.param(
            lambda f: f.astype({"draw_0": "float32"}), False, id="float64_to_float32"
        ),
        pytest.param(lambda f: f.assign(count=[1, 2, 3, 5]), False, id="int_column_exact"),
        pytest.param(
            lambda f: f.rename(index={0.5: below_tolerance(0.5)}, level="age"),
            False,
            id="float_label_exact",
        ),
        pytest.param(lambda f: f.rename_axis(["age", "sex_id"]), False, id="index_renamed"),
        pytest.param(lambda f: f.iloc[:3], False, id="row_removed"),
        pytest.param(lambda f: f.drop(columns="draw_0"), False, id="float_column_removed"),
    ],
)
def test_frame_within_tolerance(change: Any, expected: bool) -> None:
    """Float columns are equal within the tolerance. Labels, index names, dtypes, and other columns are exact."""
    frame = pd.DataFrame(
        {
            "age": [0.5, 0.5, 1.5, 1.5],
            "sex": ["Female", "Male", "Female", "Male"],
            "draw_0": [0.1, 0.2, 0.3, 0.4],
            "count": [1, 2, 3, 4],
        }
    ).set_index(["age", "sex"])
    assert check_equality(frame, change(frame.copy()), TOLERANCE) is expected


def test_frame_tolerance_applies_only_to_its_columns() -> None:
    """With columns set, a float column outside them must be exactly equal."""
    frame = pd.DataFrame({"age_start": [0.5, 1.5], "value": [0.1, 0.3]})
    tolerance = Tolerance(rtol=DEFAULT_RTOL, columns=("value",))
    value_moved = frame.assign(value=[below_tolerance(0.1), 0.3])
    age_moved = frame.assign(age_start=[below_tolerance(0.5), 1.5])
    assert check_equality(frame, value_moved, tolerance)
    assert not check_equality(frame, age_moved, tolerance)
    assert check_equality(frame, age_moved, TOLERANCE)


def test_series_within_tolerance() -> None:
    """A float series is equal within the tolerance, and its name and index still count."""
    series = pd.Series([0.1, 0.3], index=pd.Index(["a", "b"], name="key"), name="value")
    moved = series.copy()
    moved.iloc[0] = below_tolerance(0.1)
    assert check_equality(series, moved, TOLERANCE)
    assert not check_equality(series, moved)
    assert not check_equality(series, moved.rename("count"), TOLERANCE)
    assert not check_equality(series, moved.rename_axis("other"), TOLERANCE)


@pytest.mark.parametrize(
    "reference, candidate, expected",
    [
        pytest.param(0.1, below_tolerance(0.1), True, id="float"),
        pytest.param(0.1, above_tolerance(0.1), False, id="float_above"),
        pytest.param(np.float64(0.1), np.float64(below_tolerance(0.1)), True, id="np_float"),
        pytest.param([0.1, "a"], [below_tolerance(0.1), "a"], True, id="list"),
        pytest.param([0.1, "a"], [0.1, "b"], False, id="list_string_exact"),
        pytest.param([0.1], (0.1,), False, id="list_versus_tuple"),
        pytest.param(
            {"yld_only": False, "age_start": 7.0},
            {"yld_only": False, "age_start": below_tolerance(7.0)},
            True,
            id="dict",
        ),
        pytest.param({"a": 0.1}, {"b": 0.1}, False, id="dict_keys"),
        pytest.param({"a": [0.1]}, {"a": [below_tolerance(0.1)]}, True, id="nested"),
        pytest.param({"a": 7}, {"a": 7.0}, True, id="int_and_float_as_before"),
        pytest.param({"a": 7}, {"a": 8}, False, id="int_exact"),
    ],
)
def test_values_within_tolerance(reference: Any, candidate: Any, expected: bool) -> None:
    """Floats, also inside lists, tuples, and dicts, are equal within the tolerance. Other values use ==."""
    assert check_equality(reference, candidate, TOLERANCE) is expected


def test_compare_items_passes_the_tolerance() -> None:
    reference, candidate = {"a": 0.1}, {"a": below_tolerance(0.1)}
    assert compare_items(reference, candidate, lambda value, _: value) == Comparison(
        different=["a"]
    )
    assert compare_items(reference, candidate, lambda value, _: value, TOLERANCE).equal


def artifact_data_moved(move: Any) -> dict[str, Any]:
    """Artifact keys with every float value moved by ``move``, and labels unchanged."""
    data = artifact_data_with_draws()
    key = "population.structure"
    data[key] = data[key].map(move)
    restrictions = data["cause.maternal_disorders.restrictions"]
    restrictions["age_start"] = move(restrictions["age_start"])
    return data


def test_artifacts_values_below_tolerance(tmp_path: Path) -> None:
    """Fixture A3-A: every float value moved by one unit in the last place, in another order, is not reported."""
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data_with_draws())
    data = artifact_data_moved(below_tolerance)
    key = "population.structure"
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**data, key: in_other_order(data[key])}
    )
    assert compare_artifacts(reference, candidate) == Comparison()
    assert compare_artifacts(reference, candidate, rtol=0) == Comparison(
        different=["cause.maternal_disorders.restrictions", key]
    )


def test_artifacts_one_value_above_tolerance(tmp_path: Path) -> None:
    """Fixture A3-B: fixture A3-A with one value moved above the tolerance is reported as different."""
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data_with_draws())
    data = artifact_data_moved(below_tolerance)
    key = "population.structure"
    data[key].loc[("Female", 2023), "draw_0"] = above_tolerance(0.1)
    candidate = write_artifact_other_layout(
        tmp_path / "candidate.hdf", {**data, key: in_other_order(data[key])}
    )
    assert compare_artifacts(reference, candidate) == Comparison(different=[key])


def test_artifacts_tolerance_arguments(tmp_path: Path) -> None:
    """rtol and atol set the tolerance of compare_artifacts."""
    reference = write_artifact(tmp_path / "reference.hdf", artifact_data_with_draws())
    candidate = write_artifact(
        tmp_path / "candidate.hdf", artifact_data_moved(above_tolerance)
    )
    assert not compare_artifacts(reference, candidate).equal
    assert compare_artifacts(reference, candidate, rtol=1e-8).equal
    assert compare_artifacts(reference, candidate, rtol=0, atol=1e-8).equal
    with pytest.raises(ValueError, match="rtol and atol"):
        compare_artifacts(reference, candidate, rtol=-1.0)


def shards_moved(move: Any) -> dict[str, pd.DataFrame]:
    """SHARDS with every value moved by ``move``."""
    return {
        name: frame.assign(value=frame["value"].map(move)) for name, frame in SHARDS.items()
    }


def test_results_values_below_tolerance(reference: Path, tmp_path: Path) -> None:
    """Fixture R4-A: every value moved by one unit in the last place, in another order, is not reported."""
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", shards_in_other_order(shards_moved(below_tolerance))
    )
    assert compare_results(reference, candidate) == Comparison()
    assert compare_results(reference, candidate, rtol=0) == Comparison(
        different=sorted(SHARDS)
    )


def test_results_one_value_above_tolerance(reference: Path, tmp_path: Path) -> None:
    """Fixture R4-B: fixture R4-A with one value moved above the tolerance is reported as different."""
    shards = shards_moved(below_tolerance)
    name = "deaths/bbbb.parquet"
    shards[name] = shards[name].assign(value=[above_tolerance(0.1), below_tolerance(0.3)])
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", shards_in_other_order(shards)
    )
    assert compare_results(reference, candidate) == Comparison(different=[name])


def test_results_other_float_columns_are_exact(tmp_path: Path) -> None:
    """Only value is equal within the tolerance. A float identifying column must be exactly equal."""
    name = "deaths/aaaa.parquet"
    frame = SHARDS[name].assign(age_start=[0.5, 1.5])
    reference = write_shards(tmp_path / "reference", {name: frame})
    value_moved = frame.assign(value=frame["value"].map(below_tolerance))
    age_moved = frame.assign(age_start=frame["age_start"].map(below_tolerance))
    value_candidate = write_shards(tmp_path / "value", {name: value_moved})
    age_candidate = write_shards(tmp_path / "age", {name: age_moved})
    assert compare_results(reference, value_candidate) == Comparison()
    assert compare_results(reference, age_candidate) == Comparison(different=[name])


def test_results_repeated_row_labels_within_tolerance(tmp_path: Path) -> None:
    """Tied rows are paired by value in sorted order, so moved values in another order are equal."""
    name = "deaths/aaaa.parquet"
    reference = write_shards(
        tmp_path / "reference", {name: repeated_label_shard([0.1, 0.2, 0.3])}
    )
    moved = repeated_label_shard([below_tolerance(0.1), below_tolerance(0.2), 0.3])
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", {name: shard_in_other_order(moved)}
    )
    assert compare_results(reference, candidate) == Comparison()


def test_results_tolerance_arguments(reference: Path, tmp_path: Path) -> None:
    """rtol and atol set the tolerance of compare_results."""
    candidate = write_shards(tmp_path / "candidate", shards_moved(above_tolerance))
    assert not compare_results(reference, candidate).equal
    assert compare_results(reference, candidate, rtol=1e-8).equal
    assert compare_results(reference, candidate, rtol=0, atol=1e-8).equal
    with pytest.raises(ValueError, match="rtol and atol"):
        compare_results(reference, candidate, atol=-1.0)


def floats_in(parts: Any) -> list[float]:
    if isinstance(parts, list):
        return [number for part in parts for number in floats_in(part)]
    return [parts] if isinstance(parts, float) else []


@pytest.mark.parametrize(
    "text, parts",
    [
        ("no numbers\n", ["no numbers\n"]),
        ("mean 0.25 of 4", ["mean ", 0.25, " of 4"]),
        ("0.1", ["", 0.1, ""]),
        ("x=-.5, y=1e-16, z=2.5E+03", ["x=", -0.5, ", y=", 1e-16, ", z=", 2500.0, ""]),
        ("count 42 in 2026-12-07", ["count 42 in 2026-12-07"]),
        ("ends with 3.", ["ends with 3."]),
        ("1.5-2.5", ["", 1.5, "", -2.5, ""]),
        (["a 0.1\n", "b\n"], [["a ", 0.1, "\n"], ["b\n"]]),
    ],
)
def test_split_numbers(text: Any, parts: Any) -> None:
    """Numbers with a decimal point or an exponent are split out with their text. Integers stay text."""
    split = _split_numbers(text)
    assert split == parts
    assert all(isinstance(number, WrittenNumber) for number in floats_in(split))


def text_cell(stdout: str, table: str, count: int) -> dict[str, Any]:
    """A code cell that prints a line and displays a table, as text and HTML."""
    return {
        "cell_type": "code",
        "execution_count": count,
        "id": f"t{count}",
        "metadata": {},
        "source": "print(ratio)\ntable\n",
        "outputs": [
            {"name": "stdout", "output_type": "stream", "text": [stdout, "done\n"]},
            {
                "output_type": "execute_result",
                "execution_count": count,
                "data": {"text/plain": table, "text/html": f"<td>{table}</td>"},
                "metadata": {},
            },
        ],
    }


def text_notebook(
    ratio: str = "0.3", rate: str = "0.012", count: str = "42"
) -> dict[str, Any]:
    return notebook(
        [
            text_cell(f"acmrisk ratio {ratio}\n", f"live_birth  {rate}  n={count}", 1),
            *notebook_cells(),
        ]
    )


TEXT_NOTEBOOK = "results/executed/text.ipynb"


@pytest.fixture
def text_reference(tmp_path: Path) -> Path:
    return write_notebooks(
        tmp_path / "reference", {**NOTEBOOKS, TEXT_NOTEBOOK: text_notebook()}
    )


def test_notebooks_numbers_below_tolerance(text_reference: Path, tmp_path: Path) -> None:
    """Fixture N4-A: numbers in text outputs moved by rounding, as a sum in another order moves them, are not reported."""
    moved = text_notebook(ratio=repr(0.1 + 0.2), rate=repr(below_tolerance(0.012)))
    candidate = write_notebooks(tmp_path / "candidate", {**NOTEBOOKS, TEXT_NOTEBOOK: moved})
    assert compare_notebooks(text_reference, candidate) == Comparison()
    assert compare_notebooks(text_reference, candidate, rtol=0) == Comparison(
        different=[TEXT_NOTEBOOK]
    )


def test_notebooks_one_number_above_tolerance(text_reference: Path, tmp_path: Path) -> None:
    """Fixture N4-B: fixture N4-A with one number moved above the tolerance is reported as different."""
    moved = text_notebook(ratio=repr(0.1 + 0.2), rate=repr(above_tolerance(0.012)))
    candidate = write_notebooks(tmp_path / "candidate", {**NOTEBOOKS, TEXT_NOTEBOOK: moved})
    assert compare_notebooks(text_reference, candidate) == Comparison(
        different=[TEXT_NOTEBOOK]
    )


@pytest.mark.parametrize(
    "candidate_notebook, expected_equal",
    [
        pytest.param(text_notebook(rate="0.01200"), False, id="same_value_other_format"),
        pytest.param(text_notebook(rate="1.2e-02"), False, id="same_value_exponent"),
        pytest.param(text_notebook(count="43"), False, id="integer_exact"),
        pytest.param(text_notebook(count="42.0"), False, id="integer_to_float"),
        pytest.param(text_notebook(ratio="0.3 (rounded)"), False, id="text_exact"),
    ],
)
def test_notebooks_text_around_numbers(
    text_reference: Path, tmp_path: Path, candidate_notebook: Any, expected_equal: bool
) -> None:
    """The same value written another way, integers, and the other text are still compared exactly."""
    candidate = write_notebooks(
        tmp_path / "candidate", {**NOTEBOOKS, TEXT_NOTEBOOK: candidate_notebook}
    )
    assert compare_notebooks(text_reference, candidate).equal is expected_equal


def notebook_with_numbers_outside_text() -> dict[str, Any]:
    """A notebook with float numbers in a source, an image, and an error output."""
    nb = json.loads(json.dumps(NOTEBOOKS["results/executed/maternal.ipynb"]))
    nb["cells"][1]["outputs"][1]["data"]["image/png"] = "iVBORw0.1KGgo="
    nb["cells"][2]["outputs"] = [
        {"output_type": "error", "ename": "AssertionError", "evalue": "ratio 1.02"}
    ]
    return nb


def change_source_number(nb: dict[str, Any]) -> None:
    nb["cells"][1]["source"] = f"deaths = {below_tolerance(1.5)!r}\nprint(deaths)\n"


def change_image_number(nb: dict[str, Any]) -> None:
    nb["cells"][1]["outputs"][1]["data"]["image/png"] = "iVBORw0.10KGgo="


def change_error_number(nb: dict[str, Any]) -> None:
    nb["cells"][2]["outputs"][0]["evalue"] = f"ratio {below_tolerance(1.02)!r}"


@pytest.mark.parametrize(
    "change", [change_source_number, change_image_number, change_error_number]
)
def test_notebooks_numbers_outside_text_outputs_are_exact(
    tmp_path: Path, change: Any
) -> None:
    """A number moved within the tolerance in a source, an image, or an error is reported."""
    name = "results/executed/maternal.ipynb"
    reference_nb = notebook_with_numbers_outside_text()
    candidate_nb = notebook_with_numbers_outside_text()
    change(candidate_nb)
    reference = write_notebooks(tmp_path / "reference", {**NOTEBOOKS, name: reference_nb})
    candidate = write_notebooks(tmp_path / "candidate", {**NOTEBOOKS, name: candidate_nb})
    assert compare_notebooks(reference, candidate) == Comparison(different=[name])


def test_notebooks_tolerance_arguments(text_reference: Path, tmp_path: Path) -> None:
    """rtol and atol set the tolerance of compare_notebooks."""
    moved = text_notebook(rate=repr(above_tolerance(0.012)))
    candidate = write_notebooks(tmp_path / "candidate", {**NOTEBOOKS, TEXT_NOTEBOOK: moved})
    assert not compare_notebooks(text_reference, candidate).equal
    assert compare_notebooks(text_reference, candidate, rtol=1e-8).equal
    assert compare_notebooks(text_reference, candidate, rtol=0, atol=1e-8).equal
    with pytest.raises(ValueError, match="rtol and atol"):
        compare_notebooks(text_reference, candidate, rtol=-1.0)


@pytest.mark.parametrize(
    "reference, candidate, expected",
    [
        pytest.param("0.3", "0.3", True, id="same_text"),
        pytest.param("0.3", repr(0.1 + 0.2), True, id="value_within_tolerance"),
        pytest.param("0.3", "0.3000001", False, id="value_above_tolerance"),
        pytest.param("0.012", "0.01200", False, id="same_value_other_text"),
        pytest.param("-0.0", "0.0", False, id="signed_zero"),
    ],
)
def test_written_numbers(reference: str, candidate: str, expected: bool) -> None:
    """Written numbers are equal by value within the tolerance, but the same value written another way is not."""
    assert (
        check_equality([WrittenNumber(reference)], [WrittenNumber(candidate)], TOLERANCE)
        is expected
    )
