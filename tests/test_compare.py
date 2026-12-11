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
from vivarium_gates_mncnh.compare.ordering import in_label_order
from vivarium_gates_mncnh.compare.results import _load_shard
from vivarium_gates_mncnh.compare.utilities import check_equality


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
    changed = shard("deaths", 1, value=np.nextafter(0.1, 1.0))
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
    data["population.structure"].iloc[0, 0] = np.nextafter(0.1, 1.0)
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
    """Fixture B: fixture A with one value changed by one unit in the last place is reported as different."""
    data = artifact_data_with_draws()
    reference = write_artifact(tmp_path / "reference.hdf", data)
    key = "population.structure"
    changed = data[key].copy()
    changed.loc[("Female", 2023), "draw_0"] = np.nextafter(0.1, 1.0)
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
    changed = shard("deaths", 1, value=np.nextafter(0.1, 1.0))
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
    changed = repeated_label_shard([0.1, np.nextafter(0.2, 1.0), 0.3])
    candidate = write_shards_other_metadata(
        tmp_path / "candidate", {name: shard_in_other_order(changed)}
    )
    assert compare_results(reference, candidate) == Comparison(different=[name])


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


def labelled_series() -> pd.Series:
    """A series with a two-level index, already in label order."""
    return labelled_frame()["draw_0"].rename("value")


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


@pytest.mark.parametrize(
    "change, expected",
    [
        pytest.param(lambda s: s, [], id="same"),
        pytest.param(
            lambda s: s.where(s != 0.1, np.nextafter(0.1, 1.0)),
            ["risk_factor.series"],
            id="value_one_ulp",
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
