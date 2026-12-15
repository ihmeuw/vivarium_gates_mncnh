from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from vivarium_gates_mncnh.compare import Comparison, ComparisonError, compare_results
from vivarium_gates_mncnh.compare.results import _load_shard
from vivarium_gates_mncnh.compare.utilities import check_equality

from .helpers import (
    SHARDS,
    same_bytes,
    shard,
    shard_in_other_order,
    write_files,
    write_shards,
)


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
