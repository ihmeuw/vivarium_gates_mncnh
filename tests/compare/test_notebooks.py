import json
from pathlib import Path
from typing import Any

import pytest

from vivarium_gates_mncnh.compare import Comparison, ComparisonError, compare_notebooks

from .helpers import same_bytes, write_files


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
