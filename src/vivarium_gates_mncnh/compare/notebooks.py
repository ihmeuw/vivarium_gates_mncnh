"""Compare two notebook directories by the content of each executed notebook."""

import json
import re
from pathlib import Path
from typing import Any

from vivarium_gates_mncnh.compare.utilities import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    Comparison,
    Tolerance,
    WrittenNumber,
    compare_items,
    find_files,
)

NOTEBOOKS_PATTERN = "**/executed/*.ipynb"

FLOAT_PATTERN = re.compile(r"-?(?:\d*\.\d+|\d+(?=[eE][-+]?\d))(?:[eE][-+]?\d+)?")
"""A number in text that is compared as a float: it has a decimal point with a
digit after it, or an exponent, such as ``0.25``, ``-.5``, or ``1e-16``. An
integer such as ``42`` is compared as text."""


def compare_notebooks(
    reference: Path,
    candidate: Path,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> Comparison:
    """Compare the executed notebooks in two notebook directories.

    Notebooks are paired by their path relative to each directory. Each pair must
    have the same cells in the same order, with the same type, source,
    execution count, and outputs. Notebook, cell, and output metadata are
    ignored, and so are cell IDs.

    In text outputs, which are stream text and every ``text/*`` output such as
    ``text/plain`` and ``text/html``, each number that ``FLOAT_PATTERN`` matches
    must be equal within ``rtol`` and ``atol`` (see ``within_tolerance``). The
    rest of the text must be exactly equal. The same value written another way,
    such as ``0.012`` and ``0.01200``, is a change in formatting, so it is not
    equal (see ``WrittenNumber``). Pass ``rtol=0`` and ``atol=0`` for exact
    equality. Images, sources, and error outputs are compared exactly.

    Raises
    ------
    ComparisonError
        If either path is not a directory, has no executed notebooks, or has a
        notebook that cannot be read.
    ValueError
        If ``rtol`` or ``atol`` is less than zero.
    """
    return compare_items(
        reference=find_files(reference, "reference", NOTEBOOKS_PATTERN),
        candidate=find_files(candidate, "candidate", NOTEBOOKS_PATTERN),
        load=lambda path, _: _cells(path),
        tolerance=Tolerance(rtol=rtol, atol=atol),
    )


def _cells(path: Path) -> list[dict[str, Any]]:
    """Return the content of each cell in a notebook file."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("not a notebook: it has no list of cells")
    return [_cell_content(cell) for cell in notebook["cells"]]


def _cell_content(cell: dict[str, Any]) -> dict[str, Any]:
    """Return what a cell holds: its type, source, execution count, and outputs."""
    content = {key: value for key, value in cell.items() if key not in ("metadata", "id")}
    if "outputs" in cell:
        content["outputs"] = [_output_content(output) for output in cell["outputs"]]
    return content


def _output_content(output: dict[str, Any]) -> dict[str, Any]:
    """Return an output without its metadata, with the numbers in its text split out.

    See ``_split_numbers``.
    """
    content = {key: value for key, value in output.items() if key != "metadata"}
    if output.get("output_type") == "stream" and "text" in output:
        content["text"] = _split_numbers(output["text"])
    if isinstance(output.get("data"), dict):
        content["data"] = {
            mime_type: _split_numbers(value) if mime_type.startswith("text/") else value
            for mime_type, value in output["data"].items()
        }
    return content


def _split_numbers(text: str | list[str]) -> Any:
    """Split each float number out of ``text`` as a ``WrittenNumber``.

    ``"mean 0.25 of 4"`` becomes ``["mean ", WrittenNumber("0.25"), " of 4"]``. The parts of text
    between the numbers are kept, also when they are empty. A notebook can store
    text as a list of lines, so a list is split line by line.
    """
    if isinstance(text, list):
        return [_split_numbers(line) for line in text]
    if not isinstance(text, str):
        return text
    parts: list[str | WrittenNumber] = []
    position = 0
    for match in FLOAT_PATTERN.finditer(text):
        parts += [text[position : match.start()], WrittenNumber(match.group())]
        position = match.end()
    parts.append(text[position:])
    return parts
