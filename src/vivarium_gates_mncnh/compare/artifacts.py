"""Compare two artifact files key by key."""

from pathlib import Path
from typing import Any

import pandas as pd
from vivarium.artifact import Artifact, ArtifactException

from vivarium_gates_mncnh.compare.utilities import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    READ_ERRORS,
    Comparison,
    ComparisonError,
    Tolerance,
    compare_items,
    in_label_order,
    reraise_read_errors,
)

KEYSPACE_KEY = "metadata.keyspace"
"""The artifact key that lists the other keys. The key set already covers it."""


def compare_artifacts(
    reference: Path,
    candidate: Path,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> Comparison:
    """Compare the keys in two artifact files. The file names can differ.

    Both artifacts are read with vivarium's ``Artifact``, as a simulation reads
    them. The key sets must be equal, and each key's data must be equal. Float
    values, in frame columns and inside other values such as dicts, must be
    equal within ``rtol`` and ``atol`` (see ``within_tolerance``). Everything
    else must be exactly equal, including labels, dtypes, and index names. Pass
    ``rtol=0`` and ``atol=0`` for exact equality. Differences in the HDF file
    itself, such as the order in which keys were written, are ignored. The
    ``metadata.keyspace`` key is not compared, because the key set already
    covers it.

    The row, column, and index level order of a frame is ignored: rows are
    matched by their index labels and columns by their labels. A key whose
    frame has labels that cannot be put in order is reported in
    ``Comparison.invalid``. The order inside other values, such as lists, still
    counts.

    When a frame repeats row labels, the tied rows are paired by their data in
    sorted order. If the frame has more than one data column, a change within
    the tolerance can pair tied rows differently, and the key is then reported
    as different.

    Raises
    ------
    ComparisonError
        If either path is not an artifact file with keys, or a key cannot be read.
    ValueError
        If ``rtol`` or ``atol`` is less than zero.
    """
    return compare_items(
        reference=_open_artifact(reference, "reference"),
        candidate=_open_artifact(candidate, "candidate"),
        load=_load_key,
        tolerance=Tolerance(rtol=rtol, atol=atol),
    )


def _load_key(artifact: Artifact, key: str) -> Any:
    """Load one key's data from ``artifact``, with a frame in a fixed order.

    A frame is passed through ``in_label_order`` with no row columns, so its
    index identifies its rows. Any other value is returned as ``Artifact.load``
    returns it.

    Raises
    ------
    InvalidLabelsError
        If the key's frame has labels that cannot be put in order.
    """
    data = artifact.load(key)
    if isinstance(data, pd.DataFrame):
        return in_label_order(data, row_columns=[])
    return data


def _open_artifact(path: Path, side: str) -> dict[str, Artifact]:
    """Open an artifact and map each key to it. ``side`` is "reference" or "candidate".

    ``metadata.keyspace`` is left out of the mapping. The file is not changed.
    An artifact with no other keys is refused. ``Artifact`` writes a keyspace
    into a file that has none, so such a file is changed before it is refused.
    """
    # Artifact creates a file at a path that has none.
    if not path.is_file():
        raise ComparisonError(f"{side} artifact is not a file: {path}")
    with reraise_read_errors(f"{side} artifact {path}", (*READ_ERRORS, ArtifactException)):
        artifact = Artifact(path)
    keys = {key: artifact for key in artifact.keys if key != KEYSPACE_KEY}
    if not keys:
        raise ComparisonError(f"{side} artifact has no keys: {path}")
    return keys
