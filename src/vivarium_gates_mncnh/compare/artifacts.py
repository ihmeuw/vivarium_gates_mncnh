"""Compare two artifact files key by key."""

from pathlib import Path
from typing import Any

import pandas as pd
from vivarium.artifact import Artifact, ArtifactException

from vivarium_gates_mncnh.compare.equality import DEFAULT_ATOL, DEFAULT_RTOL
from vivarium_gates_mncnh.compare.ordering import in_label_order
from vivarium_gates_mncnh.compare.utilities import (
    READ_ERRORS,
    Comparison,
    ComparisonError,
    compare_items,
    reraise_read_errors,
)

KEYSPACE_KEY = "metadata.keyspace"
"""The artifact key that lists the other keys. The key set already covers it."""


def compare_artifacts(
    reference: Path,
    candidate: Path,
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> Comparison:
    """Compare the keys in two artifact files. The file names can differ.

    Both artifacts are read with vivarium's ``Artifact``, as a simulation reads
    them. The key sets must be equal, and each key's data must be equal.
    Differences in the HDF file itself, such as the order in which keys were
    written, are ignored. The ``metadata.keyspace`` key is not compared,
    because the key set already covers it.

    Every float that is data is equal within ``rtol`` and ``atol``: the float
    columns of a frame, a float series, a single float, and floats inside dicts
    and lists. Labels, dtypes, index names, and all other values must be
    exactly equal. Pass ``rtol=0`` and ``atol=0`` for exact equality. See
    ``check_equality``.

    The defaults are ``DEFAULT_RTOL`` (1e-12) and ``DEFAULT_ATOL`` (0). A
    candidate value ``c`` is equal to its reference value ``r`` when
    ``|c - r| <= atol + rtol * |r|``, so the reference value sets the scale.

    The row, column, and index level order of a frame or a series is ignored:
    each side's data is put in a fixed order with ``in_label_order`` before it
    is compared.
    The order inside other ordered collections, such as lists, still counts.

    Raises
    ------
    ComparisonError
        If either path is not an artifact file with keys, or a key cannot be read.
    ValueError
        If ``rtol`` or ``atol`` is negative or NaN.
    """
    return compare_items(
        reference=_open_artifact(reference, "reference"),
        candidate=_open_artifact(candidate, "candidate"),
        load=_load_key,
        rtol=rtol,
        atol=atol,
    )


def _load_key(artifact: Artifact, key: str) -> Any:
    """Load one key's data from ``artifact``, with a frame or a series in a fixed order.

    A frame or a series is passed through ``in_label_order``. Any other value is
    returned as ``Artifact.load`` returns it.
    """
    data = artifact.load(key)
    if isinstance(data, pd.DataFrame):
        return in_label_order(data)
    if isinstance(data, pd.Series):
        return in_label_order(data)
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
