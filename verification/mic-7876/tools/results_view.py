"""Build a results view for the results notebooks.

The results notebooks find their runs as ``<base>/<location>/<newest child>/results``,
read ``model_specification.yaml`` from beside ``results/``, and require every entry
in ``<base>`` to be a location folder. A results view is a folder with that shape
that holds only the runs given on the command line::

    VIEW_DIR/
        ethiopia/<timestamp> -> /resolved/ethiopia/run/directory
        pakistan/<timestamp> -> /resolved/pakistan/run/directory

Each link is named after the run's psimulate launch timestamp (see
:func:`run_timestamp`), because ``ValidationContext`` in
``neonatal_checks_validation_context.ipynb`` parses that folder name as a date. The
script also writes a JSON manifest that records, for each location, the link name and
the resolved run directory, and the view folder::

    {"links": {"ethiopia": "<timestamp>", ...},
     "locations": {"ethiopia": "<run dir>", ...}, "view": "<VIEW_DIR>"}

Usage::

    python results_view.py --view VIEW_DIR --manifest MANIFEST_JSON \\
        --run LOCATION=PATH [--run LOCATION=PATH ...]

``PATH`` is either a run directory (it contains ``results/`` and
``model_specification.yaml``) or a folder whose only child folder is such a run
directory, as the YAML runner writes ``<out>/<location>/<timestamp>/``.

If ``VIEW_DIR`` exists, it is removed first, but only if it is a previous view:
a real folder that contains only real location folders, which contain only
symlinks. The script removes those entries one at a time and never removes
anything else. It exits with a non-zero status and a message on any error.

This script uses only the standard library, so it runs in any of the verification
environments.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path

_TIMESTAMP_PATTERN = re.compile(r"^\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}$")
"""psimulate's launch timestamp, ``%Y_%m_%d_%H_%M_%S``, which names each view link."""

_SENTINEL = "_SUCCESS"
"""The file that dagger's simulation step writes into a complete run directory."""

_LOCATION_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class ResultsViewError(Exception):
    """An error that stops the script with a message and a non-zero exit status."""


def is_run_directory(path: Path) -> bool:
    """Return whether ``path`` is a psimulate run directory.

    Parameters
    ----------
    path
        The folder to check.

    Returns
    -------
        True if ``path`` holds a ``results`` folder and a ``model_specification.yaml``
        file.
    """
    return (path / "results").is_dir() and (path / "model_specification.yaml").is_file()


def find_run_directory(path: Path) -> Path:
    """Return the resolved run directory that ``path`` names.

    Parameters
    ----------
    path
        A run directory, or a folder whose only child folder is a run directory.

    Returns
    -------
        The run directory, with symlinks resolved.

    Raises
    ------
    ResultsViewError
        If ``path`` does not exist, is not a folder, or is neither of the two
        accepted shapes.
    """
    if not path.exists():
        raise ResultsViewError(f"Run path '{path}' does not exist.")
    if not path.is_dir():
        raise ResultsViewError(f"Run path '{path}' is not a folder.")
    if is_run_directory(path):
        return path.resolve()

    child_folders = sorted(child for child in path.iterdir() if child.is_dir())
    run_folders = [child for child in child_folders if is_run_directory(child)]
    # Several child folders mean several runs, or a partial run beside a complete
    # one. The notebooks would take the newest, so refuse rather than guess.
    if len(child_folders) == 1 and len(run_folders) == 1:
        return run_folders[0].resolve()
    child_names = [child.name for child in child_folders]
    run_names = [child.name for child in run_folders]
    raise ResultsViewError(
        f"Run path '{path}' is not a run directory (it needs 'results/' and "
        "'model_specification.yaml'). It also does not hold exactly one child folder that "
        f"is a run directory and no other child folder. Child folders: {child_names}. "
        f"Run directories among them: {run_names}."
    )


def run_timestamp(run_directory: Path) -> str:
    """Return the psimulate launch timestamp of a run directory.

    The view names each link after this timestamp, because
    ``vivarium.validation.ValidationContext`` parses the name of the folder that
    holds ``results/`` as ``%Y_%m_%d_%H_%M_%S``.

    Parameters
    ----------
    run_directory
        A resolved run directory.

    Returns
    -------
        The run directory's own name when it is a timestamp, as the YAML runner names
        it. Otherwise the timestamp that dagger's ``_SUCCESS`` sentinel records in
        ``psimulate_run`` (``"<model name>/<timestamp>"``), because dagger names the
        directory after the step's output key.

    Raises
    ------
    ResultsViewError
        If neither source gives a timestamp.
    """
    if _TIMESTAMP_PATTERN.match(run_directory.name):
        return run_directory.name
    sentinel = run_directory / _SENTINEL
    try:
        psimulate_run = json.loads(sentinel.read_text(encoding="utf-8"))["psimulate_run"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ResultsViewError(
            f"Run directory '{run_directory}' is not named after a psimulate timestamp, "
            f"and its '{_SENTINEL}' file does not give one ({type(error).__name__}: "
            f"{error})."
        ) from None
    timestamp = str(psimulate_run).rsplit("/", 1)[-1]
    if not _TIMESTAMP_PATTERN.match(timestamp):
        raise ResultsViewError(
            f"The '{_SENTINEL}' file of '{run_directory}' records psimulate_run "
            f"'{psimulate_run}', which does not end in a %Y_%m_%d_%H_%M_%S timestamp."
        )
    return timestamp


def parse_run_argument(value: str) -> tuple[str, Path]:
    """Split one ``--run`` value into a lowercased location and a path.

    Parameters
    ----------
    value
        A string of the form ``LOCATION=PATH``.

    Returns
    -------
        The lowercased location and the path.

    Raises
    ------
    ResultsViewError
        If the value has no ``=``, has an empty path, or has a location that cannot
        be used as a folder name in the view.
    """
    location, separator, path = value.partition("=")
    location = location.strip().lower()
    if not separator or not path:
        raise ResultsViewError(f"--run value '{value}' is not of the form LOCATION=PATH.")
    if not _LOCATION_PATTERN.match(location):
        raise ResultsViewError(
            f"--run value '{value}' has the location '{location}'. A location must "
            "contain only letters, digits, '_' and '-', and start with a letter or digit."
        )
    return location, Path(path)


def is_previous_view(view: Path) -> bool:
    """Return whether ``view`` is a folder that this script can safely remove.

    Parameters
    ----------
    view
        The folder to check.

    Returns
    -------
        True if ``view`` is a real folder whose entries are all real folders, and the
        entries of those folders are all symlinks.
    """
    if view.is_symlink() or not view.is_dir():
        return False
    for location_folder in view.iterdir():
        if location_folder.is_symlink() or not location_folder.is_dir():
            return False
        for entry in location_folder.iterdir():
            if not entry.is_symlink():
                return False
    return True


def remove_previous_view(view: Path) -> None:
    """Remove a previous view, one symlink and one empty folder at a time.

    Parameters
    ----------
    view
        A folder for which :func:`is_previous_view` is true.

    Raises
    ------
    ResultsViewError
        If ``view`` is not a previous view.
    """
    if not is_previous_view(view):
        raise ResultsViewError(
            f"View folder '{view}' exists and is not a previous results view. It may "
            "contain only location folders that contain only symlinks. Remove it by "
            "hand or choose another --view."
        )
    # Unlink and rmdir, not a recursive delete: if something other than a symlink
    # appears after the check, rmdir fails and nothing else is removed.
    for location_folder in view.iterdir():
        for link in location_folder.iterdir():
            link.unlink()
        location_folder.rmdir()
    view.rmdir()


def write_manifest(manifest: Path, content: dict) -> None:
    """Write ``content`` to ``manifest`` as JSON, replacing any earlier file at once.

    Parameters
    ----------
    manifest
        The path of the manifest file.
    content
        The manifest content.
    """
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # Write beside the target and rename, so that a reader never sees a partial file.
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=manifest.parent, prefix=f".{manifest.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(file_descriptor, "w") as file:
            json.dump(content, file, indent=2, sort_keys=True)
            file.write("\n")
        os.replace(temporary_name, manifest)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def build_view(view: Path, manifest: Path, runs: list[str]) -> dict:
    """Build the results view and write its manifest.

    Every check runs before anything on disk changes.

    Parameters
    ----------
    view
        The view folder to create.
    manifest
        The manifest file to write. It must not be inside ``view``.
    runs
        The ``--run`` values, each of the form ``LOCATION=PATH``.

    Returns
    -------
        The manifest content.

    Raises
    ------
    ResultsViewError
        On any invalid argument, run path or existing view folder.
    """
    if not runs:
        raise ResultsViewError("At least one --run LOCATION=PATH is required.")

    # Keep the caller's spelling of the view path, because the notebooks print the
    # path they are given and the arm comparison replaces it by that spelling.
    view = Path(os.path.abspath(view))
    manifest = Path(os.path.abspath(manifest))
    resolved_view = view.resolve()
    if manifest.resolve().is_relative_to(resolved_view):
        raise ResultsViewError(
            f"Manifest '{manifest}' is inside the view folder '{view}'. The notebooks "
            "require every entry in the view to be a location folder."
        )
    if manifest.is_dir():
        raise ResultsViewError(f"Manifest '{manifest}' is a folder.")

    locations: dict[str, Path] = {}
    links: dict[str, str] = {}
    for value in runs:
        location, path = parse_run_argument(value)
        if location in locations:
            raise ResultsViewError(f"Location '{location}' is given more than once.")
        run_directory = find_run_directory(path)
        if resolved_view.is_relative_to(run_directory):
            raise ResultsViewError(
                f"View folder '{view}' is inside the run directory '{run_directory}'."
            )
        locations[location] = run_directory
        links[location] = run_timestamp(run_directory)

    if view.exists() or view.is_symlink():
        remove_previous_view(view)

    view.mkdir(parents=True)
    for location, run_directory in locations.items():
        location_folder = view / location
        location_folder.mkdir()
        (location_folder / links[location]).symlink_to(
            run_directory, target_is_directory=True
        )

    content = {
        "links": links,
        "locations": {location: str(path) for location, path in locations.items()},
        "view": str(view),
    }
    write_manifest(manifest, content)
    return content


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface.

    Parameters
    ----------
    argv
        The command-line arguments, without the program name. If None, the
        arguments of the current process are used.

    Returns
    -------
        The exit status: 0 on success, 1 on any error.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Build a folder of location symlinks that the MNCNH results notebooks can "
            "read, and a JSON manifest of the run directories."
        )
    )
    parser.add_argument("--view", required=True, type=Path, help="The view folder to create.")
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="The JSON manifest to write. It must not be inside the view folder.",
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="LOCATION=PATH",
        help=(
            "A location and its run. PATH is a run directory or a folder that holds "
            "exactly one run directory. Give once per location."
        ),
    )
    args = parser.parse_args(argv)
    try:
        content = build_view(args.view, args.manifest, args.run)
    except (ResultsViewError, OSError) as error:
        print(f"results_view: error: {error}", file=sys.stderr)
        return 1
    print(json.dumps(content, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
