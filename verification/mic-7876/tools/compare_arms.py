"""
===========================
Verification arm comparison
===========================

Compare the outputs of two arms of the MIC-7876 verification run.

Each arm is described by a JSON file::

    {
        "name": "s1",
        "view_manifest": "<path to view.json or results_view.json>",
        "junit": "<path to pytest.xml>",
        "executed_notebooks": "<clone>/tests/model_notebooks/results/executed",
        "started_at": "2026-12-01T09:00:00-08:00"
    }

An arm that builds its own artifact also names it, as ``"data": {"artifact": "<path>"}``,
so that its path is replaced with a placeholder like the arm's other paths.

Run the script as::

    python compare_arms.py ARM_A.json ARM_B.json [--strict] [--rtol RTOL] [--report REPORT.md]

The script imports nothing from this package. It needs only pandas, pyarrow and PyYAML,
so it runs in the environment of any arm. It writes a markdown report to standard output,
and also to ``REPORT.md`` when ``--report`` is given. The report lists every check with
its result and a reason:

1. Locations: both view manifests name the same locations.
2. Result files: per location and metric, both arms have the same task files, and each
   pair of files holds the same data after the columns and rows are sorted. With
   ``--rtol``, floating-point values may differ by that relative tolerance, because
   elementwise functions and sums give different last digits on cluster nodes of
   different hardware. Every other column is still compared exactly.
3. Freshness: every result file, the JUnit report and every executed notebook of an arm
   is newer than the arm's ``started_at``. No result file is missing that the other arm
   has, or that a task recorded in the run's ``metadata/`` folder should have written.
4. Specification files: ``model_specification.yaml``, and ``keyspace.yaml`` and
   ``branches.yaml`` when present, are equal as parsed YAML after the arm's own paths
   are replaced with placeholders.
5. JUnit: each arm ran exactly five results notebook tests, with the same test ids in
   both arms. Every test passed, except a test named with ``--expected-failure``, which
   must fail in both arms; check 6 then requires the same error in the same cell.
6. Executed notebooks: the same notebooks, with the same cells, the same sources and the
   same text outputs after the arm's own paths are replaced with placeholders. In the
   outputs, terminal colour codes are removed, and log timestamps and object memory
   addresses are replaced with placeholders, because they change on every execution.
   A log record that repeats what a GBD worker process wrote to its standard error is
   removed, because that process sometimes prints an error while it exits.

The ``_SUCCESS`` sentinel and the ``logs/`` and ``metadata/`` folders of a run are not
compared. Check 3 uses only the file names in ``metadata/``.

A relative path in an arm file is taken relative to the folder of the arm file.

The exit status is 0 when every check passes. With ``--strict``, any failed check gives
exit status 1. Without it, only a failure of checks 1, 3 or 5 gives exit status 1, and
the other checks report differences in content without failing the run. A malformed arm
file gives exit status 2.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

EXECUTED_NOTEBOOKS_SUFFIX = ("tests", "model_notebooks", "results", "executed")
IGNORED_RESULT_FOLDERS = frozenset({"logs", "metadata"})
SPECIFICATION_FILES = ("model_specification.yaml", "keyspace.yaml", "branches.yaml")
REQUIRED_SPECIFICATION_FILES = frozenset({"model_specification.yaml"})
NOTEBOOK_TEST_NAME = "test_results_notebook"
EXPECTED_NOTEBOOK_TESTS = 5
# A failure of these checks means that a run is incomplete or broken. A failure of the
# other checks is a difference in content, which is expected between S0 and S1.
GATING_CHECKS = frozenset({1, 3, 5})
CHECK_TITLES = {
    1: "Locations",
    2: "Result files",
    3: "Freshness",
    4: "Specification files",
    5: "JUnit",
    6: "Executed notebooks",
}
MAX_LISTED_FILES = 20
# Notebook outputs that change on every execution. The timestamp pattern is loguru's
# default format. It requires the fraction of a second, and then either the UTC offset or
# loguru's " | " separator (the notebooks' handler prints no offset), so that a date
# printed as data, such as a simulation event time, is still compared.
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
LOG_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+(?: [+-]\d{2}:\d{2}|(?= \| ))"
)
MEMORY_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
# Warnings name the kernel's temporary cell file, which holds the kernel's process id.
KERNEL_PID = re.compile(r"ipykernel_\d+")
# vivarium_gbd_access logs whatever its worker process wrote to standard error. The
# worker sometimes prints an "Exception ignored" traceback while it exits, so the record
# appears in some executions and not in others. The record ends at the next log record.
GBD_WORKER_STDERR = re.compile(
    r"^<TIME> \| DEBUG +\| vivarium_gbd_access\._remote\.dispatch:\S+ - GBD worker stderr:\n"
    r"(?:(?!<TIME> \| ).*\n?)*",
    re.MULTILINE,
)
INJECTED_PARAMETERS_TAG = "injected-parameters"
# psimulate writes the keyspace's values in an order that varies from run to run. Task
# ids come from each branch, not from this order, so the order is not compared.
ORDER_INSENSITIVE_FILES = frozenset({"keyspace.yaml"})
MAX_VALUE_LENGTH = 160


class ArmFileError(Exception):
    """An arm file is missing, is not valid JSON, or lacks a required field."""


@dataclass
class CheckResult:
    """The result of one check on one item, such as one location and metric."""

    check: int
    item: str
    passed: bool
    reason: str
    details: list[str] = field(default_factory=list)


@dataclass
class Arm:
    """One arm of the verification run, as its arm file and view manifest describe it."""

    name: str
    view_manifest: Path
    junit: Path
    executed_notebooks: Path
    started_at: datetime
    clone_root: Path
    # The artifact that the arm built, when it built one.
    artifact: str | None = None
    view: str | None = None
    locations: dict[str, Path] | None = None
    # The name of each location's link in the view: the run's psimulate timestamp.
    links: dict[str, str] = field(default_factory=dict)
    manifest_error: str | None = None
    # The metric folders of each location's run and the parquet file names in each, or
    # None when the run has no results folder.
    listings: dict[str, dict[str, set[str]] | None] = field(default_factory=dict)
    # The task ids that psimulate recorded in each location's run metadata folder.
    tasks: dict[str, set[str]] = field(default_factory=dict)


class PathNormaliser:
    """Replace the paths of one arm with placeholders that are the same in every arm.

    Parameters
    ----------
    replacements
        Pairs of a path and its placeholder. Each path is replaced both as given and in
        its resolved form. A relative path is used only in its resolved form, because a
        short relative path such as ``.`` would match ordinary text.
    literals
        Pairs of a text that is not a path, such as a rendered run time, and its
        placeholder. Each text is replaced exactly as given.
    """

    def __init__(
        self,
        replacements: list[tuple[str, str]],
        literals: list[tuple[str, str]] | None = None,
    ) -> None:
        forms: dict[str, str] = {}
        for path, placeholder in replacements:
            if not path:
                continue
            for form in (os.path.normpath(path), os.path.realpath(path)):
                if os.path.isabs(form) and form != os.sep:
                    forms.setdefault(form, placeholder)
        for text, placeholder in literals or []:
            if text:
                forms.setdefault(text, placeholder)
        # A run directory can lie inside another path of the same arm, so the longest
        # path must be replaced first.
        ordered = sorted(forms.items(), key=lambda item: len(item[0]), reverse=True)
        # The lookahead stops a path from matching the start of a longer name, such as
        # the view folder in "view.json". It allows a full stop that ends a sentence.
        self._patterns = [
            (re.compile(re.escape(path) + r"(?![\w-]|\.[\w-])"), placeholder)
            for path, placeholder in ordered
        ]

    def text(self, value: str) -> str:
        """Return ``value`` with every known path replaced by its placeholder."""
        for pattern, placeholder in self._patterns:
            value = pattern.sub(placeholder, value)
        return value

    def value(self, value: Any) -> Any:
        """Return a copy of parsed YAML or JSON with the paths in every string replaced."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {key: self.value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        return value


class _TolerantLoader(yaml.SafeLoader):
    """A safe YAML loader that reads a tagged node as its plain value."""


def _construct_tagged_node(loader: yaml.SafeLoader, tag_suffix: str, node: yaml.Node) -> Any:
    # psimulate writes its YAML files with yaml.dump, which tags any Python object that
    # reaches it. The comparison needs only the values, and must not run constructors.
    if isinstance(node, yaml.ScalarNode):
        return loader.construct_scalar(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_mapping(node, deep=True)


_TolerantLoader.add_multi_constructor("", _construct_tagged_node)


##################
# Loading inputs #
##################


def load_arm(arm_file: Path) -> Arm:
    """Read an arm file, its view manifest and the listing of each run's result files.

    A view manifest that cannot be read is recorded on the arm, so that check 1 can
    report it; it does not raise.

    Parameters
    ----------
    arm_file
        The path of the arm's JSON file.

    Returns
    -------
        The arm.

    Raises
    ------
    ArmFileError
        If the arm file cannot be read, lacks a field, has a ``started_at`` without a
        time zone, or has an ``executed_notebooks`` path that does not end in
        ``tests/model_notebooks/results/executed``.

    Notes
    -----
    A ``view_manifest``, ``junit`` or ``executed_notebooks`` path that is not absolute is
    taken relative to the folder of the arm file.
    """
    try:
        spec = json.loads(Path(arm_file).read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ArmFileError(f"Cannot read arm file {arm_file}: {error}") from None
    required = ("name", "view_manifest", "junit", "executed_notebooks", "started_at")
    if not isinstance(spec, dict):
        raise ArmFileError(f"Arm file {arm_file} must hold a JSON object.")
    missing = [key for key in required if not isinstance(spec.get(key), str)]
    if missing:
        raise ArmFileError(
            f"Arm file {arm_file} lacks the string fields {', '.join(missing)}."
        )
    try:
        started_at = datetime.fromisoformat(spec["started_at"])
    except ValueError:
        raise ArmFileError(
            f"Arm file {arm_file}: started_at {spec['started_at']!r} is not ISO 8601."
        ) from None
    if started_at.tzinfo is None:
        raise ArmFileError(
            f"Arm file {arm_file}: started_at {spec['started_at']!r} has no time zone."
        )
    # Relative to the arm file, and not to the current folder, so that the clone root is
    # an absolute path that the normaliser can replace safely.
    arm_folder = Path(arm_file).absolute().parent
    executed = arm_folder / spec["executed_notebooks"]
    if executed.parts[-len(EXECUTED_NOTEBOOKS_SUFFIX) :] != EXECUTED_NOTEBOOKS_SUFFIX:
        raise ArmFileError(
            f"Arm file {arm_file}: executed_notebooks must end in "
            f"{'/'.join(EXECUTED_NOTEBOOKS_SUFFIX)}, so that the clone root can be "
            f"found; got {executed}."
        )
    arm = Arm(
        name=spec["name"],
        view_manifest=arm_folder / spec["view_manifest"],
        junit=arm_folder / spec["junit"],
        executed_notebooks=executed,
        started_at=started_at,
        clone_root=executed.parents[len(EXECUTED_NOTEBOOKS_SUFFIX) - 1],
    )
    data = spec.get("data")
    if isinstance(data, dict) and isinstance(data.get("artifact"), str):
        arm.artifact = str(arm_folder / data["artifact"])
    _read_manifest(arm)
    if arm.locations is not None:
        arm.listings = {
            location: list_result_files(run_dir)
            for location, run_dir in arm.locations.items()
        }
        arm.tasks = {
            location: list_recorded_tasks(run_dir)
            for location, run_dir in arm.locations.items()
        }
    return arm


def _read_manifest(arm: Arm) -> None:
    try:
        manifest = json.loads(arm.view_manifest.read_text())
    except (OSError, json.JSONDecodeError) as error:
        arm.manifest_error = f"cannot read {arm.view_manifest}: {error}"
        return
    locations = manifest.get("locations") if isinstance(manifest, dict) else None
    if not isinstance(locations, dict) or not all(
        isinstance(path, str) for path in locations.values()
    ):
        arm.manifest_error = f"{arm.view_manifest} has no 'locations' object of paths"
        return
    view = manifest.get("view")
    arm.view = view if isinstance(view, str) else None
    arm.locations = {location: Path(path) for location, path in locations.items()}
    links = manifest.get("links")
    if isinstance(links, dict):
        arm.links = {loc: name for loc, name in links.items() if isinstance(name, str)}


def list_result_files(run_dir: Path) -> dict[str, set[str]] | None:
    """List the parquet files in each metric folder of a psimulate run.

    Parameters
    ----------
    run_dir
        The run directory, which holds ``results/<metric>/<task id>.parquet``.

    Returns
    -------
        A mapping from each metric to the names of its parquet files, or ``None`` when
        the run has no ``results`` folder. The ``logs`` and ``metadata`` folders are
        left out.
    """
    results_dir = run_dir / "results"
    if not results_dir.is_dir():
        return None
    return {
        metric_dir.name: {path.name for path in metric_dir.glob("*.parquet")}
        for metric_dir in sorted(results_dir.iterdir())
        if metric_dir.is_dir() and metric_dir.name not in IGNORED_RESULT_FOLDERS
    }


def list_recorded_tasks(run_dir: Path) -> set[str]:
    """List the task ids that psimulate recorded for a run.

    psimulate writes ``metadata/<task id>.json``, beside ``results/``, for each task before it starts
    the task, and it does not fail the run when a task fails. dagger's collector uses the
    same files to decide whether a run is complete.

    Parameters
    ----------
    run_dir
        The run directory.

    Returns
    -------
        The task ids, which is empty when the run has no metadata folder.
    """
    return {path.stem for path in (run_dir / "metadata").glob("*.json")}


def load_yaml(path: Path) -> Any:
    """Parse a YAML file without running any constructor that its tags name."""
    with open(path) as file:
        return yaml.load(file, Loader=_TolerantLoader)


def build_normaliser(arm: Arm, specifications: dict[str, Any]) -> PathNormaliser:
    """Build the path normaliser for one arm.

    Parameters
    ----------
    arm
        The arm.
    specifications
        The parsed ``model_specification.yaml`` of each location, where it could be read.

    Returns
    -------
        A normaliser that replaces the view folder with ``<VIEW>``, each run directory
        with ``<RUN:location>``, the clone root with ``<CLONE>`` and the arm's own
        artifact with ``<ARTIFACT>``. Each view link,
        ``<view>/<location>/<timestamp>``, becomes ``<VIEW>/<location>/<RUN>``, and the
        run time that ``ValidationContext.metadata`` renders from that timestamp becomes
        ``<RUN_TIME>``: the YAML runner and psimulate stamp runs at different moments,
        so the timestamps differ between arms.
    """
    replacements = [(str(arm.clone_root), "<CLONE>")]
    if arm.artifact:
        replacements.append((arm.artifact, "<ARTIFACT>"))
    literals = []
    if arm.view:
        replacements.append((arm.view, "<VIEW>"))
        for location, link in arm.links.items():
            # The link and the run directory are two names for one folder, and the link
            # resolves to the run directory, so both get the run's placeholder.
            replacements.append((f"{arm.view}/{location}/{link}", f"<RUN:{location}>"))
            try:
                run_time = datetime.strptime(link, "%Y_%m_%d_%H_%M_%S")
            except ValueError:
                continue
            literals.append((run_time.strftime("%b %d %H:%M %Y"), "<RUN_TIME>"))
    for location, run_dir in (arm.locations or {}).items():
        replacements.append((str(run_dir), f"<RUN:{location}>"))
        # psimulate records the directory it wrote the run to. dagger moves the run out
        # of a scratch folder afterwards, so this path differs from the run directory.
        recorded = _nested_get(
            specifications.get(location), "configuration", "output_data", "results_directory"
        )
        if isinstance(recorded, str) and recorded:
            replacements.append((recorded, f"<RUN:{location}>"))
    return PathNormaliser(replacements, literals)


def _nested_get(value: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


##########
# Checks #
##########


def check_locations(arm_a: Arm, arm_b: Arm) -> list[CheckResult]:
    """Check 1: both view manifests can be read and name the same locations."""
    errors = [
        f"{arm.name}: {arm.manifest_error}" for arm in (arm_a, arm_b) if arm.manifest_error
    ]
    if errors:
        return [CheckResult(1, "manifests", False, "; ".join(errors))]
    only_a = sorted(set(arm_a.locations) - set(arm_b.locations))
    only_b = sorted(set(arm_b.locations) - set(arm_a.locations))
    if only_a or only_b:
        return [
            CheckResult(
                1,
                "manifests",
                False,
                f"only in {arm_a.name}: {only_a or 'none'}; only in {arm_b.name}: "
                f"{only_b or 'none'}",
            )
        ]
    if not arm_a.locations:
        return [CheckResult(1, "manifests", False, "neither manifest names a location")]
    return [
        CheckResult(
            1, "manifests", True, f"both arms have {', '.join(sorted(arm_a.locations))}"
        )
    ]


def canonical_frame(path: Path) -> pd.DataFrame:
    """Read a result file into a frame whose column and row order do not matter.

    Parameters
    ----------
    path
        The parquet file.

    Returns
    -------
        The frame with its columns sorted by name, its rows sorted by every column except
        ``value``, and a fresh index. A named index is first made into columns, so that
        its values are compared.
    """
    frame = pd.read_parquet(path)
    if any(name is not None for name in frame.index.names):
        frame = frame.reset_index()
    frame = frame[sorted(frame.columns, key=str)]
    keys = [column for column in frame.columns if column != "value"]
    if keys:
        frame = frame.sort_values(keys, kind="mergesort")
    return frame.reset_index(drop=True)


def check_result_files(
    arm_a: Arm, arm_b: Arm, locations: list[str], rtol: float = 0.0
) -> list[CheckResult]:
    """Check 2: per location and metric, the same task files holding the same data.

    With ``rtol`` above zero, floating-point values may differ by that relative tolerance.
    """
    results = []
    total_compared = 0
    for location in locations:
        listing_a = arm_a.listings[location]
        listing_b = arm_b.listings[location]
        if listing_a is None or listing_b is None:
            missing = [
                arm.name
                for arm, listing in ((arm_a, listing_a), (arm_b, listing_b))
                if listing is None
            ]
            results.append(
                CheckResult(2, location, False, f"no results folder in {', '.join(missing)}")
            )
            continue
        only_a = sorted(set(listing_a) - set(listing_b))
        only_b = sorted(set(listing_b) - set(listing_a))
        if only_a or only_b:
            results.append(
                CheckResult(
                    2,
                    f"{location} metrics",
                    False,
                    f"metric folders only in {arm_a.name}: {only_a or 'none'}; only in "
                    f"{arm_b.name}: {only_b or 'none'}",
                )
            )
        for metric in sorted(set(listing_a) & set(listing_b)):
            result, compared = _compare_metric(arm_a, arm_b, location, metric, rtol)
            total_compared += compared
            results.append(result)
    results.append(
        CheckResult(
            2,
            "total",
            all(result.passed for result in results),
            f"{total_compared} pairs of result files compared",
        )
    )
    return results


def _compare_metric(
    arm_a: Arm, arm_b: Arm, location: str, metric: str, rtol: float = 0.0
) -> tuple[CheckResult, int]:
    files_a = arm_a.listings[location][metric]
    files_b = arm_b.listings[location][metric]
    details = []
    only_a = sorted(files_a - files_b)
    only_b = sorted(files_b - files_a)
    if only_a:
        details.append(f"task files only in {arm_a.name}: {_short_list(only_a)}")
    if only_b:
        details.append(f"task files only in {arm_b.name}: {_short_list(only_b)}")
    common = sorted(files_a & files_b)
    differing = 0
    for file_name in common:
        path_a = arm_a.locations[location] / "results" / metric / file_name
        path_b = arm_b.locations[location] / "results" / metric / file_name
        try:
            pd.testing.assert_frame_equal(
                canonical_frame(path_a),
                canonical_frame(path_b),
                check_exact=rtol == 0,
                rtol=rtol,
                atol=0.0,
            )
        except AssertionError as error:
            differing += 1
            details.append(f"{file_name}: {_one_line(str(error))}")
        except Exception as error:
            differing += 1
            details.append(f"{file_name}: cannot compare: {_one_line(repr(error))}")
    passed = not details
    reason = f"{len(common)} files compared, {differing} differ"
    if only_a or only_b:
        reason += "; the task files are not the same"
    if not files_a and not files_b:
        passed = False
        reason = "no parquet files in either arm"
    return CheckResult(2, f"{location}/{metric}", passed, reason, details), len(common)


def check_freshness(arm_a: Arm, arm_b: Arm) -> list[CheckResult]:
    """Check 3: every result file is newer than its arm's start, and none is missing.

    A result file is expected when the other arm has it, or when a task recorded in the
    run's ``metadata/`` folder should have written it under a metric folder of either
    arm. The second rule finds a task that failed in both arms, because psimulate does
    not fail the run when a task fails.
    """
    results = []
    for arm, other in ((arm_a, arm_b), (arm_b, arm_a)):
        for location, run_dir in sorted(arm.locations.items()):
            item = f"{arm.name} {location}"
            listing = arm.listings[location]
            if listing is None:
                results.append(CheckResult(3, item, False, f"no results folder in {run_dir}"))
                continue
            present = {(metric, name) for metric, names in listing.items() for name in names}
            expected = set(present)
            other_listing = (other.listings or {}).get(location) or {}
            expected |= {
                (metric, name) for metric, names in other_listing.items() for name in names
            }
            metrics = set(listing) | set(other_listing)
            expected |= {
                (metric, f"{task_id}.parquet")
                for metric in metrics
                for task_id in arm.tasks.get(location, set())
            }
            missing = sorted(expected - present)
            stale = []
            for metric, name in sorted(present):
                modified = _modified(run_dir / "results" / metric / name)
                if modified <= arm.started_at:
                    stale.append(f"{metric}/{name} ({modified.isoformat()})")
            details = [f"missing {metric}/{name}" for metric, name in missing]
            details += [f"stale {entry}" for entry in stale]
            if not present and not missing:
                results.append(CheckResult(3, item, False, "no result files"))
                continue
            results.append(
                CheckResult(
                    3,
                    item,
                    not details,
                    f"{len(present)} files, {len(stale)} not newer than "
                    f"{arm.started_at.isoformat()}, {len(missing)} missing",
                    _short_details(details),
                )
            )
    return results


def check_test_freshness(arm_a: Arm, arm_b: Arm) -> list[CheckResult]:
    """Check 3: each arm's JUnit report and executed notebooks are newer than its start.

    The executed notebooks are tracked in git, and a JUnit report is overwritten only
    when pytest runs. Without this check, a results test step that did not run in this
    attempt would leave old files that checks 5 and 6 would accept.
    """
    results = []
    for arm in (arm_a, arm_b):
        details = []
        if not arm.junit.is_file():
            details.append(f"missing {arm.junit}")
        elif _modified(arm.junit) <= arm.started_at:
            details.append(f"stale {arm.junit} ({_modified(arm.junit).isoformat()})")
        notebooks = (
            sorted(arm.executed_notebooks.glob("*.ipynb"))
            if arm.executed_notebooks.is_dir()
            else []
        )
        if not notebooks:
            details.append(f"no executed notebooks in {arm.executed_notebooks}")
        stale = [path for path in notebooks if _modified(path) <= arm.started_at]
        details += [f"stale {path.name} ({_modified(path).isoformat()})" for path in stale]
        results.append(
            CheckResult(
                3,
                f"{arm.name} tests",
                not details,
                f"JUnit report and {len(notebooks)} executed notebooks, {len(stale)} "
                f"notebooks not newer than {arm.started_at.isoformat()}",
                _short_details(details),
            )
        )
    return results


def check_specifications(
    arm_a: Arm,
    arm_b: Arm,
    locations: list[str],
    normalisers: dict[str, PathNormaliser],
) -> list[CheckResult]:
    """Check 4: the run's specification files are equal after path normalisation."""
    results = []
    for location in locations:
        for file_name in SPECIFICATION_FILES:
            item = f"{location}/{file_name}"
            paths = {arm.name: arm.locations[location] / file_name for arm in (arm_a, arm_b)}
            present = {name: path.is_file() for name, path in paths.items()}
            if not any(present.values()):
                if file_name in REQUIRED_SPECIFICATION_FILES:
                    results.append(CheckResult(4, item, False, "missing in both arms"))
                continue
            if not all(present.values()):
                absent = [name for name, exists in present.items() if not exists]
                results.append(CheckResult(4, item, False, f"missing in {absent[0]}"))
                continue
            try:
                parsed = {
                    arm.name: normalisers[arm.name].value(load_yaml(paths[arm.name]))
                    for arm in (arm_a, arm_b)
                }
            except (OSError, yaml.YAMLError) as error:
                results.append(
                    CheckResult(4, item, False, f"cannot parse: {_one_line(str(error))}")
                )
                continue
            if file_name in ORDER_INSENSITIVE_FILES:
                parsed = {name: _sort_scalar_lists(value) for name, value in parsed.items()}
            differences = diff_values(
                parsed[arm_a.name], parsed[arm_b.name], arm_a.name, arm_b.name
            )
            reason = (
                "equal after path normalisation"
                if not differences
                else f"{len(differences)} keys differ"
            )
            results.append(CheckResult(4, item, not differences, reason, differences))
    return results


def _sort_scalar_lists(value: Any) -> Any:
    """Return a copy of parsed YAML in which every list of scalars is sorted."""
    if isinstance(value, dict):
        return {key: _sort_scalar_lists(item) for key, item in value.items()}
    if isinstance(value, list):
        items = [_sort_scalar_lists(item) for item in value]
        if all(not isinstance(item, (dict, list)) for item in items):
            return sorted(items, key=lambda item: (type(item).__name__, str(item)))
        return items
    return value


def diff_values(
    value_a: Any, value_b: Any, name_a: str, name_b: str, key: str = ""
) -> list[str]:
    """List every key at which two parsed YAML values differ.

    Parameters
    ----------
    value_a
        The value from the first arm.
    value_b
        The value from the second arm.
    name_a
        The name of the first arm.
    name_b
        The name of the second arm.
    key
        The dotted key of these values, used as a prefix.

    Returns
    -------
        One line per differing key, with both values.
    """
    label = key or "<root>"
    if isinstance(value_a, dict) and isinstance(value_b, dict):
        differences = []
        for sub_key in sorted(set(value_a) | set(value_b), key=str):
            child = f"{key}.{sub_key}" if key else str(sub_key)
            if sub_key not in value_b:
                differences.append(f"{child}: only in {name_a}")
            elif sub_key not in value_a:
                differences.append(f"{child}: only in {name_b}")
            else:
                differences += diff_values(
                    value_a[sub_key], value_b[sub_key], name_a, name_b, child
                )
        return differences
    if (
        isinstance(value_a, list)
        and isinstance(value_b, list)
        and len(value_a) == len(value_b)
    ):
        differences = []
        for index, (item_a, item_b) in enumerate(zip(value_a, value_b)):
            differences += diff_values(item_a, item_b, name_a, name_b, f"{label}[{index}]")
        return differences
    if value_a == value_b and type(value_a) is type(value_b):
        return []
    return [
        f"{label}: {name_a}={_truncate(repr(value_a))} {name_b}={_truncate(repr(value_b))}"
    ]


def check_junit(
    arm_a: Arm, arm_b: Arm, expected_failures: frozenset[str] = frozenset()
) -> list[CheckResult]:
    """Check 5: five results notebook tests in each arm, with the same ids.

    Every test passes, except each test id in ``expected_failures``, which must fail
    (a ``failure``, not an error or a skip) in each arm. Check 6 then confirms that the
    failure is the same error in the same cell in both arms.
    """
    results = []
    test_ids = {}
    for arm in (arm_a, arm_b):
        try:
            root = ElementTree.parse(arm.junit).getroot()
        except (OSError, ElementTree.ParseError) as error:
            results.append(
                CheckResult(5, arm.name, False, f"cannot read {arm.junit}: {error}")
            )
            continue
        cases = [
            case
            for case in root.iter("testcase")
            if NOTEBOOK_TEST_NAME in case.get("name", "")
        ]
        test_ids[arm.name] = sorted(_test_id(case) for case in cases)
        not_passed = []
        failed_as_expected = []
        for case in cases:
            outcomes = [
                child.tag for child in case if child.tag in ("failure", "error", "skipped")
            ]
            test_id = _test_id(case)
            # An expected failure may be named as pytest prints it, without the class.
            if {test_id, case.get("name")} & expected_failures:
                if outcomes == ["failure"]:
                    failed_as_expected.append(test_id)
                else:
                    not_passed.append(
                        f"{test_id}: expected to fail, got {', '.join(outcomes) or 'a pass'}"
                    )
            elif outcomes:
                not_passed.append(f"{test_id}: {', '.join(outcomes)}")
        names_run = {_test_id(case) for case in cases} | {case.get("name") for case in cases}
        missing_expected = sorted(expected_failures - names_run)
        problems = []
        if len(cases) != EXPECTED_NOTEBOOK_TESTS:
            problems.append(f"{len(cases)} test cases, expected {EXPECTED_NOTEBOOK_TESTS}")
        if not_passed:
            problems.append(f"{len(not_passed)} did not pass as required")
        if missing_expected:
            problems.append(f"expected failures not run: {', '.join(missing_expected)}")
        summary = f"{len(cases)} test cases, all passed"
        if failed_as_expected:
            summary = (
                f"{len(cases)} test cases: {len(cases) - len(failed_as_expected)} passed, "
                f"{len(failed_as_expected)} failed as expected"
            )
        results.append(
            CheckResult(
                5,
                arm.name,
                not problems,
                "; ".join(problems) or summary,
                not_passed
                + [f"{test_id}: failed as expected" for test_id in failed_as_expected],
            )
        )
    if len(test_ids) == 2:
        ids_a, ids_b = test_ids[arm_a.name], test_ids[arm_b.name]
        details = [
            f"only in {arm_a.name}: {test_id}" for test_id in sorted(set(ids_a) - set(ids_b))
        ]
        details += [
            f"only in {arm_b.name}: {test_id}" for test_id in sorted(set(ids_b) - set(ids_a))
        ]
        results.append(
            CheckResult(
                5,
                "test ids",
                not details,
                "the same in both arms" if not details else "the test ids differ",
                details,
            )
        )
    else:
        results.append(
            CheckResult(5, "test ids", False, "not compared: a JUnit report is unreadable")
        )
    return results


def check_notebooks(
    arm_a: Arm, arm_b: Arm, normalisers: dict[str, PathNormaliser]
) -> list[CheckResult]:
    """Check 6: the same executed notebooks, cells, sources and text outputs."""
    names = {}
    for arm in (arm_a, arm_b):
        if not arm.executed_notebooks.is_dir():
            return [
                CheckResult(
                    6, "notebooks", False, f"{arm.executed_notebooks} is not a folder"
                )
            ]
        names[arm.name] = {path.name for path in arm.executed_notebooks.glob("*.ipynb")}
    only_a = sorted(names[arm_a.name] - names[arm_b.name])
    only_b = sorted(names[arm_b.name] - names[arm_a.name])
    common = sorted(names[arm_a.name] & names[arm_b.name])
    results = [
        CheckResult(
            6,
            "notebooks",
            bool(common) and not only_a and not only_b,
            f"{len(common)} notebooks in both arms; only in {arm_a.name}: "
            f"{only_a or 'none'}; only in {arm_b.name}: {only_b or 'none'}",
        )
    ]
    for name in common:
        try:
            cells = {
                arm.name: _notebook_cells(
                    arm.executed_notebooks / name, normalisers[arm.name]
                )
                for arm in (arm_a, arm_b)
            }
        except (OSError, ValueError) as error:
            results.append(
                CheckResult(6, name, False, f"cannot read: {_one_line(str(error))}")
            )
            continue
        cells_a, cells_b = cells[arm_a.name], cells[arm_b.name]
        if len(cells_a) != len(cells_b):
            results.append(
                CheckResult(
                    6,
                    name,
                    False,
                    f"{len(cells_a)} cells in {arm_a.name}, {len(cells_b)} in {arm_b.name}",
                )
            )
            continue
        details = []
        for index, (cell_a, cell_b) in enumerate(zip(cells_a, cells_b)):
            for part, text_a, text_b in (
                ("source", cell_a[0], cell_b[0]),
                ("outputs", cell_a[1], cell_b[1]),
            ):
                if text_a != text_b:
                    details.append(
                        f"cell index {index} {part}: "
                        + _first_difference(text_a, text_b, arm_a.name, arm_b.name)
                    )
        reason = (
            f"{len(cells_a)} cells, all equal"
            if not details
            else f"{len(cells_a)} cells, {len(details)} differences"
        )
        results.append(CheckResult(6, name, not details, reason, details))
    return results


def _notebook_cells(path: Path, normaliser: PathNormaliser) -> list[tuple[str, str]]:
    notebook = json.loads(path.read_text())
    cells = []
    for cell in notebook.get("cells", []):
        # The parameters cell that papermill injects holds only the arm's view folder,
        # and papermill wraps a long path over several lines, so its source is not
        # compared. Its place is kept so that the other cells stay aligned.
        if INJECTED_PARAMETERS_TAG in cell.get("metadata", {}).get("tags", []):
            source = "<INJECTED PARAMETERS>"
        else:
            source = normaliser.text(_join(cell.get("source", "")))
        outputs = []
        for output in cell.get("outputs", []):
            kind = output.get("output_type")
            if kind == "stream":
                text = _stable_output(normaliser.text(_join(output.get("text", ""))))
                text = GBD_WORKER_STDERR.sub("", text)
                # A stream that held only a removed record is left out with it.
                if text.strip():
                    outputs.append(f"[{output.get('name')}]\n{text}")
            elif kind in ("execute_result", "display_data"):
                text = output.get("data", {}).get("text/plain")
                if text is not None:
                    outputs.append(f"[text/plain]\n{_join(text)}")
            elif kind == "error":
                # An expected failure must fail in the same cell with the same error in
                # both arms. The traceback is left out: it holds paths and colour codes.
                outputs.append(f"[error]\n{output.get('ename')}: {output.get('evalue')}")
        cells.append((source, _stable_output(normaliser.text("\n".join(outputs)))))
    return cells


def _stable_output(text: str) -> str:
    # The results notebooks print loguru lines with the wall-clock time, and reprs of
    # objects with their memory address. Both change on every execution. The colour
    # codes are removed only so that the report shows readable lines.
    text = ANSI_ESCAPE.sub("", text)
    text = LOG_TIMESTAMP.sub("<TIME>", text)
    text = KERNEL_PID.sub("ipykernel_<PID>", text)
    return MEMORY_ADDRESS.sub(" at <ADDR>", text)


##########
# Report #
##########


def render_report(
    arm_a: Arm, arm_b: Arm, results: list[CheckResult], strict: bool, exit_status: int
) -> str:
    """Render the check results as a markdown report."""
    mode = "strict" if strict else "not strict (checks 2, 4 and 6 report only)"
    lines = [
        f"# Verification arm comparison: {arm_a.name} against {arm_b.name}",
        "",
        f"Mode: {mode}. Result: {'PASS' if exit_status == 0 else 'FAIL'} "
        f"(exit status {exit_status}).",
        "",
    ]
    for check, title in CHECK_TITLES.items():
        lines += [f"## {check}. {title}", ""]
        check_results = [result for result in results if result.check == check]
        if not check_results:
            lines += ["Not run, because the view manifests could not be compared.", ""]
            continue
        for result in check_results:
            status = "PASS" if result.passed else "FAIL"
            lines.append(f"- {status} `{result.item}`: {result.reason}")
            if result.details:
                lines += ["", "  ```text"]
                lines += [f"  {detail}" for detail in result.details]
                lines += ["  ```", ""]
        if lines[-1]:
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def exit_status_for(results: list[CheckResult], strict: bool) -> int:
    """Return 1 when a failed check should fail the run, and 0 otherwise."""
    failed = {result.check for result in results if not result.passed}
    if not strict:
        failed &= GATING_CHECKS
    return 1 if failed else 0


###########
# Helpers #
###########


def _test_id(case: ElementTree.Element) -> str:
    return f"{case.get('classname', '')}::{case.get('name')}"


def _join(text: str | list[str]) -> str:
    return text if isinstance(text, str) else "".join(text)


def _one_line(text: str) -> str:
    return _truncate(" ".join(text.split()), 400)


def _truncate(text: str, limit: int = MAX_VALUE_LENGTH) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _modified(path: Path) -> datetime:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)


def _short_details(details: list[str]) -> list[str]:
    if len(details) <= MAX_LISTED_FILES:
        return details
    return details[:MAX_LISTED_FILES] + [f"and {len(details) - MAX_LISTED_FILES} more"]


def _short_list(items: list[str]) -> str:
    shown = ", ".join(items[:MAX_LISTED_FILES])
    if len(items) > MAX_LISTED_FILES:
        shown += f" and {len(items) - MAX_LISTED_FILES} more"
    return shown


def _first_difference(text_a: str, text_b: str, name_a: str, name_b: str) -> str:
    lines_a, lines_b = text_a.splitlines(), text_b.splitlines()
    for index in range(max(len(lines_a), len(lines_b))):
        line_a = lines_a[index] if index < len(lines_a) else "<no line>"
        line_b = lines_b[index] if index < len(lines_b) else "<no line>"
        if line_a != line_b:
            return (
                f"line {index + 1}: {name_a}={_truncate(repr(line_a))} "
                f"{name_b}={_truncate(repr(line_b))}"
            )
    return "the texts differ only in line endings"


########
# Main #
########


def compare(
    arm_a: Arm,
    arm_b: Arm,
    expected_failures: frozenset[str] = frozenset(),
    rtol: float = 0.0,
) -> list[CheckResult]:
    """Run every check on two loaded arms.

    Parameters
    ----------
    arm_a
        The first arm.
    arm_b
        The second arm.
    expected_failures
        Test ids, such as ``test_results_notebook[neonatal]``, that must fail in both
        arms for check 5 to pass.
    rtol
        The relative tolerance for floating-point values in result files. Zero compares
        them exactly.

    Returns
    -------
        The results of all checks, in check order.
    """
    results = check_locations(arm_a, arm_b)
    manifests_read = arm_a.locations is not None and arm_b.locations is not None
    if manifests_read:
        locations = sorted(set(arm_a.locations) & set(arm_b.locations))
        results += check_result_files(arm_a, arm_b, locations, rtol)
        results += check_freshness(arm_a, arm_b)
        specifications = {
            arm.name: {
                location: _read_specification(arm.locations[location])
                for location in arm.locations
            }
            for arm in (arm_a, arm_b)
        }
        normalisers = {
            arm.name: build_normaliser(arm, specifications[arm.name])
            for arm in (arm_a, arm_b)
        }
        results += check_specifications(arm_a, arm_b, locations, normalisers)
    else:
        # Without the run directories, only the clone root can be normalised.
        normalisers = {arm.name: build_normaliser(arm, {}) for arm in (arm_a, arm_b)}
    results += check_test_freshness(arm_a, arm_b)
    results += check_junit(arm_a, arm_b, expected_failures)
    results += check_notebooks(arm_a, arm_b, normalisers)
    return sorted(results, key=lambda result: result.check)


def _read_specification(run_dir: Path) -> Any:
    try:
        return load_yaml(run_dir / "model_specification.yaml")
    except (OSError, yaml.YAMLError):
        # Check 4 reports the unreadable file; here it only means that no recorded run
        # directory can be added to the normaliser.
        return None


def main(argv: list[str] | None = None) -> int:
    """Compare two arms and print the report.

    Parameters
    ----------
    argv
        The command-line arguments, without the program name. Defaults to
        ``sys.argv[1:]``.

    Returns
    -------
        The exit status.
    """
    parser = argparse.ArgumentParser(
        description="Compare two arms of the MIC-7876 verification run."
    )
    parser.add_argument("arm_a", type=Path, help="The first arm's JSON file.")
    parser.add_argument("arm_b", type=Path, help="The second arm's JSON file.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on any difference, not only on a missing, stale or failed run.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=0.0,
        help=(
            "The relative tolerance for floating-point values in result files. The "
            "default, 0, compares them exactly."
        ),
    )
    parser.add_argument("--report", type=Path, help="Also write the report to this file.")
    parser.add_argument(
        "--expected-failure",
        action="append",
        default=[],
        metavar="TEST_ID",
        help=(
            "A test id, such as 'test_results_notebook[neonatal]', that must fail in both "
            "arms. Repeat for more than one."
        ),
    )
    args = parser.parse_args(argv)

    try:
        arm_a = load_arm(args.arm_a)
        arm_b = load_arm(args.arm_b)
    except ArmFileError as error:
        print(f"compare_arms: {error}", file=sys.stderr)
        return 2
    if arm_a.name == arm_b.name:
        print(f"compare_arms: both arms are named {arm_a.name!r}.", file=sys.stderr)
        return 2

    results = compare(arm_a, arm_b, frozenset(args.expected_failure), args.rtol)
    exit_status = exit_status_for(results, args.strict)
    report = render_report(arm_a, arm_b, results, args.strict, exit_status)
    if args.rtol:
        report = report.replace(
            "\n\n## 1.",
            f"\n\nFloating-point result values may differ by a relative tolerance of "
            f"{args.rtol:g}.\n\n## 1.",
            1,
        )
    print(report, end="")
    if args.report is not None:
        args.report.write_text(report)
    return exit_status


if __name__ == "__main__":
    sys.exit(main())
