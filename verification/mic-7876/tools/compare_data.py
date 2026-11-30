"""
==========================
Generated data comparison
==========================

Compare the generated data of two arms of the MIC-7876 Option 4 slice: the files that
the data steps write, and the artifact that is built from them. ``compare_arms.py``
compares the simulations and the tests of the same arms.

This script reads the ``data`` object of each arm's JSON file, which names the files::

    {
        "name": "s1",
        "started_at": "2026-12-01T09:00:00-08:00",
        "data": {
            "stillbirth_rrs": "<path>.csv",
            "caps": "<path>.csv",
            "paf": "<path>.parquet",
            "paf_preterm": "<path>.parquet",
            "preterm_prevalence": "<path>.parquet",
            "artifact": "<path>.hdf"
        }
    }

Run it in an environment that has vivarium, such as the branch's ``.venv``::

    python compare_data.py ARM_A.json ARM_B.json [--strict] [--reference REFERENCE.hdf]
        [--report REPORT.md]

The report has one section per check:

1. Generated files: both arms name the same files. Each file exists, is newer than its
   arm's ``started_at``, and holds the same table in both arms after the columns and
   the rows are sorted.
2. Artifact: each arm's artifact exists and is newer than ``started_at``. Both artifacts
   have the same keys, and each key holds the same value. A table is compared after its
   index and its columns are sorted, never by the bytes of the file.
3. Reference, only with ``--reference``: each arm's artifact against the reference
   artifact, key by key. This check is a sanity reference. It never fails the run.

A missing or stale file gives exit status 1. A difference in content gives exit status 1
only with ``--strict``. A malformed arm file gives exit status 2.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from vivarium.artifact import Artifact

ARTIFACT = "artifact"
# The loader orders these categories by sorting relative risks, so categories with equal
# risks can change places. The accepted criteria allow a difference in order alone.
ORDER_MAY_DIFFER = frozenset(
    {"risk_factor.low_birth_weight_and_short_gestation.sex_specific_ordered_categories"}
)
MAX_LISTED = 20
MAX_TEXT = 300

PASS, DIFFERENT, BROKEN = "PASS", "DIFFERENT", "FAIL"


class ArmFileError(Exception):
    """An arm file is missing, is not valid JSON, or lacks a required field."""


def load_arm(arm_file: Path) -> dict[str, Any]:
    """Read the name, the start time and the data paths from an arm file.

    A relative data path is taken relative to the folder of the arm file.
    """
    try:
        spec = json.loads(arm_file.read_text())
        started_at = datetime.fromisoformat(spec["started_at"])
        data = {
            name: arm_file.absolute().parent / path for name, path in spec["data"].items()
        }
        name = str(spec["name"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ArmFileError(
            f"Cannot read arm file {arm_file}: {type(error).__name__}: {error}"
        ) from None
    if started_at.tzinfo is None:
        raise ArmFileError(f"Arm file {arm_file}: started_at has no time zone.")
    if ARTIFACT not in data:
        raise ArmFileError(f"Arm file {arm_file}: data names no artifact.")
    return {"name": name, "started_at": started_at, "data": data}


def stale_or_missing(path: Path, started_at: datetime) -> str | None:
    """Return why ``path`` cannot be this run's file, or ``None`` when it can."""
    if not path.is_file():
        return f"missing {path}"
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    if modified <= started_at:
        return f"stale {path} ({modified.isoformat()}, run started {started_at.isoformat()})"
    return None


def read_table(path: Path) -> pd.DataFrame:
    """Read a generated CSV or parquet file as a table whose row order does not matter."""
    frame = pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
    frame = frame[sorted(frame.columns, key=str)]
    return frame.sort_values(list(frame.columns), kind="mergesort").reset_index(drop=True)


def difference(value_a: Any, value_b: Any, order_may_differ: bool = False) -> str | None:
    """Describe how two values differ, or return ``None`` when they are equal.

    Tables are compared exactly, after the index and the columns are sorted.
    """
    tables = (pd.DataFrame, pd.Series)
    if isinstance(value_a, tables) and isinstance(value_b, tables):
        frame_a, frame_b = _sorted_frame(value_a), _sorted_frame(value_b)
        try:
            pd.testing.assert_frame_equal(frame_a, frame_b, check_exact=True)
        except AssertionError as error:
            return _numeric_summary(frame_a, frame_b) or _short(" ".join(str(error).split()))
        return None
    if type(value_a) is type(value_b) and value_a == value_b:
        return None
    if order_may_differ and _without_order(value_a) == _without_order(value_b):
        return None
    return f"{_short(repr(value_a), 120)} against {_short(repr(value_b), 120)}"


def _sorted_frame(value: pd.DataFrame | pd.Series) -> pd.DataFrame:
    frame = value.to_frame() if isinstance(value, pd.Series) else value
    return frame.sort_index().sort_index(axis="columns")


def _numeric_summary(frame_a: pd.DataFrame, frame_b: pd.DataFrame) -> str | None:
    """Count the differing numbers of two tables whose labels and other columns are equal."""
    if not (frame_a.index.equals(frame_b.index) and frame_a.columns.equals(frame_b.columns)):
        return None
    numeric_a, numeric_b = frame_a.select_dtypes("number"), frame_b.select_dtypes("number")
    other = frame_a.columns.difference(numeric_a.columns)
    if (
        numeric_a.empty
        or not numeric_a.columns.equals(numeric_b.columns)
        or not frame_a[other].equals(frame_b[other])
    ):
        return None
    absolute = (numeric_a - numeric_b).abs()
    differing = int(((absolute > 0) | (numeric_a.isna() != numeric_b.isna())).sum().sum())
    relative = (absolute / numeric_b.abs()).where(absolute > 0)
    return (
        f"{differing} of {numeric_a.size} values differ; largest absolute difference "
        f"{absolute.max().max():.3g}, largest relative difference {relative.max().max():.3g}"
    )


def _without_order(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_order(item) for key, item in value.items()}
    if isinstance(value, list):
        return sorted(value, key=str)
    return value


def _short(text: str, limit: int = MAX_TEXT) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


##########
# Checks #
##########


def check_files(arm_a: dict, arm_b: dict) -> list[tuple[str, str, str]]:
    """Check 1: the generated files of both arms exist, are fresh and are equal."""
    results = []
    names_a = set(arm_a["data"]) - {ARTIFACT}
    names_b = set(arm_b["data"]) - {ARTIFACT}
    for name in sorted(names_a ^ names_b):
        only = arm_a["name"] if name in names_a else arm_b["name"]
        results.append((name, BROKEN, f"named only in {only}"))
    for name in sorted(names_a & names_b):
        problems = [
            problem
            for arm in (arm_a, arm_b)
            if (problem := stale_or_missing(arm["data"][name], arm["started_at"]))
        ]
        if problems:
            results.append((name, BROKEN, "; ".join(problems)))
            continue
        table_a, table_b = read_table(arm_a["data"][name]), read_table(arm_b["data"][name])
        found = difference(table_a, table_b)
        shape = f"{table_a.shape[0]} rows, {table_a.shape[1]} columns"
        results.append(
            (name, DIFFERENT, found) if found else (name, PASS, f"equal ({shape})")
        )
    return results


def check_artifacts(
    path_a: Path, path_b: Path, name_a: str, name_b: str
) -> list[tuple[str, str, str]]:
    """Compare two artifacts key by key. Both files must exist."""
    artifact_a, artifact_b = Artifact(str(path_a)), Artifact(str(path_b))
    keys_a = [str(key) for key in artifact_a.keys]
    keys_b = [str(key) for key in artifact_b.keys]
    results = []
    only_a = sorted(set(keys_a) - set(keys_b))
    only_b = sorted(set(keys_b) - set(keys_a))
    if only_a or only_b:
        results.append(
            (
                "keys",
                DIFFERENT,
                f"only in {name_a}: {_listed(only_a)}; only in {name_b}: {_listed(only_b)}",
            )
        )
    common = [key for key in keys_a if key in set(keys_b)]
    differing = 0
    for key in common:
        # metadata.keyspace is the list of keys, which the line above reports.
        if key == "metadata.keyspace":
            continue
        try:
            found = difference(
                artifact_a.load(key), artifact_b.load(key), key in ORDER_MAY_DIFFER
            )
        except Exception as error:
            found = f"cannot compare: {_short(repr(error))}"
        artifact_a.clear_cache()
        artifact_b.clear_cache()
        if found:
            differing += 1
            results.append((key, DIFFERENT, found))
    results.append(
        (
            "total",
            DIFFERENT if differing or only_a or only_b else PASS,
            f"{len(common)} keys in both artifacts, {differing} differ",
        )
    )
    return results


def _listed(items: list[str]) -> str:
    if not items:
        return "none"
    shown = ", ".join(items[:MAX_LISTED])
    return shown + (f" and {len(items) - MAX_LISTED} more" if len(items) > MAX_LISTED else "")


def check_arm_artifacts(arm_a: dict, arm_b: dict) -> list[tuple[str, str, str]]:
    """Check 2: both arms' artifacts exist, are fresh and hold the same keys and values."""
    problems = [
        problem
        for arm in (arm_a, arm_b)
        if (problem := stale_or_missing(arm["data"][ARTIFACT], arm["started_at"]))
    ]
    if problems:
        return [("artifact", BROKEN, "; ".join(problems))]
    return check_artifacts(
        arm_a["data"][ARTIFACT], arm_b["data"][ARTIFACT], arm_a["name"], arm_b["name"]
    )


def check_reference(arm: dict, reference: Path) -> list[tuple[str, str, str]]:
    """Check 3: one arm's artifact against the reference artifact."""
    for path in (arm["data"][ARTIFACT], reference):
        if not path.is_file():
            return [("artifact", BROKEN, f"missing {path}")]
    return check_artifacts(arm["data"][ARTIFACT], reference, arm["name"], "reference")


##########
# Report #
##########


def render_report(title: str, sections: dict[str, list[tuple[str, str, str]]]) -> str:
    """Render the results of every section as a markdown report."""
    lines = [f"# {title}", ""]
    for section, results in sections.items():
        lines += [f"## {section}", ""]
        lines += [f"- {status} `{item}`: {reason}" for item, status, reason in results]
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Compare the generated data of two arms and print the report."""
    parser = argparse.ArgumentParser(
        description="Compare the generated data of two arms of the MIC-7876 slice."
    )
    parser.add_argument("arm_a", type=Path, help="The first arm's JSON file.")
    parser.add_argument("arm_b", type=Path, help="The second arm's JSON file.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on any difference in content, not only on a missing or stale file.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        help="An artifact to compare each arm's artifact with. It never fails the run.",
    )
    parser.add_argument("--report", type=Path, help="Also write the report to this file.")
    args = parser.parse_args(argv)

    try:
        arm_a, arm_b = load_arm(args.arm_a), load_arm(args.arm_b)
    except ArmFileError as error:
        print(f"compare_data: {error}", file=sys.stderr)
        return 2

    gating = {
        "1. Generated files": check_files(arm_a, arm_b),
        "2. Artifact": check_arm_artifacts(arm_a, arm_b),
    }
    failing = {BROKEN, DIFFERENT} if args.strict else {BROKEN}
    exit_status = int(
        any(status in failing for results in gating.values() for _, status, _ in results)
    )
    sections = dict(gating)
    if args.reference is not None:
        for arm in (arm_a, arm_b):
            sections[
                f"3. Reference: {arm['name']} against {args.reference}"
            ] = check_reference(arm, args.reference)

    mode = "strict" if args.strict else "not strict (differences in content report only)"
    report = render_report(
        f"Generated data comparison: {arm_a['name']} against {arm_b['name']}\n\n"
        f"Mode: {mode}. Result: {'PASS' if exit_status == 0 else 'FAIL'} "
        f"(exit status {exit_status}).",
        sections,
    )
    print(report, end="")
    if args.report is not None:
        args.report.write_text(report)
    return exit_status


if __name__ == "__main__":
    sys.exit(main())
