import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

import compare_arms

LOCATIONS = ("ethiopia", "pakistan")
TASK_IDS = ("0a1b2c3d4e5f6a7b", "8c9d0e1f2a3b4c5d")
NOTEBOOKS = (
    "facility_choice",
    "hemoglobin",
    "maternal",
    "neonatal",
    "neonatal_checks_validation_context",
)


def _run_dir(root: Path, arm: str, location: str) -> Path:
    return root / "arms" / arm / "out" / location / f"{arm}_run"


def _result_file(root: Path, arm: str, location: str, task_id: str) -> Path:
    return _run_dir(root, arm, location) / "results" / "deaths" / f"{task_id}.parquet"


def _write_arm(root: Path, arm: str, started_at: datetime) -> Path:
    """Write a small synthetic arm whose paths all differ from the other arm's."""
    arm_root = root / "arms" / arm
    clone = root / "clones" / arm
    view = arm_root / "view"
    executed = clone / "tests" / "model_notebooks" / "results" / "executed"
    executed.mkdir(parents=True)
    view.mkdir(parents=True)

    locations = {}
    for location in LOCATIONS:
        run_dir = _run_dir(root, arm, location)
        for task_id in TASK_IDS:
            frame = pd.DataFrame(
                {"sex": ["Female", "Male"], "input_draw": [115, 115], "value": [1.0, 2.0]}
            )
            if arm == "d":
                # The comparison must not depend on row or column order.
                frame = frame.iloc[::-1][["value", "sex", "input_draw"]]
            path = _result_file(root, arm, location, task_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(path)
            metadata = run_dir / "metadata" / f"{task_id}.json"
            metadata.parent.mkdir(exist_ok=True)
            metadata.write_text("{}")
        # dagger moves the run out of the folder psimulate wrote it to, so the recorded
        # results directory differs from the run directory in arm d.
        recorded = (
            f"{run_dir}.psimulate/{location}/2026_12_01" if arm == "d" else str(run_dir)
        )
        specification = {
            "configuration": {
                # The Ethiopia artifact is the arm's own, so its path differs.
                "input_data": {
                    "artifact_path": f"{arm_root}/artifact/ethiopia.hdf"
                    if location == "ethiopia"
                    else f"/frozen/{location}.hdf"
                },
                "output_data": {"results_directory": recorded},
            }
        }
        (run_dir / "model_specification.yaml").write_text(yaml.dump(specification))
        # psimulate writes the keyspace's values in a varying order.
        scenarios = ["baseline", "mms_total_scaleup"]
        keyspace = {"intervention.scenario": scenarios if arm == "s1" else scenarios[::-1]}
        (run_dir / "keyspace.yaml").write_text(yaml.dump(keyspace))
        locations[location] = str(run_dir)

    # The view links carry each run's psimulate timestamp, which differs between arms.
    link = "2026_12_01_09_00_00" if arm == "s1" else "2026_12_01_10_00_00"
    run_time = "Dec 01 09:00 2026" if arm == "s1" else "Dec 01 10:00 2026"
    manifest = arm_root / "view.json"
    manifest.write_text(
        json.dumps(
            {
                "links": {location: link for location in LOCATIONS},
                "locations": locations,
                "view": str(view),
            }
        )
    )

    cases = "".join(
        '<testcase classname="tests.model_notebooks.test_notebooks" '
        f'name="test_results_notebook[{notebook}]" time="1.0"/>'
        for notebook in NOTEBOOKS
    )
    junit = arm_root / "pytest.xml"
    junit.write_text(f"<testsuites><testsuite name='pytest'>{cases}</testsuite></testsuites>")

    # A log timestamp and a memory address change on every execution, so they differ
    # between the arms and must be normalised.
    # So do the kernel's process id, and papermill's wrapping of a long injected path.
    hour, address, pid = (
        (9, "7f589e262e50", 3233136) if arm == "s1" else (10, "7f275eff4f50", 3240671)
    )
    log_line = (
        f"\x1b[32m2026-12-01 {hour:02d}:50:18.602 -08:00\x1b[0m | WARNING  | "
        "module:function:12 - a warning\n"
        f"2026-12-01 {hour:02d}:50:19.110 | INFO     | module:function:13 - no offset\n"
        f"/tmp/ipykernel_{pid}/787536771.py:3: SettingWithCopyWarning: \n"
    )
    # A GBD worker's error at exit is logged in some executions only.
    worker_stderr = (
        f"2026-12-01 {hour:02d}:50:20.000 | DEBUG    | "
        "vivarium_gbd_access._remote.dispatch:dispatch:164 - GBD worker stderr:\n"
        "Exception ignored in: <finalize object at 0x7f0000000000; dead>\n"
        "AttributeError: 'NoneType' object has no attribute 'Empty'\n"
    )
    extra_streams = (
        [{"output_type": "stream", "name": "stderr", "text": [worker_stderr]}]
        if arm == "s1"
        else []
    )
    injected = (
        [f'results_base_dir = "{view}"\n']
        if arm == "s1"
        else ["results_base_dir = (\n", f'    "{view}"\n', ")\n"]
    )
    for notebook in NOTEBOOKS:
        cells = [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {"tags": ["injected-parameters"]},
                "source": injected,
                "outputs": [],
            },
            {
                "cell_type": "code",
                "execution_count": 2,
                "metadata": {},
                "source": ["print(paths)\n"],
                "outputs": [
                    {
                        "output_type": "stream",
                        "name": "stdout",
                        "text": [
                            f"{view}/ethiopia/{link}/results\n",
                            f"Run Time  {run_time}\n",
                            f"{clone}/src\n",
                            f"Reading from {view}.\n",
                        ],
                    },
                    {"output_type": "stream", "name": "stderr", "text": [log_line]},
                    *extra_streams,
                    {
                        "output_type": "execute_result",
                        "execution_count": 2,
                        "metadata": {},
                        "data": {"text/plain": f"<Legend at 0x{address}>"},
                    },
                ],
            },
        ]
        content = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
        (executed / f"{notebook}.ipynb").write_text(json.dumps(content))

    arm_file = arm_root / "arm.json"
    arm_file.write_text(
        json.dumps(
            {
                "name": arm,
                "view_manifest": str(manifest),
                "junit": str(junit),
                "executed_notebooks": str(executed),
                "started_at": started_at.isoformat(),
                "data": {"artifact": f"{arm_root}/artifact/ethiopia.hdf"},
            }
        )
    )
    return arm_file


@pytest.fixture
def arms(tmp_path: Path) -> tuple[Path, list[str]]:
    started_at = datetime.now(timezone.utc) - timedelta(hours=1)
    arm_files = [str(_write_arm(tmp_path, arm, started_at)) for arm in ("s1", "d")]
    return tmp_path, arm_files


def test_identical_arms_pass(arms: tuple[Path, list[str]]) -> None:
    root, arm_files = arms
    report = root / "report.md"
    assert compare_arms.main([*arm_files, "--strict", "--report", str(report)]) == 0
    assert "FAIL" not in report.read_text()


def test_expected_failure_must_fail_in_both_arms(arms: tuple[Path, list[str]]) -> None:
    root, arm_files = arms
    expected = ["--strict", "--expected-failure", "test_results_notebook[neonatal]"]
    passing = 'name="test_results_notebook[neonatal]" time="1.0"/>'
    failing = (
        'name="test_results_notebook[neonatal]" time="1.0"><failure message="x"/></testcase>'
    )
    # A test named as an expected failure that passes is not accepted.
    assert compare_arms.main([*arm_files, *expected]) == 1
    for arm in ("s1", "d"):
        junit = root / "arms" / arm / "pytest.xml"
        junit.write_text(junit.read_text().replace(passing, failing))
    assert compare_arms.main([*arm_files, *expected]) == 0
    # Without the option, the same failures fail the comparison.
    assert compare_arms.main([*arm_files, "--strict"]) == 1


def test_perturbed_value_fails_under_strict(arms: tuple[Path, list[str]]) -> None:
    root, arm_files = arms
    path = _result_file(root, "d", "ethiopia", TASK_IDS[0])
    frame = pd.read_parquet(path)
    frame["value"] += 1e-12
    frame.to_parquet(path)
    assert compare_arms.main([*arm_files, "--strict"]) == 1
    # A tolerance accepts a difference within it, and no larger one.
    assert compare_arms.main([*arm_files, "--strict", "--rtol", "1e-11"]) == 0
    assert compare_arms.main([*arm_files, "--strict", "--rtol", "1e-13"]) == 1
    # Without --strict, a difference in content is reported but does not fail the run.
    assert compare_arms.main(arm_files) == 0


def test_missing_task_file_fails(arms: tuple[Path, list[str]]) -> None:
    root, arm_files = arms
    # The file is missing in both arms, so only the task recorded in metadata/ shows it.
    for arm in ("s1", "d"):
        _result_file(root, arm, "pakistan", TASK_IDS[1]).unlink()
    assert compare_arms.main(arm_files) == 1


def test_stale_result_file_fails(arms: tuple[Path, list[str]]) -> None:
    root, arm_files = arms
    stale = (datetime.now(timezone.utc) - timedelta(hours=2)).timestamp()
    os.utime(_result_file(root, "s1", "ethiopia", TASK_IDS[0]), (stale, stale))
    notebook = root / "clones" / "d" / "tests" / "model_notebooks" / "results" / "executed"
    os.utime(notebook / f"{NOTEBOOKS[0]}.ipynb", (stale, stale))
    report = root / "report.md"
    assert compare_arms.main([*arm_files, "--report", str(report)]) == 1
    assert "- FAIL `s1 ethiopia`" in report.read_text()
    assert "- FAIL `d tests`" in report.read_text()
