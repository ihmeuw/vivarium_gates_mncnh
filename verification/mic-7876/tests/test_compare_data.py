import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import compare_data
import pandas as pd
import pytest
from vivarium.artifact import Artifact

PAF_KEY = "risk_factor.low_birth_weight_and_short_gestation.population_attributable_fraction"
ORDER_KEY = "risk_factor.low_birth_weight_and_short_gestation.sex_specific_ordered_categories"
STARTED_AT = datetime.now(timezone.utc) - timedelta(hours=1)


def _write_arm(root: Path, arm: str) -> Path:
    """Write a small synthetic arm: two generated files, an artifact and the arm file."""
    folder = root / arm
    folder.mkdir()
    caps = pd.DataFrame({"sex": ["Female", "Male"], "draw_0": [1.5, 2.5]})
    paf = pd.DataFrame({"child_sex": ["Female", "Male"], "value": [0.25, 0.5]})
    table = pd.DataFrame(
        {"draw_0": [0.25, 0.5]}, index=pd.Index(["Female", "Male"], name="sex")
    )
    categories = {"Male": ["cat1", "cat2"]}
    if arm == "d":
        # The comparison must not depend on row order, or on the order of tied categories.
        caps, paf, table = caps.iloc[::-1], paf.iloc[::-1], table.iloc[::-1]
        categories = {"Male": ["cat2", "cat1"]}
    caps.to_csv(folder / "caps.csv", index=False)
    paf.to_parquet(folder / "paf.parquet")
    artifact = Artifact(str(folder / "ethiopia.hdf"))
    artifact.write(PAF_KEY, table)
    artifact.write(ORDER_KEY, categories)
    artifact.write("population.location", "Ethiopia")
    arm_file = folder / "arm.json"
    arm_file.write_text(
        json.dumps(
            {
                "name": arm,
                "started_at": STARTED_AT.isoformat(),
                "data": {
                    "caps": "caps.csv",
                    "paf": "paf.parquet",
                    "artifact": "ethiopia.hdf",
                },
            }
        )
    )
    return arm_file


@pytest.fixture
def arms(tmp_path: Path) -> tuple[Path, Path]:
    """Two arms that hold the same data in different orders."""
    return _write_arm(tmp_path, "s1"), _write_arm(tmp_path, "d")


def _run(arms: tuple[Path, Path], *options: str) -> tuple[int, str]:
    report = arms[0].parent.parent / "report.md"
    status = compare_data.main(
        [str(arms[0]), str(arms[1]), "--report", str(report), *options]
    )
    return status, report.read_text()


def test_equal_arms_pass_strict(arms: tuple[Path, Path]) -> None:
    status, report = _run(
        arms, "--strict", "--reference", str(arms[0].parent / "ethiopia.hdf")
    )
    assert status == 0
    assert "DIFFERENT" not in report and "FAIL `" not in report
    assert "3. Reference: d against" in report


def test_content_difference_fails_only_when_strict(arms: tuple[Path, Path]) -> None:
    folder = arms[1].parent
    pd.DataFrame({"sex": ["Female", "Male"], "draw_0": [1.5, 2.75]}).to_csv(
        folder / "caps.csv", index=False
    )
    artifact = Artifact(str(folder / "ethiopia.hdf"))
    artifact.replace(
        PAF_KEY,
        pd.DataFrame(
            {"draw_0": [0.25, 0.75]}, index=pd.Index(["Female", "Male"], name="sex")
        ),
    )
    artifact.write("population.extra", 1.0)

    status, report = _run(arms)
    assert status == 0
    assert (
        "DIFFERENT `caps`: 1 of 2 values differ; largest absolute difference 0.25" in report
    )
    assert f"DIFFERENT `{PAF_KEY}`: 1 of 2 values differ" in report
    assert "only in d: population.extra" in report
    assert _run(arms, "--strict")[0] == 1


def test_stale_or_missing_file_fails(arms: tuple[Path, Path]) -> None:
    old = (STARTED_AT - timedelta(hours=1)).timestamp()
    os.utime(arms[0].parent / "paf.parquet", (old, old))
    (arms[1].parent / "ethiopia.hdf").unlink()

    status, report = _run(arms)
    assert status == 1
    assert "FAIL `paf`: stale" in report
    assert "FAIL `artifact`: missing" in report


def test_reference_difference_never_fails(arms: tuple[Path, Path], tmp_path: Path) -> None:
    reference = tmp_path / "reference.hdf"
    Artifact(str(reference)).write("population.location", "Pakistan")

    status, report = _run(arms, "--strict", "--reference", str(reference))
    assert status == 0
    assert "DIFFERENT `population.location`: 'Ethiopia' against 'Pakistan'" in report


def test_malformed_arm_file(arms: tuple[Path, Path], capsys: pytest.CaptureFixture) -> None:
    arms[0].write_text(json.dumps({"name": "s1", "started_at": "2026-12-01T09:00:00"}))
    assert compare_data.main([str(arms[0]), str(arms[1])]) == 2
    assert "Cannot read arm file" in capsys.readouterr().err
