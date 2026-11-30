"""MIC-7876 Option 1, arm D: the production simulation steps plus the verification steps.

This file is development scaffolding for the verification, not part of the model. Its
simulation steps are stock simulation steps, written as in
:func:`vivarium_gates_mncnh.pipelines.simulation.pipeline` but with the verification's
branches, artifacts and psimulate options. Around them, this file adds what the
comparison with the YAML arms needs:

1. ``check_clean_working_tree``: the status quo's guard, with a sentinel output.
2. ``simulation[ethiopia]`` and ``simulation[pakistan]`` on the frozen Option 1
   artifacts, with ``branches/verification.yaml`` and psimulate options that match the
   YAML runner's per-task settings.
3. ``results_view``: the folder of links that the results notebooks read.
4. ``results_tests``: the results notebook tests, with a JUnit report.

Run it from the root of the arm's clone, in the clone's ``.venv``, naming the arm's
entry function::

    dagger run -c verification/mic-7876/pipelines/simulation_verification.py:pipeline_d
    dagger run -c verification/mic-7876/pipelines/simulation_verification.py:pipeline_d_local --local

The orchestration differs from the YAML arms on purpose: the simulation steps cannot
wait for the guard (a simulation step takes no inputs besides its spec, branches and
artifact), the results view is its own step, and the executed notebooks are written
into the clone, as the status quo writes them.
"""

import shlex
import sys
from pathlib import Path

from vivarium.dagger.frontend import Pipeline

from vivarium_gates_mncnh.constants import paths
from vivarium_gates_mncnh.pipelines.simulation import PROJECT

HERE = Path(__file__).resolve().parent
VERIFICATION_DIR = HERE.parent
REPO_ROOT = paths.BASE_DIR.parents[1]

SCRATCH = Path("/mnt/share/scratch/users/pnast/mic-7876")
# The frozen Option 1 artifacts (see the walkthrough: test_workflow was stale).
ARTIFACT_DIR = Path(
    "/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/artifacts/emotive"
)
LOCATIONS = ("ethiopia", "pakistan")
BRANCHES = VERIFICATION_DIR / "model_specifications" / "branches" / "verification.yaml"

# The YAML runner's per-task settings, so that the arms differ only in orchestration.
SIMULATION_OPTIONS = {
    "queue": "all.q",
    "peak_memory": 4,
    "max_runtime": "00:20:00",
    "max_attempts": 2,
    # psimulate takes the backup interval in minutes; the YAML runner's is 1800 s.
    "backup_freq": 30,
    "no_slack": True,
}
SIMULATION_STEP_RESOURCES = {"memory": 4, "runtime": 14400}


def pipeline_d() -> Pipeline:
    """Arm D, run through the Jobmon bridge."""
    return _verification_pipeline(SCRATCH / "arms" / "d" / "root")


def pipeline_d_local() -> Pipeline:
    """The d-local arm, run with ``--local`` in one allocation."""
    return _verification_pipeline(SCRATCH / "arms" / "d-local" / "root")


def _verification_pipeline(root: Path) -> Pipeline:
    p = Pipeline(
        root,
        run_name="verification",
        root_inputs={
            **{
                f"artifacts/{location}.hdf": ARTIFACT_DIR / f"{location}.hdf"
                for location in LOCATIONS
            },
            "scripts/check_working_tree.py": paths.BASE_DIR
            / "tools"
            / "check_working_tree.py",
            "scripts/results_view.py": VERIFICATION_DIR / "tools" / "results_view.py",
        },
        resources={"project": PROJECT, "queue": "all.q"},
    )
    # The view folder cannot be a declared output, so it is written beside the manifest,
    # under the folder that the pipeline's keys resolve into.
    view_dir = _shell((p.output_root / p.run_name).resolve() / "results_view")
    repo = _shell(REPO_ROOT)

    p.add_command_step(
        f"cd {repo} && python {{guard}} && git rev-parse HEAD > {{head}}",
        inputs={"guard": "scripts/check_working_tree.py"},
        outputs={"head": "guard/head.txt"},
        env=sys.prefix,
        resources={"memory": 1, "runtime": 60},
        name="check_clean_working_tree",
    )

    runs = {}
    for location in LOCATIONS:
        runs[location] = f"simulation/{location}"
        p.add_simulation_step(
            spec=paths.MODEL_SPEC_PATH,
            branches=BRANCHES,
            artifact=f"artifacts/{location}.hdf",
            outputs=runs[location],
            env=sys.prefix,
            options={"project": PROJECT, **SIMULATION_OPTIONS},
            resources=SIMULATION_STEP_RESOURCES,
            name=f"simulation[{location}]",
        )

    p.add_command_step(
        f"python {{script}} --view {view_dir} --manifest {{manifest}} "
        "--run ethiopia={eth} --run pakistan={pak}",
        inputs={
            "script": "scripts/results_view.py",
            "eth": runs["ethiopia"],
            "pak": runs["pakistan"],
        },
        outputs={"manifest": "results_view.json"},
        env=sys.prefix,
        name="results_view",
    )

    p.add_command_step(
        f"cd {repo} && MNCNH_RESULTS_BASE_DIR={view_dir} pytest tests/ -k results "
        "--runslow --numprocesses 4 -p no:cacheprovider --junitxml={junit}",
        inputs={"manifest": "results_view.json", "guard": "guard/head.txt"},
        outputs={"junit": "results_tests/pytest.xml"},
        env=sys.prefix,
        # hemoglobin.ipynb reads a file under /snfs1, which only archive nodes mount;
        # "constraints" is the Jobmon key for the archive feature. Four notebook
        # kernels need more than 2 GB; the --local run peaked at 11.2 GB.
        resources={"memory": 16, "runtime": 3600, "cores": 4, "constraints": "archive"},
        name="results_tests",
    )
    return p


def _shell(path: Path) -> str:
    """Quote ``path`` for the shell and double its braces for the command template."""
    return shlex.quote(str(path)).replace("{", "{{").replace("}", "}}")
