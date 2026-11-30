"""The verification pipeline: run the reduced simulations, then test their results.

This definition is arm D of MIC-7876. It does the same work as the YAML workflows
``model_specifications/verification/workflow_s0.yaml`` and ``workflow_s1.yaml``, so that
the three arms can be compared. Run it from the clone root, in the clone's ``.venv``::

    MNCNH_PIPELINE_ROOT=/path/to/root dagger run -c vivarium_gates_mncnh.pipelines.verification

The steps are:

1. ``check_clean_working_tree`` runs the working tree guard and records the commit it
   checked in ``guard/head.txt``.
2. ``simulation[ethiopia]`` and ``simulation[pakistan]`` run ``psimulate run`` with the
   ``verification`` branches on each location's frozen artifact.
3. ``results_view`` runs ``tools/verification/results_view.py`` on the two simulation
   runs. It writes the view folder ``results_view/`` and its manifest
   ``results_view.json`` beside each other in the run directory.
4. ``results_tests`` runs the results notebook tests with pytest against the view and
   writes a JUnit report.

The orchestration differs from the YAML workflows on purpose in these ways:

- The simulation steps do not depend on the guard. A simulation step takes no inputs
  other than its spec, branches and artifact, so it cannot wait for another step. The
  guard's output is an input of ``results_tests`` instead. A dirty tree fails the guard,
  and ``results_tests`` then does not run, but the simulations can start on a dirty tree.
- The results view is a separate step. The YAML workflows build the view and run pytest
  in one bash command.
- The results notebook tests write the executed notebooks into the clone, at
  ``tests/model_notebooks/results/executed``, as the status quo does. They are not
  declared outputs of ``results_tests``.

Environment variables:

``MNCNH_PIPELINE_ROOT``
    Required. The pipeline's output root. Every output is under
    ``<MNCNH_PIPELINE_ROOT>/verification``, and dagger keeps its state in
    ``<MNCNH_PIPELINE_ROOT>/.dagger/verification``.
``MNCNH_VERIFICATION_ARTIFACT_DIR``
    Optional. The folder that holds ``ethiopia.hdf`` and ``pakistan.hdf``. Defaults to
    the ``emotive`` artifacts that ``model_spec.yaml`` names.
"""

import os
import shlex
import sys
from pathlib import Path

from vivarium.dagger.frontend import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
"""The clone root. The package is installed in editable mode, so this file is in the clone."""

ENV = sys.prefix
"""The environment every step runs in: the clone's ``.venv`` that ``dagger`` runs in."""

PIPELINE_ROOT_VARIABLE = "MNCNH_PIPELINE_ROOT"
ARTIFACT_DIR_VARIABLE = "MNCNH_VERIFICATION_ARTIFACT_DIR"
DEFAULT_ARTIFACT_DIR = Path(
    "/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/artifacts/emotive"
)

RUN_NAME = "verification"
LOCATIONS = ("ethiopia", "pakistan")

MODEL_SPECIFICATIONS = REPO_ROOT / "src" / "vivarium_gates_mncnh" / "model_specifications"
MODEL_SPEC = MODEL_SPECIFICATIONS / "model_spec.yaml"
BRANCHES = MODEL_SPECIFICATIONS / "branches" / "verification.yaml"
RESULTS_VIEW_SCRIPT = (
    REPO_ROOT / "src" / "vivarium_gates_mncnh" / "tools" / "verification" / "results_view.py"
)

RESOURCES = {"project": "proj_simscience", "queue": "all.q"}

# These match the per-task settings that the YAML runner gives psimulate, so that the
# arms differ only in how they are orchestrated.
SIMULATION_OPTIONS = {
    "project": "proj_simscience",
    "queue": "all.q",
    "peak_memory": 4,
    "max_runtime": "00:20:00",
    "max_attempts": 2,
    # psimulate takes the backup interval in minutes.
    "backup_freq": 30,
    "no_slack": True,
}


def pipeline() -> Pipeline:
    """Build the verification pipeline.

    Returns
    -------
        The pipeline, with its outputs under ``<MNCNH_PIPELINE_ROOT>/verification``.

    Raises
    ------
    RuntimeError
        If ``MNCNH_PIPELINE_ROOT`` is not set or is empty.
    """
    output_root = os.environ.get(PIPELINE_ROOT_VARIABLE)
    if not output_root:
        raise RuntimeError(
            f"Set {PIPELINE_ROOT_VARIABLE} to the directory that will hold the "
            f"verification pipeline's outputs and state, for example "
            f"{PIPELINE_ROOT_VARIABLE}=/mnt/share/scratch/users/$USER/verification."
        )
    artifact_dir = Path(os.environ.get(ARTIFACT_DIR_VARIABLE) or DEFAULT_ARTIFACT_DIR)
    repo = _command_path(REPO_ROOT)

    p = Pipeline(
        output_root,
        run_name=RUN_NAME,
        root_inputs={
            f"artifacts/{location}.hdf": artifact_dir / f"{location}.hdf"
            for location in LOCATIONS
        },
        resources=RESOURCES,
    )
    # The file registry resolves every key under the resolved output root joined with
    # the run name, so the undeclared view folder is computed the same way to land
    # beside the manifest.
    run_dir = (p.output_root / p.run_name).resolve()
    view_dir = _command_path(run_dir / "results_view")

    p.add_command_step(
        f"cd {repo} && python src/vivarium_gates_mncnh/tools/check_working_tree.py "
        "&& git rev-parse HEAD > {head}",
        outputs={"head": "guard/head.txt"},
        env=ENV,
        resources={"memory": 1, "runtime": 60},
        name="check_clean_working_tree",
    )

    for location in LOCATIONS:
        p.add_simulation_step(
            spec=MODEL_SPEC,
            branches=BRANCHES,
            outputs=f"simulation/{location}",
            env=ENV,
            artifact=f"artifacts/{location}.hdf",
            options=SIMULATION_OPTIONS,
            # psimulate holds this step's node until its own workflow ends, so the step
            # needs much more runtime than one simulation task.
            resources={"memory": 4, "runtime": 14400},
            name=f"simulation[{location}]",
        )

    p.add_command_step(
        f"python {_command_path(RESULTS_VIEW_SCRIPT)} --view {view_dir} "
        "--manifest {manifest} --run ethiopia={eth} --run pakistan={pak}",
        inputs={"eth": "simulation/ethiopia", "pak": "simulation/pakistan"},
        outputs={"manifest": "results_view.json"},
        env=ENV,
        name="results_view",
    )

    p.add_command_step(
        f"cd {repo} && MNCNH_RESULTS_BASE_DIR={view_dir} pytest tests/ -k results "
        "--runslow --numprocesses 4 -p no:cacheprovider --junitxml={junit}",
        inputs={"manifest": "results_view.json", "guard": "guard/head.txt"},
        outputs={"junit": "results_tests/pytest.xml"},
        env=ENV,
        # The hemoglobin notebook reads a file under /snfs1, which only archive nodes
        # mount. "constraints" is the Jobmon key that cluster-tools' NativeSpecification
        # uses for the archive feature. A --local run must ask for an archive node itself.
        # 16 GB: four notebook kernels exceed 2 GB; the --local run peaked at 11.2 GB.
        resources={"memory": 16, "runtime": 3600, "cores": 4, "constraints": "archive"},
        name="results_tests",
    )
    return p


def _command_path(path: Path) -> str:
    """Quote ``path`` for the shell and escape its braces for a command step.

    A command step reads its command as a :meth:`str.format` template, so a brace in a
    path that is written into the command directly must be doubled.
    """
    return shlex.quote(str(path)).replace("{", "{{").replace("}", "}}")
