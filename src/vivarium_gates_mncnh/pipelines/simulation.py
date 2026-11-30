"""The MNCNH simulation pipeline: one psimulate run per location.

Run it from the repository root, in the repository's environment::

    dagger run -c vivarium_gates_mncnh.pipelines.simulation

Each location's simulation is a stock dagger simulation step on that location's
artifact. The run name is :data:`~vivarium_gates_mncnh.constants.paths.MODEL_RESULTS_DIR`,
so the artifacts are read from ``ARTIFACT_ROOT/<run name>/<location>.hdf`` and the
outputs go to ``PIPELINE_ROOT/<run name>``.
"""

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from vivarium.dagger.frontend import Pipeline

from vivarium_gates_mncnh.constants import metadata, paths

PROJECT = "proj_simscience"

# psimulate holds a simulation step's node until its own Jobmon workflow ends, so the
# step needs the runtime of the whole simulation, not of one simulation task.
SIMULATION_STEP_RESOURCES = {"memory": 4, "runtime": 24 * 3600}


def add_simulation_steps(
    p: Pipeline,
    *,
    locations: Sequence[str],
    branches: Path,
    options: Mapping[str, Any] | None = None,
    resources: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Add one stock simulation step per location to ``p``.

    Parameters
    ----------
    p
        The pipeline to add the steps to.
    locations
        Lower-case location names.
    branches
        The branches file the simulations run.
    options
        Extra ``psimulate run`` options, added to ``project``.
    resources
        The resources of each simulation step. Defaults to
        :data:`SIMULATION_STEP_RESOURCES`.

    Returns
    -------
        Each location's run key, ``simulation/<location>``. A later step names it as an
        input to read that location's results.

    Notes
    -----
    Each step reads its artifact from the key ``artifacts/<location>.hdf``, which must
    be a root input of ``p`` or the output of an earlier step.
    """
    runs = {}
    for location in locations:
        runs[location] = f"simulation/{location}"
        p.add_simulation_step(
            spec=paths.MODEL_SPEC_PATH,
            branches=branches,
            artifact=f"artifacts/{location}.hdf",
            outputs=runs[location],
            env=sys.prefix,
            options={"project": PROJECT, **(options or {})},
            resources=dict(resources or SIMULATION_STEP_RESOURCES),
            name=f"simulation[{location}]",
        )
    return runs


def pipeline() -> Pipeline:
    """Build the simulations of the current model run for every location."""
    run_name = paths.MODEL_RESULTS_DIR
    locations = [location.lower() for location in metadata.LOCATIONS]
    p = Pipeline(
        paths.PIPELINE_ROOT,
        run_name=run_name,
        root_inputs={
            f"artifacts/{location}.hdf": paths.ARTIFACT_ROOT / run_name / f"{location}.hdf"
            for location in locations
        },
        resources={"project": PROJECT},
    )
    add_simulation_steps(
        p, locations=locations, branches=paths.BRANCHES_DIR / "scenarios.yaml"
    )
    return p
