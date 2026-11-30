"""The MNCNH simulation pipeline: one psimulate run per location.

Run it from the repository root, in the repository's environment::

    dagger run -c vivarium_gates_mncnh.pipelines.simulation

Each location's simulation is a stock dagger simulation step on that location's
artifact. The run name is :data:`~vivarium_gates_mncnh.constants.paths.MODEL_RESULTS_DIR`,
so the artifacts are read from ``ARTIFACT_ROOT/<run name>/<location>.hdf`` and the
outputs go to ``PIPELINE_ROOT/<run name>/simulation/<location>``.
"""

import sys

from vivarium.dagger.frontend import Pipeline

from vivarium_gates_mncnh.constants import metadata, paths

PROJECT = "proj_simscience"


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
    for location in locations:
        p.add_simulation_step(
            spec=paths.MODEL_SPEC_PATH,
            branches=paths.BRANCHES_DIR / "scenarios.yaml",
            artifact=f"artifacts/{location}.hdf",
            outputs=f"simulation/{location}",
            env=sys.prefix,
            options={"project": PROJECT},
            # psimulate holds the step's node until its own Jobmon workflow ends, so the
            # step needs the runtime of the whole simulation, not of one simulation task.
            resources={"memory": 4, "runtime": 24 * 3600},
            name=f"simulation[{location}]",
        )
    return p
