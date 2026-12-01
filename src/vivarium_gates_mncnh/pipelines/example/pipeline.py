"""A toy pipeline that runs in a few minutes and uses every kind of step.

Run it on a cluster node, from the repository root, with the ``.venv`` activated::

    dagger run -c vivarium_gates_mncnh.pipelines.example.pipeline --local

The steps are:

1. ``version``, a command step: record the commit of the code.
2. ``simulation``, a simulation step: four small runs of a toy model.
3. ``deaths``, a python step: sum the deaths of each input draw.
4. ``report``, a notebook step: show the deaths in a notebook.

The outputs go to your scratch folder, under ``mncnh_pipeline_example/toy/``. Open
``report.ipynb`` there to see the result.
"""

import getpass
from pathlib import Path

import pandas as pd
from vivarium.dagger.frontend import Pipeline

from vivarium_gates_mncnh.pipelines.simulation import PROJECT

HERE = Path(__file__).parent
OUTPUT_ROOT = Path("/mnt/share/scratch/users") / getpass.getuser() / "mncnh_pipeline_example"


def deaths_by_draw(simulation: Path) -> pd.DataFrame:
    """Sum the deaths of every simulation by input draw."""
    # pandas reads the folder of parquet files, one per simulation, as one table.
    results = pd.read_parquet(simulation / "results" / "dead")
    return results.groupby("input_draw")["value"].sum().reset_index()


def pipeline() -> Pipeline:
    """Build the toy pipeline."""
    p = Pipeline(OUTPUT_ROOT, run_name="toy")

    # {version} becomes the path of the output that is named "version".
    p.add_command_step(
        "git rev-parse HEAD > {version}",
        outputs={"version": "version.txt"},
        name="version",
    )

    p.add_simulation_step(
        spec=HERE / "toy_model.yaml",
        branches=HERE / "branches.yaml",
        outputs="simulation",
        options={"project": PROJECT, "max_runtime": "00:10:00", "peak_memory": 1},
        name="simulation",
    )

    # The function receives the path of each input, and dagger saves what it returns.
    p.add_python_step(
        deaths_by_draw,
        inputs={"simulation": "simulation"},
        outputs="deaths.csv",
        name="deaths",
    )

    # The notebook receives the path of each input as a variable of that name.
    p.add_notebook_step(
        HERE / "report.ipynb",
        executed="report.ipynb",
        inputs={"deaths": "deaths.csv", "version": "version.txt"},
        name="report",
    )
    return p
