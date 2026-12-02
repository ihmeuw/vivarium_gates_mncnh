"""Collect the results of one LBWSG PAF simulation into the files make_artifacts reads.

``run_paf_sim_step.py`` does this after psimulate ends: it calls ``move_results`` to turn
each matching metric folder of the run into one parquet file in the source tree. In a
dagger pipeline the PAF simulation is a simulation step, and the step that follows it
does the same collection, with two differences: it writes to files that the pipeline
declares, and it leaves the simulation's run directory as it is.

The data generation pipeline calls :func:`pafs` and :func:`pafs_and_preterm_prevalence`
as python steps; dagger saves each frame they return as a parquet file. Run as a script,
this module writes the files itself::

    python collect_paf_results.py RUN_DIR PATTERN DESTINATION_DIR

``PATTERN`` is a glob for metric folders under ``RUN_DIR/results``, such as
``'calculated_lbwsg_paf*'``. Each matching folder ``<metric>`` becomes
``DESTINATION_DIR/<metric>.parquet``.
"""

import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

from vivarium_gates_mncnh.tools.utilities import move_results

PAF_METRIC = "calculated_lbwsg_paf_on_cause.all_causes.all_cause_mortality_risk"
PAF_PRETERM_METRIC = f"{PAF_METRIC}_preterm"
PRETERM_PREVALENCE_METRIC = "calculated_late_neonatal_preterm_prevalence"


def pafs(run: str | Path) -> dict[str, pd.DataFrame]:
    """Return the two LBWSG PAFs of a PAF simulation's run directory ``run``."""
    return {
        "paf": read_metric(run, PAF_METRIC),
        "paf_preterm": read_metric(run, PAF_PRETERM_METRIC),
    }


def pafs_and_preterm_prevalence(run: str | Path) -> dict[str, pd.DataFrame]:
    """Return the two LBWSG PAFs and the late neonatal preterm prevalence of ``run``."""
    return {
        **pafs(run),
        "preterm": read_metric(run, PRETERM_PREVALENCE_METRIC),
    }


def read_metric(run: str | Path, metric: str) -> pd.DataFrame:
    """Return one metric of ``run``'s results, as ``move_results`` would write it.

    The metric is ``results/<metric>.parquet``, or a folder ``results/<metric>/`` that
    holds one parquet file or several shards. Shards are concatenated in file name order
    with a new index, as ``move_results`` does.

    Raises
    ------
    FileNotFoundError
        If the run has neither form of the metric, or the folder holds no parquet file.
    """
    results = Path(run) / "results"
    flat = results / f"{metric}.parquet"
    if flat.is_file():
        return pd.read_parquet(flat)
    shards = sorted((results / metric).glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet file for {metric} in {results}.")
    if len(shards) == 1:
        return pd.read_parquet(shards[0])
    return pd.concat([pd.read_parquet(shard) for shard in shards], ignore_index=True)


def main() -> None:
    run_dir, pattern, destination = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    matches = sorted((Path(run_dir) / "results").glob(pattern))
    if not matches:
        sys.exit(f"collect_paf_results: no folder matches {pattern} in {run_dir}/results")
    destination.mkdir(parents=True, exist_ok=True)
    # move_results moves a folder's only file, so it works on a copy of the folders.
    with tempfile.TemporaryDirectory(dir=destination) as copy:
        for metric_dir in matches:
            shutil.copytree(metric_dir, Path(copy) / metric_dir.name)
        move_results(f"{copy}/{pattern}", str(destination), f"{pattern} of {run_dir}")


if __name__ == "__main__":
    main()
