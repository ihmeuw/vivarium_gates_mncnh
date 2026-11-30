"""Collect the results of one LBWSG PAF simulation into the files make_artifacts reads.

The status quo does this inside ``run_paf_sim_step.py``: after psimulate ends, it calls
``move_results`` to turn each matching metric folder of the run into one parquet file
in the source tree. Arm D of the MIC-7876 slice runs the PAF simulations as stock
simulation steps, so this script is the separate step that does the same collection,
with two differences: it writes to a folder that the pipeline declares, and it leaves
the simulation step's run directory as it is.

Usage::

    python collect_paf_results.py RUN_DIR PATTERN DESTINATION_DIR

``PATTERN`` is a glob for metric folders under ``RUN_DIR/results``, such as
``'calculated_lbwsg_paf*'``. Each matching folder ``<metric>`` becomes
``DESTINATION_DIR/<metric>.parquet``.
"""

import shutil
import sys
import tempfile
from pathlib import Path

from vivarium_gates_mncnh.tools.utilities import move_results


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
