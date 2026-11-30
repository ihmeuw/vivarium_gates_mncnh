#!/bin/bash
#SBATCH -J mic7876-build-branch
#SBATCH -A proj_simscience
#SBATCH -p all.q
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o /mnt/share/scratch/users/pnast/mic-7876/logs/%x-%j.out
# MIC-7876 G1: build the branch environment (arms S1 and D) from uv.lock and smoke-check it.
set -euo pipefail
S=/mnt/share/scratch/users/pnast/mic-7876
BRANCH=pnast/mic-7876/dagger-pipeline
export UV_CACHE_DIR=$S/uv-cache
export UV_PYTHON_INSTALL_DIR=$S/uv-python
export PATH=$S/bin:/opt/slurm/bin:$PATH
echo "== host $(hostname)  start $(date -Is)"

if [ ! -x "$S/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/0.13.6/install.sh | env UV_INSTALL_DIR="$S/bin" UV_NO_MODIFY_PATH=1 sh
fi
uv --version

C=$S/clones/branch
if [ -e "$C" ]; then echo "refusing: $C exists" >&2; exit 1; fi
git clone -q --branch "$BRANCH" https://github.com/ihmeuw/vivarium_gates_mncnh.git "$C"
cd "$C"
echo "== HEAD $(git rev-parse HEAD)"
time uv sync --locked
P=$C/.venv/bin/python
uv pip freeze --python "$P" > "$S/logs/branch-freeze.txt"

echo "== imports, versions, bridge check, YAML parse"
"$P" - <<'EOF'
import importlib, importlib.metadata as md
from pathlib import Path
for m in ["vivarium_gates_mncnh", "vivarium.dagger", "vivarium.dagger.bridge.runner", "pytask",
          "vivarium.psimulate", "vivarium.cluster_tools", "vivarium.public_health",
          "vivarium_inputs", "vivarium_gbd_access", "jobmon.client"]:
    importlib.import_module(m); print("import ok", m)
for d in ["vivarium-engine", "vivarium-public-health", "vivarium-config-tree",
          "vivarium-risk-distributions", "vivarium-dagger", "vivarium-psimulate",
          "vivarium-cluster-tools", "pytask", "pandas", "numpy", "pyarrow",
          "jobmon-installer-ihme", "jobmon-client", "jobmon-core", "jobmon-slurm"]:
    print(f"{d:30} {md.version(d)}")
from vivarium.dagger.bridge._jobmon_adapter import check_environment
check_environment("slurm"); print("bridge check_environment('slurm') ok")
from vivarium.dagger.config.parsing import load_workflow_config
for f in ["workflow_config.yaml", "artifact_workflow.yaml"]:
    cfg = load_workflow_config(Path("src/vivarium_gates_mncnh/model_specifications") / f)
    print("YAML parsed", f, [s.name for s in cfg.steps], "max_attempts", cfg.max_attempts)
EOF
.venv/bin/dagger --help | head -2
.venv/bin/psimulate --help | head -2

set +e
echo "== GBD access from a compute node"
"$P" -c "from vivarium_gbd_access.shared_functions import get_location_metadata as g; d = g(release_id=33, location_set_id=35); print('GBD ok', d.shape)"
echo "GBD exit $?"
echo "== fast tests"
.venv/bin/pytest -q -p no:cacheprovider 2>&1 | tail -25
echo "pytest exit ${PIPESTATUS[0]}"
echo "== done $(date -Is)"
