#!/bin/bash
#SBATCH -J mic7876-build-s0
#SBATCH -A proj_simscience
#SBATCH -p all.q
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /mnt/share/scratch/users/pnast/mic-7876/option4/logs/%x-%j.out
# MIC-7876 Option 4: clone MNCNH main at e3145fe and build the status-quo (S0)
# environments from it with main's own `make build-env`, holding Jobmon at 10.12.x, and
# smoke-check them. The environments install the clone in editable mode, so run_arm.sh
# runs arm S0 in this clone. Option 1's S0 environments install Option 1's clone, so
# they cannot serve this option.
set -euo pipefail
S=/mnt/share/scratch/users/pnast/mic-7876/option4
MAIN_COMMIT=e3145fe
export UV_CACHE_DIR=$S/../uv-cache
export PATH=$HOME/miniconda3/bin:/opt/slurm/bin:$PATH
echo "== host $(hostname)  start $(date -Is)"

printf 'jobmon_installer_ihme>=10.12.0,<10.13\n' > "$S/s0-constraints.txt"
export UV_CONSTRAINT=$S/s0-constraints.txt
echo "UV_CONSTRAINT: $(cat "$UV_CONSTRAINT")"

C=$S/clones/s0
if [ -e "$C" ]; then echo "refusing: $C exists" >&2; exit 1; fi
git clone -q https://github.com/ihmeuw/vivarium_gates_mncnh.git "$C"
cd "$C"
git checkout -q "$MAIN_COMMIT"
echo "== HEAD $(git rev-parse HEAD)"

for t in simulation artifact; do
    echo "== build-env type=$t"
    time make build-env type=$t path="$S/envs/s0_$t"
    E=$S/envs/s0_$t
    "$E/bin/uv" pip freeze --python "$E/bin/python" > "$S/logs/s0_$t-freeze.txt"
done

for t in simulation artifact; do
    E=$S/envs/s0_$t
    echo "== smoke $t"
    "$E/bin/python" - <<'EOF'
import importlib, importlib.metadata as md, sys
from pathlib import Path
for m in ["vivarium_gates_mncnh", "vivarium.cluster_tools", "jobmon.client"]:
    importlib.import_module(m); print("import ok", m)
for d in ["vivarium-engine", "vivarium-public-health", "vivarium-config-tree",
          "vivarium-risk-distributions", "vivarium-cluster-tools", "pandas", "numpy",
          "pyarrow", "jobmon-installer-ihme", "jobmon-client", "jobmon-core", "jobmon-slurm"]:
    try:
        print(f"{d:30} {md.version(d)}")
    except md.PackageNotFoundError:
        print(f"{d:30} (not installed)")
from vivarium.cluster_tools.dagger.config.parsing import load_workflow_config
for f in ["workflow_config.yaml", "artifact_workflow.yaml"]:
    try:
        cfg = load_workflow_config(Path("src/vivarium_gates_mncnh/model_specifications") / f)
        print("YAML parsed", f, [s.name for s in cfg.steps])
    except Exception as e:
        print("YAML parse failed", f, type(e).__name__, str(e)[:300])
EOF
    "$E/bin/dagger" --help | head -2
done

set +e
for t in simulation artifact; do
    echo "== fast tests in s0_$t"
    "$S/envs/s0_$t/bin/pytest" -q -p no:cacheprovider 2>&1 | tail -25
    echo "pytest exit ${PIPESTATUS[0]}"
done
echo "== done $(date -Is)"
