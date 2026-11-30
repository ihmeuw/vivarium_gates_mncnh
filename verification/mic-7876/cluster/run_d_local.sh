#!/bin/bash
#SBATCH -J mic7876-d-local
#SBATCH -A proj_simscience
#SBATCH -p all.q
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 08:00:00
#SBATCH -C archive
#SBATCH -o /mnt/share/scratch/users/pnast/mic-7876/logs/%x-%j.out
# MIC-7876 G2: the first cluster run. Arm D (the dagger verification pipeline) with
# --local, at the reduced scale, from a fresh clone pinned to the reviewed commit.
# psimulate runs inside this allocation and submits its own Jobmon workflow.
set -euo pipefail
R=/mnt/share/scratch/users/pnast/mic-7876
COMMIT=1e26969
ARM=d-local
A=$R/arms/$ARM
C=$R/clones/$ARM
export UV_CACHE_DIR=$R/uv-cache
export UV_PYTHON_INSTALL_DIR=$R/uv-python
export PATH=$R/bin:/opt/slurm/bin:$PATH
echo "== host $(hostname)  start $(date -Is)"

for path in "$A" "$C"; do
    if [ -e "$path" ]; then echo "refusing: $path exists" >&2; exit 1; fi
done
git clone -q --branch pnast/mic-7876/dagger-pipeline https://github.com/ihmeuw/vivarium_gates_mncnh.git "$C"
cd "$C"
git checkout -q --detach "$COMMIT"
echo "== HEAD $(git rev-parse HEAD)"
uv sync --locked -q
uv pip freeze --python .venv/bin/python > "$R/logs/$ARM-freeze.txt"

mkdir -p "$A"
git rev-parse HEAD > "$A/head.txt"
STARTED_AT=$(date -Iseconds)
export MNCNH_PIPELINE_ROOT=$A/root
cat > "$A/arm.json" <<EOF
{
  "name": "$ARM",
  "view_manifest": "$A/root/verification/results_view.json",
  "junit": "$A/root/verification/results_tests/pytest.xml",
  "executed_notebooks": "$C/tests/model_notebooks/results/executed",
  "started_at": "$STARTED_AT"
}
EOF
cat "$A/arm.json"

echo "== dagger run --local  $(date -Is)"
exec .venv/bin/dagger run -c vivarium_gates_mncnh.pipelines.verification --local
