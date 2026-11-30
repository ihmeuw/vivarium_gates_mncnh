#!/bin/bash
#SBATCH -J mic7876-s0
#SBATCH -A proj_simscience
#SBATCH -p all.q
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 12:00:00
#SBATCH -o /mnt/share/scratch/users/pnast/mic-7876/logs/%x-%j.out
# MIC-7876 Phase 4, arm S0: main 329c800 plus the verification changes of commits A to G
# (applied by prepare_s0.sh), run by
# vivarium-cluster-tools 4.10's YAML runner from main's conda environments.
#
# The S0 environments hold vivarium_gates_mncnh as an editable install of clones/s0
# (the G1 build clone), so the arm runs in that clone: the model code, the test
# harness and the notebooks then come from one tree.
set -euo pipefail
R=/mnt/share/scratch/users/pnast/mic-7876
ARM=s0
A=$R/arms/$ARM
C=$R/clones/s0
# The branch commit whose verification files S0 takes (the other arms run the same one).
COMMIT=SET_IN_FOLLOW_UP
export PATH=$R/envs/s0_simulation/bin:$HOME/miniconda3/bin:/opt/slurm/bin:$PATH
echo "== host $(hostname)  start $(date -Is)"

if [ -e "$A" ]; then echo "refusing: $A exists" >&2; exit 1; fi
cd "$C"
if [ "$(git rev-parse --short=9 HEAD)" != "329c8002f" ] || [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "refusing: $C is not a clean checkout of 329c8002f" >&2; exit 1
fi
# Apply the verification changes as patches and checked edits (see prepare_s0.sh:
# cherry-picking the notebooks failed on the cluster in Slurm job 16527672).
bash "$R/scripts/prepare_s0.sh" "$C" "$COMMIT"

# main's notebook harness finds the artifact kernel only at .venv/*_artifact.
mkdir -p .venv
ln -sfn "$R/envs/s0_artifact" .venv/vivarium_gates_mncnh_artifact

mkdir -p "$A"
git rev-parse HEAD > "$A/head.txt"
STARTED_AT=$(date -Iseconds)
cat > "$A/arm.json" <<EOF
{
  "name": "$ARM",
  "view_manifest": "$A/view.json",
  "junit": "$A/pytest.xml",
  "executed_notebooks": "$C/tests/model_notebooks/results/executed",
  "started_at": "$STARTED_AT"
}
EOF
cat "$A/arm.json"

echo "== dagger run (vct $(python -c 'import importlib.metadata as m; print(m.version("vivarium-cluster-tools"))'))  $(date -Is)"
exec dagger run -c verification/mic-7876/model_specifications/workflow_s0.yaml
