#!/bin/bash
#SBATCH -J mic7876-arm
#SBATCH -A proj_simscience
#SBATCH -p all.q
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 24:00:00
#SBATCH -o /mnt/share/scratch/users/pnast/mic-7876/option4/logs/%x-%j.out
# MIC-7876 Option 4: run one arm of the one-location slice from a fresh clone.
#
# Usage: run_arm.sh ARM COMMIT [--accept-team-paf-folder]
#
#   ARM      s0, s1, d or d-local
#   COMMIT   the branch commit to run. S0 runs main e3145fe plus the verification files
#            of this commit (see prepare_s0.sh).
#
# Run it with sbatch, or directly in a cluster session that outlasts the run. dagger
# waits for its Jobmon workflow, so the defaults above ask for little. The d-local arm
# runs every step in this allocation, so give it the largest step's resources:
#
#   sbatch -J mic7876-d-local -c 4 --mem=24G -C archive run_arm.sh d-local COMMIT
#
# S0 needs its clone and its two conda environments first: run build_s0.sh.
set -euo pipefail
ARM=$1
COMMIT=$2
O=/mnt/share/scratch/users/pnast/mic-7876/option4
A=$O/arms/$ARM
C=$O/clones/$ARM
V=verification/mic-7876
FROZEN=/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/artifacts/emotive_with_live_hemoglobin_sd/pakistan.hdf
export UV_CACHE_DIR=$O/../uv-cache
export UV_PYTHON_INSTALL_DIR=$O/../uv-python
export PATH=$O/../bin:/opt/slurm/bin:$PATH
echo "== arm $ARM at $COMMIT  host $(hostname)  start $(date -Is)"
mkdir -p "$O/logs"

if [ -e "$A" ]; then echo "refusing: $A exists" >&2; exit 1; fi
case $ARM in
s0 | s1)
    # tools/run_paf_sim_step.py keeps psimulate's output in a new folder under
    # /mnt/team/.../vivarium_gates_mncnh/data/paf_sim_results and removes that folder
    # afterwards. It has no option to write elsewhere.
    if [ "${3:-}" != "--accept-team-paf-folder" ]; then
        echo "refusing: arm $ARM writes a temporary folder under /mnt/team. Pass" \
            "--accept-team-paf-folder to allow it." >&2
        exit 1
    fi
    ;;
d | d-local) ;;
*) echo "unknown arm: $ARM" >&2; exit 1 ;;
esac

if [ "$ARM" = s0 ]; then
    # build_s0.sh made this clone, and the S0 environments install it in editable mode.
    cd "$C"
    git fetch -q origin pnast/mic-7876/dagger-pipeline
    bash <(git show "$COMMIT:$V/cluster/prepare_s0.sh") "$C" "$COMMIT"
    # main's notebook harness finds the artifact kernel only at .venv/*_artifact.
    mkdir -p .venv
    ln -sfn "$O/envs/s0_artifact" .venv/vivarium_gates_mncnh_artifact
    export PATH=$O/envs/s0_simulation/bin:$HOME/miniconda3/bin:$PATH
else
    if [ -e "$C" ]; then echo "refusing: $C exists" >&2; exit 1; fi
    git clone -q --branch pnast/mic-7876/dagger-pipeline \
        https://github.com/ihmeuw/vivarium_gates_mncnh.git "$C"
    cd "$C"
    git checkout -q --detach "$COMMIT"
    uv sync --locked -q
    uv pip freeze --python .venv/bin/python > "$O/logs/$ARM-freeze.txt"
    export PATH=$C/.venv/bin:$PATH
fi
echo "== HEAD $(git rev-parse HEAD)"

# Where the arm writes, and the check that every such path is under the arm's folder.
case $ARM in
s0 | s1)
    # Two workflows, as in the status quo: the data one builds the artifact that the
    # simulation one needs at its start.
    RUN=(dagger run -c "$V/model_specifications/workflow_slice_${ARM}_data.yaml")
    THEN=(dagger run -c "$V/model_specifications/workflow_slice_${ARM}_simulation.yaml")
    VIEW=$A/view.json
    JUNIT=$A/pytest.xml
    DATA=$C/src/vivarium_gates_mncnh/data
    STILLBIRTH=$DATA/hemoglobin_effects/iv_iron_stillbirth_rrs.csv
    CAPS=$DATA/lbwsg_rr_caps/caps/ethiopia.csv
    PAFS=$DATA/lbwsg_paf/outputs/paf_outputs/ethiopia
    PRETERM=$DATA/lbwsg_paf/outputs/preterm_prevalence_outputs/ethiopia
    ARTIFACT=$A/artifacts/ethiopia.hdf
    # Every shared-drive path in the YAMLs is under this option's scratch folder, except
    # the frozen Pakistan artifact, which is only read.
    outside=$(grep -ohE "/(mnt|ihme|share|snfs1|home)/[^ \"']*" "${RUN[3]}" "${THEN[3]}" | sort -u |
        grep -v "^$O/" | grep -vx "$FROZEN" || true)
    ;;
d | d-local)
    if [ "$ARM" = d ]; then
        RUN=(dagger run -c "$V/pipelines/slice_verification.py:pipeline_d" -P proj_simscience)
    else
        RUN=(dagger run -c "$V/pipelines/slice_verification.py:pipeline_d_local" --local)
    fi
    ROOT=$A/root/slice
    VIEW=$ROOT/results_view.json
    JUNIT=$ROOT/results_tests/pytest.xml
    STILLBIRTH=$ROOT/generated/iv_iron_stillbirth_rrs.csv
    CAPS=$ROOT/generated/caps/ethiopia.csv
    PAFS=$ROOT/generated/pafs/ethiopia
    PRETERM=$ROOT/generated/preterm/ethiopia
    ARTIFACT=$ROOT/artifact/ethiopia.hdf
    # Every output that dagger resolves for the definition is under the arm's root.
    mkdir -p "$A"
    outside=$(dagger inspect steps -c "${RUN[3]}" | grep -E "^ +output " | grep -v " at $ROOT/" || true)
    ;;
esac
if [ -n "$outside" ]; then
    echo "refusing: arm $ARM would use paths outside $O:" >&2
    echo "$outside" >&2
    exit 1
fi

mkdir -p "$A"
git rev-parse HEAD > "$A/head.txt"
PAF=calculated_lbwsg_paf_on_cause.all_causes.all_cause_mortality_risk
cat > "$A/arm.json" <<EOF
{
  "name": "$ARM",
  "view_manifest": "$VIEW",
  "junit": "$JUNIT",
  "executed_notebooks": "$C/tests/model_notebooks/results/executed",
  "started_at": "$(date -Iseconds)",
  "data": {
    "stillbirth_rrs": "$STILLBIRTH",
    "caps": "$CAPS",
    "paf": "$PAFS/$PAF.parquet",
    "paf_preterm": "$PAFS/${PAF}_preterm.parquet",
    "preterm_prevalence": "$PRETERM/calculated_late_neonatal_preterm_prevalence.parquet",
    "artifact": "$ARTIFACT"
  }
}
EOF
cat "$A/arm.json"

echo "== ${RUN[*]}  $(date -Is)"
status=0
"${RUN[@]}" || status=$?
if [ $status -eq 0 ] && [ -n "${THEN:-}" ]; then
    echo "== ${THEN[*]}  $(date -Is)"
    "${THEN[@]}" || status=$?
fi
echo "== arm $ARM finished with exit status $status  $(date -Is)"
exit $status
