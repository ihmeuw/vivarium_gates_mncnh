#!/bin/bash
# MIC-7876 Option 4: compare the arms of the one-location slice.
#
# Usage: compare.sh [compare_arms.py options]
#
# Run it from the root of a branch clone that has its .venv, in a cluster session. The
# options are passed to every compare_arms.py call, for example
# --expected-failure 'test_results_notebook[neonatal]'.
#
#   S1 against D        --strict: the orchestrator comparison; any difference fails.
#   S0 against S1       report mode: differences are reported and must be explained.
#   d-local against D   --strict: dagger --local against dagger through the bridge.
#
# Each pair gets two reports: the simulations and tests (compare_arms.py), and the
# generated files and the artifact (compare_data.py). compare_data.py also compares each
# arm's new Ethiopia artifact with the reference artifact, which never fails the run.
set -uo pipefail
O=/mnt/share/scratch/users/pnast/mic-7876/option4
OUT=$O/compare
TOOLS=verification/mic-7876/tools
REFERENCE=/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/artifacts/emotive_with_live_hemoglobin_sd/ethiopia.hdf
mkdir -p "$OUT"
echo "== comparing at $(git rev-parse --short HEAD)  $(date -Is)"

compare() {
    local a=$1 b=$2 mode=$3
    shift 3
    .venv/bin/python $TOOLS/compare_arms.py "$O/arms/$a/arm.json" "$O/arms/$b/arm.json" \
        $mode "$@" --report "$OUT/$a-vs-$b.md" > /dev/null
    echo "$a vs $b ${mode:-(report mode)}, simulations and tests: exit $?  $OUT/$a-vs-$b.md"
    .venv/bin/python $TOOLS/compare_data.py "$O/arms/$a/arm.json" "$O/arms/$b/arm.json" \
        $mode --reference "$REFERENCE" --report "$OUT/$a-vs-$b-data.md" > /dev/null
    echo "$a vs $b ${mode:-(report mode)}, generated data: exit $?  $OUT/$a-vs-$b-data.md"
}
compare s1 d --strict "$@"
compare s0 s1 "" "$@"
compare d-local d --strict "$@"
echo "== done $(date -Is)"
