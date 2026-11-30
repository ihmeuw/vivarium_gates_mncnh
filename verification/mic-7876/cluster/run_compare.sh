#!/bin/bash
#SBATCH -J mic7876-compare
#SBATCH -A proj_simscience
#SBATCH -p all.q
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 02:00:00
#SBATCH -o /mnt/share/scratch/users/pnast/mic-7876/logs/%x-%j.out
# MIC-7876 Phase 4: compare the arms with compare_arms.py at commit J (f671e62).
#   S1 against D        --strict: the orchestrator comparison; any difference fails.
#   S0 against S1       report mode: differences are reported and must be explained.
#   d-local against D   --strict: dagger --local against dagger through the bridge.
# neonatal.ipynb cell 58 must fail identically in every arm (Patrick, 2026-11-29).
set -uo pipefail
R=/mnt/share/scratch/users/pnast/mic-7876
C=$R/clones/branch
OUT=$R/compare-2
mkdir -p "$OUT"
cd "$C" && git fetch -q origin && git checkout -q --detach f671e62 || exit 1
echo "== compare_arms at $(git rev-parse --short HEAD)  $(date -Is)"
EXPECTED=(--expected-failure "test_results_notebook[neonatal]")

compare() {
    local a=$1 b=$2 mode=$3
    local report=$OUT/$a-vs-$b.md
    .venv/bin/python src/vivarium_gates_mncnh/tools/verification/compare_arms.py \
        "$R/arms/$a/arm.json" "$R/arms/$b/arm.json" $mode "${EXPECTED[@]}" \
        --report "$report" > /dev/null
    echo "$a vs $b ($mode): exit $?  report $report"
}
compare s1 d --strict
compare s0 s1 ""
compare d-local d --strict
echo "== done $(date -Is)"
