#!/bin/bash
# MIC-7876 Option 4: turn a clean checkout of MNCNH main into the S0 tree.
#
# S0 is main plus only the verification changes:
# - commit A (8f5334a): the results notebooks' base-directory parameter and its harness
#   wiring. Cherry-picking it failed on the cluster in Option 1: merging the notebooks
#   (merge=jupyternotebook in .gitattributes) aborted with "add_cacheinfo failed to
#   refresh" (Slurm job 16527672). So the notebook change is applied as a patch and the
#   harness change as a checked text edit.
# - the verification YAMLs, branch file and tools of the given branch commit;
# - the removal of the two generated files that the slice regenerates, as on the branch.
# The script stops at the first step that does not apply.
#
# Usage: prepare_s0.sh CLONE COMMIT
set -euo pipefail
C=$1
G=$2
MAIN=e3145fe
A=8f5334a
cd "$C"
if [ "$(git rev-parse --short=7 HEAD)" != "$MAIN" ] || [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "refusing: $C is not a clean checkout of $MAIN" >&2; exit 1
fi
git fetch -q origin pnast/mic-7876/dagger-pipeline

# Commit A, notebooks: a parameters cell and the base_results_dir cell, per notebook.
git diff "$A^" "$A" -- tests/model_notebooks/results/ | git apply --index

# Commit A, harness: main's file differs from the branch's around the import and at the
# NotebookTestRunner call (main passes environment_type="artifact"), so edit it directly.
python3 - <<'PY'
from pathlib import Path

p = Path("tests/model_notebooks/test_notebooks.py")
t = p.read_text()
assert t.count("import shlex\n") == 1 and "import os\n" not in t, "unexpected imports"
t = t.replace("import shlex\n", "import os\nimport shlex\n")
old = (
    '        pytest.skip("Test skipped: must be run on SLURM cluster")\n'
    "\n"
    "    runner = NotebookTestRunner(\n"
    "        notebook_path=notebook_path,\n"
    '        environment_type="artifact",\n'
    "    )\n"
)
# The same body appears in other test functions, so edit only test_results_notebook's.
head, sep, rest = t.partition("def test_results_notebook(")
assert sep and rest.find(old) != -1 and rest.find(old) < rest.find("\ndef "), (
    "unexpected test_results_notebook body"
)
new = (
    '        pytest.skip("Test skipped: must be run on SLURM cluster")\n'
    "\n"
    "    # A verification run points the notebooks at its own results view. Without the\n"
    "    # variable, the notebooks read the shared results folder as before.\n"
    '    results_base_dir = os.environ.get("MNCNH_RESULTS_BASE_DIR")\n'
    '    parameters = {"results_base_dir": results_base_dir} if results_base_dir else {}\n'
    "    runner = NotebookTestRunner(\n"
    "        parameters=parameters,\n"
    "        notebook_path=notebook_path,\n"
    '        environment_type="artifact",\n'
    "    )\n"
)
p.write_text(head + sep + rest.replace(old, new, 1))
PY

# The verification YAMLs, branch file and tools, at their state in the given commit.
git checkout "$G" -- verification/mic-7876/model_specifications verification/mic-7876/tools

# The generated files that the slice regenerates (see the branch's removal commit).
git rm -q src/vivarium_gates_mncnh/data/hemoglobin_effects/iv_iron_stillbirth_rrs.csv \
    src/vivarium_gates_mncnh/data/lbwsg_rr_caps/caps/ethiopia.csv

python3 - <<'PY'
import json
import subprocess

for name in ["facility_choice", "hemoglobin", "maternal", "neonatal",
             "neonatal_checks_validation_context"]:
    nb = json.load(open(f"tests/model_notebooks/results/{name}.ipynb"))
    tagged = [c for c in nb["cells"] if "parameters" in c.get("metadata", {}).get("tags", [])]
    assert len(tagged) == 1, name
print("parameters cell in all 5 notebooks")
PY

git add -A tests/model_notebooks verification/mic-7876
git -c user.name=mic7876 -c user.email=mic7876@invalid commit -q -m \
    "MIC-7876 S0: main $MAIN plus the verification changes of $A and $G"
git status --porcelain --untracked-files=no | grep . && { echo "tree not clean" >&2; exit 1; }
git log --oneline -2
git diff --stat HEAD~1 HEAD
