#!/bin/bash
# MIC-7876: turn a clean checkout of MNCNH main 329c8002f into the S0 tree.
#
# S0 is main plus only the verification changes: commit A (the results notebooks'
# base-directory parameter and its harness wiring) and the verification-only files of
# commits B, E, F and G. Cherry-picking failed on the cluster: merging the notebooks
# (merge=jupyternotebook in .gitattributes) aborted with "add_cacheinfo failed to
# refresh" (Slurm job 16527672). So this applies the same changes as patches and checked
# text edits, and fails loudly at the first step that does not apply.
#
# Usage: prepare_s0.sh CLONE
set -euo pipefail
C=$1
BRANCH=pnast/mic-7876/dagger-pipeline
A=8f5334a
G=1e26969
cd "$C"
if [ "$(git rev-parse --short=9 HEAD)" != "329c8002f" ] || [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo "refusing: $C is not a clean checkout of 329c8002f" >&2; exit 1
fi
git fetch -q origin "$BRANCH"

# Commit A, notebooks: a parameters cell and the base_results_dir cell, per notebook.
git diff "$A^" "$A" -- tests/model_notebooks/results/ > /tmp/mic7876-a-notebooks.$$.patch
git apply --check /tmp/mic7876-a-notebooks.$$.patch
git apply /tmp/mic7876-a-notebooks.$$.patch
rm -f /tmp/mic7876-a-notebooks.$$.patch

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

# Commits B, E, F and G: the verification-only files, at their state in G.
git diff "$A" "$G" -- \
    src/vivarium_gates_mncnh/model_specifications/branches/verification.yaml \
    src/vivarium_gates_mncnh/model_specifications/verification \
    src/vivarium_gates_mncnh/tools/verification/__init__.py \
    src/vivarium_gates_mncnh/tools/verification/results_view.py \
    > /tmp/mic7876-bg.$$.patch
git apply --check /tmp/mic7876-bg.$$.patch
git apply /tmp/mic7876-bg.$$.patch
rm -f /tmp/mic7876-bg.$$.patch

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

git add -A tests/model_notebooks src/vivarium_gates_mncnh/model_specifications src/vivarium_gates_mncnh/tools/verification
git -c user.name=mic7876 -c user.email=mic7876@invalid commit -q -m \
    "MIC-7876 S0: main 329c8002f plus the verification changes of $A and $G"
git status --porcelain --untracked-files=no | grep . && { echo "tree not clean" >&2; exit 1; }
git log --oneline -2
git diff --stat HEAD~1 HEAD
