"""Print the comparison that neonatal.ipynb cell 58 asserts, for one arm's results view.

Read-only diagnostic for MIC-7876. It executes the source notebook's code cells up to
the failing cell in one namespace (with results_base_dir injected after the parameters
cell), then prints the per-group means instead of asserting.

Usage: python diagnose_neonatal_cell58.py CLONE_ROOT VIEW_DIR
"""

import json
import sys
from pathlib import Path

import pandas as pd

clone, view = Path(sys.argv[1]), sys.argv[2]
notebook = json.loads((clone / "tests/model_notebooks/results/neonatal.ipynb").read_text())

target = None
for index, cell in enumerate(notebook["cells"]):
    if "child_age_group']).mean() <" in "".join(cell["source"]):
        target = index
        break
assert target is not None, "cell 58 not found"

namespace = {"display": print, "__name__": "__main__"}
for index, cell in enumerate(notebook["cells"][:target]):
    if cell["cell_type"] != "code":
        continue
    source = "".join(cell["source"])
    lines = [line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))]
    exec(compile("\n".join(lines), f"cell {index}", "exec"), namespace)
    if "parameters" in cell.get("metadata", {}).get("tags", []):
        namespace["results_base_dir"] = view

keys = ["location", "child_sex", "child_age_group"]
mms = namespace["other_causes_csmrisk_mms_scaleup"].groupby(keys).mean()
base = namespace["other_causes_csmrisk"].groupby(keys).mean()
table = pd.DataFrame({"mms_scaleup": mms, "baseline": base})
table["relative_difference"] = (table.mms_scaleup - table.baseline) / table.baseline
table["mms_lower"] = table.mms_scaleup < table.baseline
pd.set_option("display.width", 200)
print(
    f"cell {target}: groups where MMS is not lower: {(~table.mms_lower).sum()} of {len(table)}"
)
print(table.sort_values("relative_difference", ascending=False).to_string())
