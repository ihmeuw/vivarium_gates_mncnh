"""Dump every differing executed-notebook cell between two arms, in full, after normalising.

Diagnostic for MIC-7876 G4. Uses compare_arms' own normalisation (via
local_notebook_check.arm) so that what remains is exactly what check 6 reports.

Usage: python dump_cell_diffs.py COPY_ROOT ARM_A ARM_B OUT_DIR
"""

import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.argv, args = sys.argv[:2], sys.argv[2:]
import local_notebook_check as lc  # noqa: E402  (runs its own report on import; ignored)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_arms as ca  # noqa: E402

a_name, b_name, out_dir = args
out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
(a, a_specs), (b, b_specs) = lc.arm(a_name), lc.arm(b_name)
norm_a, norm_b = ca.build_normaliser(a, a_specs), ca.build_normaliser(b, b_specs)
for notebook in sorted(p.name for p in a.executed_notebooks.glob("*.ipynb")):
    cells_a = ca._notebook_cells(a.executed_notebooks / notebook, norm_a)
    cells_b = ca._notebook_cells(b.executed_notebooks / notebook, norm_b)
    lines = [f"# {notebook}: {a_name} against {b_name}\n"]
    for index, (cell_a, cell_b) in enumerate(zip(cells_a, cells_b)):
        for part, text_a, text_b in (("source", cell_a[0], cell_b[0]), ("outputs", cell_a[1], cell_b[1])):
            if text_a != text_b:
                lines.append(f"\n## cell {index} {part}\n")
                lines.extend(
                    difflib.unified_diff(
                        text_a.splitlines(keepends=True), text_b.splitlines(keepends=True),
                        a_name, b_name, n=1,
                    )
                )
    (out / f"{notebook}.diff").write_text("".join(lines))
    print(notebook, sum(1 for line in lines if line.startswith("## cell")), "differing parts")
