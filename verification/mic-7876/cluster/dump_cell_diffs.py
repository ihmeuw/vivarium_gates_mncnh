"""Dump every differing executed-notebook cell between two arms, in full, after normalising.

A diagnostic for a failed check 6 of compare_arms.py, which reports only the first
differing line of each cell. This script uses compare_arms' own normalisation, so what
it writes is exactly what check 6 compares.

Usage: python dump_cell_diffs.py ARM_A.json ARM_B.json OUT_DIR
"""

import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_arms as ca  # noqa: E402

out = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
arms = [ca.load_arm(Path(arm_file)) for arm_file in sys.argv[1:3]]
normalisers = [
    ca.build_normaliser(
        arm, {loc: ca._read_specification(run) for loc, run in arm.locations.items()}
    )
    for arm in arms
]
(a, b), (norm_a, norm_b) = arms, normalisers
for notebook in sorted(path.name for path in a.executed_notebooks.glob("*.ipynb")):
    cells_a = ca._notebook_cells(a.executed_notebooks / notebook, norm_a)
    cells_b = ca._notebook_cells(b.executed_notebooks / notebook, norm_b)
    lines = [f"# {notebook}: {a.name} against {b.name}\n"]
    for index, (cell_a, cell_b) in enumerate(zip(cells_a, cells_b)):
        for part, text_a, text_b in zip(("source", "outputs"), cell_a, cell_b):
            if text_a != text_b:
                lines.append(f"\n## cell {index} {part}\n")
                lines.extend(
                    difflib.unified_diff(
                        text_a.splitlines(keepends=True),
                        text_b.splitlines(keepends=True),
                        a.name,
                        b.name,
                        n=1,
                    )
                )
    (out / f"{notebook}.diff").write_text("".join(lines))
    print(notebook, sum(1 for line in lines if line.startswith("## cell")), "differing parts")
