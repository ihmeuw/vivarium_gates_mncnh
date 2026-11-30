"""Run compare_arms' notebook and specification checks on local copies of the arms.

Diagnostic for MIC-7876 G4: the normalisers are built from the cluster paths (as the
notebooks print them), while the notebooks and specifications are read from local copies.

Usage: python local_notebook_check.py COPY_ROOT
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import compare_arms as ca  # noqa: E402

COPY = Path(sys.argv[1])
R = "/mnt/share/scratch/users/pnast/mic-7876"
MANIFESTS = {
    "s0": "arms/s0/view.json",
    "s1": "arms/s1/view.json",
    "d": "arms/d/root/verification/results_view.json",
    "d-local": "arms/d-local/root/verification/results_view.json",
}


def arm(name):
    spec = json.loads((COPY / f"arms/{name}/arm.json").read_text())
    manifest = json.loads((COPY / MANIFESTS[name]).read_text())
    executed = Path(spec["executed_notebooks"])
    result = ca.Arm(
        name=name,
        view_manifest=Path(spec["view_manifest"]),
        junit=Path(spec["junit"]),
        executed_notebooks=COPY / executed.relative_to(R),
        started_at=datetime.fromisoformat(spec["started_at"]),
        clone_root=executed.parents[3],
    )
    result.view = manifest["view"]
    result.locations = {loc: Path(p) for loc, p in manifest["locations"].items()}
    result.links = manifest.get("links", {})
    specs = {
        loc: ca.load_yaml(COPY / "spec-root" / str(p).lstrip("/") / "model_specification.yaml")
        for loc, p in result.locations.items()
    }
    return result, specs


for a_name, b_name in [("s1", "d"), ("s0", "s1"), ("d-local", "d")]:
    (a, a_specs), (b, b_specs) = arm(a_name), arm(b_name)
    normalisers = {a.name: ca.build_normaliser(a, a_specs), b.name: ca.build_normaliser(b, b_specs)}
    print(f"=== {a_name} against {b_name}")
    for location in sorted(a.locations):
        pa = normalisers[a.name].value(a_specs[location])
        pb = normalisers[b.name].value(b_specs[location])
        diff = ca.diff_values(pa, pb, a.name, b.name)
        print(f"  model_specification {location}: {len(diff)} differences", *diff[:3], sep="\n    ")
    for result in ca.check_notebooks(a, b, normalisers):
        print(f"  {'PASS' if result.passed else 'FAIL'} {result.item}: {result.reason}")
        for detail in result.details[:12]:
            print("     ", detail[:330])
