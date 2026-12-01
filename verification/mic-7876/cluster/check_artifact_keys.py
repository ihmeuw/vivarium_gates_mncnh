"""List MNCNH artifact folders and whether each holds the keys the current model loads.

Read-only. Run on the cluster with the branch .venv, from the branch clone, so that the
model spec that is read is the branch's.
"""

import datetime
import sys
from pathlib import Path

import yaml
from vivarium.artifact import Artifact

ROOT = Path("/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/artifacts")
NEEDED = "risk_effect.hemorrhage_hemoglobin_shift.pph_shift_0_6w"

spec = yaml.safe_load(
    Path("src/vivarium_gates_mncnh/model_specifications/model_spec.yaml").read_text()
)
print(
    "model_spec.yaml artifact_path:", spec["configuration"]["input_data"].get("artifact_path")
)

folders = (
    [ROOT / name for name in sys.argv[1:]]
    if sys.argv[1:]
    else sorted(ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:15]
)
for folder in folders:
    if not folder.is_dir():
        continue
    row = [folder.name]
    for location in ("ethiopia", "pakistan"):
        path = folder / f"{location}.hdf"
        if not path.exists():
            row.append(f"{location}: -")
            continue
        mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
        try:
            keys = set(Artifact(str(path)).keys)
            row.append(f"{location}: {mtime} has_key={NEEDED in keys} n_keys={len(keys)}")
        except Exception as error:  # report and continue; this is a survey
            row.append(f"{location}: {mtime} unreadable ({type(error).__name__})")
    print(" | ".join(row))
sys.stdout.flush()
