"""Print the model_specification.yaml path of every location run of the four arms."""

import json
from pathlib import Path

R = Path("/mnt/share/scratch/users/pnast/mic-7876/arms")
for manifest in ["s0/view.json", "s1/view.json", "d/root/verification/results_view.json",
                 "d-local/root/verification/results_view.json"]:
    for run in json.loads((R / manifest).read_text())["locations"].values():
        print(str(Path(run) / "model_specification.yaml").lstrip("/"))
