"""Tabulate, per simulation task and pair of arms, result equality against node hardware.

For each task of each arm this reads the twelve neonatal ``_sum`` and ``_sum_of_squares``
metrics and the host that psimulate logged for the task. The host's hardware model is its
Slurm node feature. Two tasks are in the same class when both ran on ``c6320`` nodes or
both ran on a newer model.

Usage: python tabulate_task_pairs.py ARMS_DIR   (the folder that holds <arm>/arm.json)
"""

import collections
import hashlib
import itertools
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import compare_arms as ca  # noqa: E402

ARMS = ["s0", "s1", "d", "d-local"]
OLDER = {"c6320", "r630"}
HOST = re.compile(r'\\"host\\": \\"([^\\]+)\\".*?\\"job_hash\\": \\"([0-9a-f]+)\\"')


def hardware_by_node() -> dict[str, str]:
    lines = subprocess.run(
        ["sinfo", "-N", "-h", "-o", "%N %f"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return {node: features.replace("archive,", "") for node, features in map(str.split, lines)}


def hosts_of(run: Path) -> dict[str, str]:
    summaries = list((run / "logs").glob("*/worker_logs/log_summary.csv"))
    if summaries:
        summary = pd.read_csv(summaries[0])
        return dict(zip(summary.job_hash, summary.host))
    hosts = {}
    for log in (run / "logs").glob("*/worker_logs/perf.*.log"):
        match = HOST.search(log.read_text()[:3000])
        if match:
            hosts[match.group(2)] = match.group(1)
    return hosts


def main() -> None:
    base, hardware, info = Path(sys.argv[1]), hardware_by_node(), {}
    for name in ARMS:
        arm = ca.load_arm(base / name / "arm.json")
        for location, run in arm.locations.items():
            hosts = hosts_of(run)
            metrics = sorted(
                p.name for p in (run / "results").iterdir() if p.is_dir() and "_sum" in p.name
            )
            for task in sorted(p.stem for p in (run / "results" / metrics[0]).glob("*.parquet")):
                digest = hashlib.md5()
                for metric in metrics:
                    frame = ca.canonical_frame(run / "results" / metric / f"{task}.parquet")
                    digest.update(frame.value.to_numpy().tobytes())
                info[name, location, task] = (digest.hexdigest(), hardware.get(hosts.get(task), "?"))
    for name in ARMS:
        counts = collections.Counter(hw for (arm, _, _), (_, hw) in info.items() if arm == name)
        print(f"{name}: tasks by hardware model {dict(sorted(counts.items()))}")
    for location in ("pakistan", "ethiopia"):
        for a, b in itertools.combinations(ARMS, 2):
            table = collections.Counter()
            for (name, loc, task), (digest, hw) in info.items():
                if name != a or loc != location:
                    continue
                other_digest, other_hw = info[b, loc, task]
                same_class = (hw in OLDER) == (other_hw in OLDER)
                table[
                    "same class" if same_class else "different class",
                    "equal" if digest == other_digest else "differ",
                ] += 1
            print(f"{location} {a} against {b}: {dict(sorted(table.items()))}")


if __name__ == "__main__":
    main()
