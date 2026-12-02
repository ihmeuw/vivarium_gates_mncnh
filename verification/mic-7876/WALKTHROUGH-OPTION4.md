# MIC-7876 Option 4: a one-location slice through data generation and simulation

This document continues `WALKTHROUGH.md`, which covers Option 1 (the simulation and test
half). It uses the same conventions. Paths that start with `O/` are under the scratch
folder of Option 4, `/mnt/share/scratch/users/pnast/mic-7876/option4`.

## Contents

- [Summary](#summary)
- [Scope and arms](#scope-and-arms)
- [The slice](#the-slice)
- [Changes to the model code](#changes-to-the-model-code)
- [Verification design](#verification-design)
- [Results](#results)
- [The hardware effect](#the-hardware-effect)
- [Run history](#run-history)
- [Findings and open items](#findings-and-open-items)
- [Reproducing the runs](#reproducing-the-runs)
- [Appendix](#appendix)

## Summary

Option 4 asks whether a dagger pipeline gives the same results as the status-quo YAML
workflow when the run includes data generation. The slice generates the data for
Ethiopia, builds the Ethiopia artifact from it, and simulates on the new artifact. Every
psimulate run in the dagger arm, including the two LBWSG PAF simulations, is a stock
simulation step.

The result for the orchestrator comparison, arm S1 (YAML workflow) against arm D (dagger
pipeline through the Jobmon bridge), is:

| Compared | Result |
| --- | --- |
| The five generated files | Equal. |
| The new Ethiopia artifact | Equal in all 141 keys. |
| Simulation results | All 9,920 result files are present and fresh. 100 of 124 metrics are equal in every file. The other 24 are sums of floating-point numbers. |
| The 24 summed metrics | Equal in every task where both arms ran the task on the same hardware class (41 of 160 tasks). Different by at most 1.01e-12 relative in the other 119 tasks. |
| Tests | The same five tests ran. Four passed in both arms, and `test_results_notebook[neonatal]` failed in both arms in the same cell, as in Option 1. |
| Executed notebooks and specification files | Equal after normalisation. |

The differences in the summed metrics do not come from the orchestrator. They follow the
hardware model of the compute node that ran each simulation task, with no exception in
1,520 pairs of tasks. [The hardware effect](#the-hardware-effect) gives the evidence and a
minimal example that reproduces it without the model.

With a relative tolerance of 1e-11 on floating-point result values, the strict comparison
of S1 against D passes with no failed item. Patrick Nast accepted that tolerance on
2026-12-01. He also noted that a fixed tolerance is arbitrary when many one-ULP
differences add up. For that reason this document gives the exact result first, and
reports the tolerance as the observed size of the hardware effect, not as a criterion.

## Scope and arms

The scope is G0 decision 1 of Option 4: the IV iron stillbirth RRs, the LBWSG RR caps,
the LBWSG PAF chain and the artifact, all for Ethiopia, then 80 simulations on the new
artifact. The three hemoglobin steps that run per draw stay frozen: their committed
outputs are inputs. Pakistan is simulated on the frozen artifact
`emotive_with_live_hemoglobin_sd/pakistan.hdf`, only so that the five results notebooks
run in every arm.

| Arm | Code | Runner | Slurm job | Elapsed |
| --- | --- | --- | --- | --- |
| S0 | `main` e3145fe plus the verification files of 4562f04 | YAML runner of vivarium-cluster-tools 4.10, two conda environments | 16660450 | 1 h 48 min |
| S1 | the branch at 4562f04 | YAML runner of vivarium-dagger 663016de1 | 16660449 | 1 h 50 min |
| D | the branch at 75e9a60 | dagger pipeline through the Jobmon bridge | 16658870 | 1 h 44 min |
| d-local | the branch at 75e9a60 | the same pipeline with `--local` | 16614729 | 1 h 8 min |

Commits 75e9a60 and 4562f04 differ only in the S workflow YAMLs and `cluster/run_arm.sh`,
so the model code is the same in S1, D and d-local. All four arms ran with
vivarium-dagger or vivarium-cluster-tools as pinned at that time. The branch has since
moved its dagger pin (see [Findings and open items](#findings-and-open-items)).

## The slice

### Arm D

`pipelines/slice_verification.py` has 15 steps:

| Step | Kind | What it does |
| --- | --- | --- |
| `check_clean_working_tree` | command | The status quo's guard. |
| `stillbirth` | command | The IV iron stillbirth RRs, written to the output root with `-o`. |
| `caps[ethiopia]` | command | The LBWSG RR caps, with `-o`. |
| `paf_initial_artifact[ethiopia]` | command | The first artifact of the PAF chain. |
| `paf_enn[ethiopia]` | simulation | The early neonatal PAF simulation, 20 simulations. |
| `paf_enn_results[ethiopia]` | command | Collects that run's results into two parquet files. |
| `paf_enn_artifact[ethiopia]` | command | A copy of the first artifact with the two PAF keys built again. |
| `paf_lnn[ethiopia]` | simulation | The late neonatal PAF simulation, 20 simulations. |
| `paf_lnn_results[ethiopia]` | command | Collects the PAFs and the preterm prevalence. |
| `paf_final_artifact[ethiopia]` | command | The status quo's fifth PAF phase. Nothing reads its output. |
| `artifact[ethiopia]` | command | The full build from the generated files. |
| `simulation[ethiopia]` | simulation | 80 simulations on the new artifact. |
| `simulation[pakistan]` | simulation | 80 simulations on the frozen artifact. |
| `results_view`, `results_tests` | command | As in Option 1. |

Three points differ from the plan in the Option 4 proposal:

- The status quo's last step, `yes y | make_artifacts`, deletes the artifact that the PAF
  chain built and builds it again in full. Arm D therefore has the full build
  `artifact[ethiopia]`, and the simulation runs on it.
- The first artifact of the PAF chain is built before any PAF simulation. It reads the
  committed Ethiopia PAF and preterm prevalence files from the source tree, as the
  status quo does. So those three files stay committed, and only two of the five files
  named in G0 decision 3 are removed (commit 807351c). The comparison checks the
  freshness of all five generated files in every arm.
- `make_artifacts` reads two files under `/snfs1` (`data/loader.py`,
  `load_probability_bemonc` and `load_ifa_coverage`), so every artifact step asks for an
  archive node.

### Arms S0 and S1

Each S arm runs two workflow YAMLs in order, `workflow_slice_<arm>_data.yaml` and
`workflow_slice_<arm>_simulation.yaml`. The status quo has the same two workflows,
`artifact_workflow.yaml` and `workflow_config.yaml`. One workflow is not possible: the
YAML runner checks at its start that every simulation's artifact exists.

The data workflow is `artifact_workflow.yaml` reduced to Ethiopia, without the hemoglobin
per-draw steps. It differs from the status quo in two resource values. `lbwsg_pafs` has 6
hours and not 1, and `make_artifacts` has 10 GB, 3 hours and an archive node, because it
builds one location in its own process. The simulation workflow has no guard step,
because the data steps change tracked files in the source tree.

The S arms run `run_paf_sim.py` unchanged. It keeps psimulate's output in a temporary
folder under `/mnt/team/.../vivarium_gates_mncnh/data/paf_sim_results` and charges
`proj_simscience_prod`. Patrick Nast accepted the temporary folder on 2026-12-01.
`cluster/run_arm.sh` refuses the S arms without `--accept-team-paf-folder`.

## Changes to the model code

| Commit | Change |
| --- | --- |
| 8c9d912 | `make_artifacts --yes` answers the overwrite prompts. |
| 817672a | `make_artifacts --caps-dir`, `--pafs-dir`, `--preterm-dir` and `--stillbirth-rrs` name the generated inputs of a single-location build. |
| a543977 | The IV iron stillbirth script takes `-o`. |
| 75e9a60 | `data/extra_gbd.py` imports `base_data` again. See [Run history](#run-history). |
| af0427b | `tools/collect_paf_results.py` applies the status quo's `move_results` to a copy of a PAF simulation's metric folders. It is the step that follows each PAF simulation step. |

## Verification design

`tools/compare_data.py` is new. It compares the generated files as sorted tables and the
two artifacts key by key through `vivarium.artifact.Artifact`. It checks that each file
and each artifact exists and is newer than the arm's start. With `--reference`, it also
compares each arm's artifact with a reference artifact, which never fails the run.

`tools/compare_arms.py` has three additions (commit 1634d03):

- `--rtol` accepts a relative difference in floating-point result values. Every other
  column is compared exactly.
- An arm names its own artifact in its arm file, and the path is replaced with
  `<ARTIFACT>`.
- A log record that repeats a GBD worker's standard error is removed from notebook
  outputs. The worker sometimes prints an error while it exits, so the record appears in
  some executions only.

`cluster/run_arm.sh` runs any arm at a commit given on the command line. Before it
starts, it checks that every output path is under `O/`. `cluster/compare.sh` runs both
comparison scripts for the three pairs of arms.

## Results

The reports are in `evidence/option4/comparison/`.

### S1 against D

| Report | Mode | Result |
| --- | --- | --- |
| `s1-vs-d-data.md` | strict, exact | PASS. Five generated files equal, 141 of 141 artifact keys equal. |
| `s1-vs-d-rtol-1e-11.md` | strict, rtol 1e-11 | PASS. No failed item. |
| `s1-vs-d-rtol-1e-12.md` | strict, rtol 1e-12 | FAIL on one result file of 9,920: `pakistan/neonatal_impossible_csmrisk_sum_of_squares`, at 1.01e-12 relative. |

Without a tolerance, 24 of the 124 metrics differ in some files. All 24 are neonatal
`_sum` and `_sum_of_squares` metrics. They differ in Pakistan too, where both arms read
the same frozen artifact. Per task, the twelve summed metrics of each location are equal
in every task that both arms ran on the same hardware class, and they differ in every
other task:

| Location | Same class, equal | Same class, differ | Different class, equal | Different class, differ |
| --- | --- | --- | --- | --- |
| Ethiopia | 29 | 0 | 0 | 51 |
| Pakistan | 12 | 0 | 0 | 68 |

### S0 against S1

This comparison is in report mode, because the two arms have different library versions.

- Generated data (`s0-vs-s1-data.md`): the stillbirth RRs are equal. The caps differ by
  up to 1.3e-5 relative, and the PAF and preterm prevalence files by 3e-16 at most. Of
  the 141 artifact keys, 39 differ, all at 1e-13 relative or less except the RR
  interpolator, which holds pickled objects that the tool compares as text.
- Simulations and tests (`s0-vs-s1-rtol-1e-11.md`): result files and specification files
  pass at rtol 1e-11. The five notebooks differ, as they did in Option 1.

Both arms ran the caps step on `c6320` nodes, so the caps difference between them is not
the hardware effect. Its cause is not established. The library versions are the
remaining difference between the arms.

### d-local against D

`d-local-vs-d-data.md` shows that the caps differ by up to 0.22 % relative, in 31 % of
the values. The capped RR key of the artifact differs with them, and so do the Ethiopia
simulations (at most 1.5e-9 relative in the results). d-local ran the caps step on an
`sr630v3` node and D ran it on a `c6320` node. A separate caps run on an `sr630v3` node
with one core reproduced the d-local caps exactly (Slurm 16847430), so the caps follow
the hardware.

### The new artifact against the reference

Each data report also compares the arm's new Ethiopia artifact with
`emotive_with_live_hemoglobin_sd/ethiopia.hdf`, which was built with `main`'s
environments. The S0 artifact differs from it in 5 of 141 keys. The artifacts of the
branch arms differ from it in 40 or 41 keys, all at 1e-13 relative or less except the
two LBWSG PAF keys (4e-10) and the RR interpolator. This comparison is a sanity
reference and not an equivalence criterion.

## The hardware effect

The same code with the same inputs gives different last bits on `c6320` nodes (Xeon
E5-2660 v4, no AVX-512) than on `r650xs` and `sr630v3` nodes (Xeon Gold, AVX-512).

**In the model runs.** `evidence/option4/hardware/tabulate_task_pairs.py` reads the host
that psimulate logged for each task and the node's Slurm feature. Its output is
`task-pairs.txt`. On Pakistan, where every arm reads the same artifact, the six pairs of
arms give 180 pairs of tasks on the same class, all equal, and 300 pairs on different
classes, all different. In Option 1 every task of every arm ran on `c6320` nodes, which
is why Option 1 passed without a tolerance (960 pairs, all equal).

**In a minimal example.** `evidence/option4/hardware/probe.py` applies thirteen numpy
operations to seeded random arrays and prints a hash of each result. It ran from one
environment on the three hardware models, with `sbatch -C <model>`.

| Operation | `r650xs` and `sr630v3` against `c6320` | `sr630v3` with both switches against `c6320` |
| --- | --- | --- |
| `exp`, `log`, `log1p`, `expm1`, `power` | differ | equal |
| `dot`, matrix multiplication | differ | equal |
| `sqrt`, arithmetic, `sum`, `cumsum` | equal | equal |

The two switches are `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`, which
turns off numpy's AVX-512 code paths, and `OPENBLAS_CORETYPE=Haswell`, which selects the
older BLAS kernel. With both, the newer node gives the `c6320` bits for all thirteen
operations. One elementwise call changes 0.35 % to 8.6 % of a million values, each by
one unit in the last place. A dot product of a million terms differs by 1.7e-14
relative.

**What follows for a tolerance.** The size of the difference in a sum grows with the
number of terms, so no fixed tolerance is right in general. An optimiser can amplify the
difference much further, as the caps show. A count does not change unless a value
crosses a threshold. No count changed in these runs, but nothing prevents it. The clean
test of an orchestrator therefore runs both arms on one hardware class and compares
exactly. The pairs of tasks that met that condition here were all equal.

## Run history

| Slurm job | Arm | Outcome |
| --- | --- | --- |
| 16606771 | d-local, first run | Failed at `paf_initial_artifact[ethiopia]` with `NameError: name 'base_data' is not defined` in `data/extra_gbd.py`. Kept as `O/arms/d-local-failed-1`. |
| 16614729 | d-local | 14 of 15 steps passed. `results_tests` failed on the expected neonatal test. |
| 16658869 | S1, first run | Stopped at once: the YAML runner found no artifact for `run_simulation_ethiopia`. Kept as `O/arms/s1-failed-1`. |
| 16658870 | D | As d-local. Jobmon ran `stillbirth` twice (see below). |
| 16660449, 16660450 | S1, S0 | Every task passed except the tests, which failed on the expected neonatal test. |
| 16847430 | caps on `sr630v3`, one core | Completed in 17 minutes. |

The `NameError` is not a slice problem. PR #425 on `main` calls
`base_data.get_modelable_entity_draws` and `base_data.get_machinery_estimates`. PR #424
had removed that import, and the merge of `main` into #424 kept the calls without it.
Commit 75e9a60 imports `base_data` again and sends the PAF pull through the file's own
`_get_machinery_estimates`.

In arm D the first attempt of `stillbirth` ran into its 30-minute limit on a `c6320`
node (Slurm 16660203, TIMEOUT), and Jobmon ran it again (Slurm 16663874, completed in 29
minutes 34 seconds). The limit is the status quo's. In S1 the same step took 25 minutes.

Step times in arm D, from Slurm: `caps` 44 min, `stillbirth` 30 min, each full artifact
build 4 to 6 min, each key replacement about 30 s, each PAF simulation 2 to 4 min,
`simulation[ethiopia]` 4 min, `simulation[pakistan]` 6 min, the tests 5 min. The caps
step took 17 minutes on an `sr630v3` node.

## Findings and open items

For the MNCNH team:

- PR #424's head lacks the `base_data` import (above). Commit 75e9a60 is the fix on this
  branch.
- The 30-minute limit of the stillbirth step is too short on `c6320` nodes.
- `artifact_workflow.yaml` runs the fifth PAF phase and then discards its artifact in
  the last step, which builds the artifact again in full.
- `run_paf_sim_step.py` writes to a fixed folder under `/mnt/team` and has no option to
  write elsewhere.
- Results differ in the last digits between hardware classes. The caps differ in the
  third digit.

For this verification:

- The dagger pin has moved since the runs, from 663016de1 to e47556826. The newer
  version runs step commands under `bash` with `pipefail`. It gives each bridged step
  two Jobmon attempts by default, as 663016de1 did; the pin between them, 290d51fd7,
  gave one, and with one attempt arm D would have failed at `stillbirth`. The arms were
  not rerun on the newer version.
- The cause of the caps difference between S0 and S1 is not established.
- Not covered: the three hemoglobin per-draw steps, the other two locations, and a run
  at full scale.

## Reproducing the runs

```
cd verification/mic-7876/cluster
sbatch build_s0.sh
sbatch -J mic7876-d-local -c 4 --mem=24G -C archive run_arm.sh d-local <commit>
sbatch run_arm.sh s1 <commit> --accept-team-paf-folder
sbatch run_arm.sh d  <commit>
sbatch run_arm.sh s0 <commit> --accept-team-paf-folder
```

Run the arms one after another, and S1 and D close together, because the data steps pull
live GBD data. Then, from the root of a branch clone with its `.venv`:

```
bash verification/mic-7876/cluster/compare.sh --rtol 1e-11 \
    --expected-failure 'test_results_notebook[neonatal]'
```

To compare exactly, add one Slurm feature to every job of every arm, so that all tasks
run on one hardware class. This was not done for these runs.

## Appendix

### Branch commits of Option 4

| Commit | Content |
| --- | --- |
| 807351c | Remove two generated files that the slice regenerates |
| b83e6f3 | The arm D slice definition |
| baa1449, 4562f04 | The S workflow YAMLs, then their split into data and simulation |
| ce23d6b | `compare_data.py` |
| 73cb6a0 | The S0 scripts for `main` e3145fe |
| b47341a | `run_arm.sh` and `compare.sh` |
| 75e9a60 | The `base_data` import |
| 1634d03 | The tolerance and two normalisations in `compare_arms.py` |

### Evidence files

| File | Content |
| --- | --- |
| `evidence/option4/comparison/*-data.md` | Generated files and artifacts, for the three pairs of arms |
| `evidence/option4/comparison/s1-vs-d-rtol-*.md`, `s0-vs-s1-rtol-1e-11.md` | Simulations and tests, with a tolerance |
| `evidence/option4/hardware/probe.py`, `dump.py` | The minimal example |
| `evidence/option4/hardware/tabulate_task_pairs.py`, `task-pairs.txt` | Result equality against node hardware, per task |

The reports of the exact comparison of simulations and tests are about 600 KB each and
are not committed. They are in `O/compare/`.
