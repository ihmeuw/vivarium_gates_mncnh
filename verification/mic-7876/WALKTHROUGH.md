# MIC-7876: MNCNH on vivarium-dagger, verified against the status quo

This walkthrough explains how a vivarium-dagger pipeline for MNCNH was built on the
branch `pnast/mic-7876/dagger-pipeline`, and how it was shown to do the same work as a
status-quo run of the MNCNH machinery. It is written for the MNCNH team and for whoever
continues the dagger work, and it gives enough detail to reproduce every run.

## Contents

1. [Summary](#summary)
2. [The status-quo machinery](#the-status-quo-machinery)
3. [Environments and pins](#environments-and-pins)
4. [The dagger pipeline definition](#the-dagger-pipeline-definition)
5. [Verification design](#verification-design)
6. [Reproducing the runs](#reproducing-the-runs)
7. [Run history](#run-history)
8. [Results](#results)
9. [Findings and open items](#findings-and-open-items)
10. [Appendix](#appendix)

### Conventions used in this document

- The four arms are S0 (the status quo), S1 (the branch run by the YAML runner), D (the
  branch run by the dagger Python pipeline through the Jobmon bridge) and d-local (the
  same pipeline as D, run with `dagger run --local`). [The arms](#the-arms) defines them.
  The Jobmon bridge is the dagger backend that submits each pipeline step to the cluster
  as one Jobmon task. With `--local`, dagger runs every step as a local process inside
  the current Slurm allocation instead.
- Paths that start with `R/` are under the scratch root of the work,
  `/mnt/share/scratch/users/pnast/mic-7876`. In shell code the same root is `$R`. Paths
  that start with `cluster/` or `evidence/` are under `verification/mic-7876/`. Other
  relative paths are relative to the repository root.
- This document names the Option 1 scripts `run_s0.sh`, `run_s1.sh`, `run_d_bridge.sh`,
  `run_d_local.sh`, `run_compare.sh`, `local_notebook_check.py` and `list_specs.py` in
  `cluster/`. They are not at the head of the branch. Read them at commit c4eeee9, for
  example with `git show c4eeee9:verification/mic-7876/cluster/run_s1.sh`.
- "The record" is the working log of the ticket: the scoping proposal, the decisions at
  each gate and the run notes. It is kept outside the repository, so the facts that this
  document takes from it are restated here.
- The work was divided into phases with a review gate (G0 to G4) between them.
  [Gates and phases](#gates-and-phases) lists what each gate decided.
- "The laptop" is the development workstation where the branch was written and first
  tested. It cannot read the artifacts under `/mnt/team`, so every check that needs them
  ran on the cluster.
- During the work, the branch commits from 8f5334a to f671e62 were named with the
  letters A to J. This document gives the SHA, and adds the letter where the record or a
  script uses it. The [branch commits](#branch-commits) table in the Appendix maps them.
- Cell numbers are 0-based indexes. The comparison reports and the failure messages give
  indexes in the executed notebook, which differ from those in the source notebook on
  the branch. papermill always adds the injected-parameters cell, so in a notebook that
  passes, the executed index is the source index plus 1. In a notebook that fails,
  papermill also adds an error banner at the top and an error marker before the failing
  cell, so the failing cell's executed index is its source index plus 3. Where this
  document gives an executed index, it also gives the source index. For example, the
  `neonatal.ipynb` cell 58 assertion is source index 55, which is why the diagnostic
  script prints "cell 55".
- All cluster runs took place on 2026-11-29 and were charged to `proj_simscience` on
  `all.q`. Times are US Pacific (-08:00).
- "Stock simulation step" means dagger's own `add_simulation_step`. "Results view" means
  the folder of links that `verification/mic-7876/tools/results_view.py` builds for the
  notebooks (see [The results view](#the-results-view)).

The verification files moved in commit 19f5ae2, after the runs. This document gives
each file at its current path, except where it describes what ran: the arms table, [Reproducing
the runs](#reproducing-the-runs), the run history and the commit list use the paths at
1e26969, where the runs took place. The moves were:

| At 1e26969 (the runs) | Now |
| --- | --- |
| `src/vivarium_gates_mncnh/model_specifications/branches/verification.yaml` | `verification/mic-7876/model_specifications/branches/verification.yaml` (unchanged) |
| `src/vivarium_gates_mncnh/model_specifications/verification/workflow_s0.yaml` and `workflow_s1.yaml` | `verification/mic-7876/model_specifications/` (only the paths they name changed) |
| `src/vivarium_gates_mncnh/tools/verification/results_view.py` and `compare_arms.py` | `verification/mic-7876/tools/` (unchanged) |
| `tests/test_verification_compare.py` | `verification/mic-7876/tests/test_compare_arms.py`, with `conftest.py` beside it |
| `src/vivarium_gates_mncnh/pipelines/verification.py` | `src/vivarium_gates_mncnh/pipelines/simulation.py` (the model's pipeline) and `verification/mic-7876/pipelines/simulation_verification.py` (arm D) |

## Summary

### What was asked

MIC-7876 is a sub-task of MIC-7699 and is linked to MIC-7768 and MIC-7801. Its job was
to build a pipeline for MNCNH with the Python API of vivarium-dagger, and to show that
the pipeline does the same work as MNCNH's status-quo run. The dagger version is the
tip of vivarium-suite's `epic/dagger-docs` at 663016de1. The status-quo baseline is
MNCNH `main` at 329c800.

Every psimulate simulation in the dagger pipeline is a stock simulation step, and this
rule applied to the whole design. No step runs an MNCNH script that starts psimulate
itself. The stock step runs `psimulate run` as its own command, and it owns the run
directory, the completeness check (`_SUCCESS`) and the staleness hashing, which is the
hash of a step's command and inputs that dagger uses to decide whether the step must run
again. That stock behavior is what this work verifies. [The model's
pipeline](#the-models-pipeline-pipelinessimulationpy) explains the rule in detail.

The work is on the branch `pnast/mic-7876/dagger-pipeline`. The branch starts from the
head of PR #424 (17337d6), which is the single-environment uv work replayed for `main`.
The branch takes vivarium-dagger, vivarium-cluster-tools and vivarium-psimulate from git
sources in `pyproject.toml`, so it must not merge to `main`.

### Scope: Option 1 at reduced scale

Four scopes were considered at the first gate (G0). The effort and cost figures were
estimates made during scoping, and they are guesses:

| Option | Scope | Effort | Cluster cost, 3 arms |
| --- | --- | --- | --- |
| 1 | The simulation and test half (`workflow_config.yaml`) at reduced scale | 1.5-2 weeks | about 50-60 core-hours |
| 2 | The data-generation half (`artifact_workflow.yaml`), with the phases of the PAF (population attributable fraction) calculation as stock steps | 3-5 weeks | 150-300 core-hours |
| 3 | Both halves chained, at full scale | 6-8 weeks | 3000+ core-hours |
| 4 | A one-location slice through both halves, with the PAF phases as stock steps and the hemoglobin per-draw steps frozen | 1.5-2 weeks after Option 1 | 100-250 core-hours |

The Option 1 estimate assumed 2 seeds and 3 scenarios; the final reduced run used 10
seeds and 4 scenarios. Patrick Nast decided on Option 1 first, then Option 4, with a gate
between them. The reasons given for that order were that Option 1 is the only option in
which exact equality is realistic and every difference can be explained, that it covers
the first simulation step through the Jobmon bridge (MIC-7801; that ticket was later
closed separately with a toy model, so D was the first real MNCNH model through the
bridge), and that a finished
Option 1 can be handed off while a half-finished Option 2 cannot. The proposal also
advised leaving Option 2 until dagger can declare folder outputs and the MNCNH scripts
accept an output directory. Patrick Nast also decided that the runs would be at reduced scale only, with no full-scale run.

Option 1 covers the simulation and test half of the status quo, which is
`workflow_config.yaml`: the clean-tree guard, one psimulate run per location, and the
pytest step that runs the five results notebooks. It does not cover the data-generation
half (`artifact_workflow.yaml`).

The reduced run is defined by
`verification/mic-7876/model_specifications/branches/verification.yaml`, a reduced
copy of `scenarios.yaml`: Ethiopia and Pakistan, input draws 115 and 60, 10 random seeds,
4 scenarios and a population of 20,000. That is 80 simulations per location and 160 per
arm. [The reduced run](#the-reduced-run) compares it with `scenarios.yaml` and gives the
reason for each choice.

### The arms

The comparison has three arms, S0, S1 and D, and a fourth run, d-local, that serves as
an extra comparison. The arms differ in the orchestrator, the environment, or both, and
they run the same model on the same inputs.

| Arm | Code | Environment | Orchestrator | Entry point |
| --- | --- | --- | --- | --- |
| S0 | `main` 329c800 plus the verification changes, committed as 9855486 by `verification/mic-7876/cluster/prepare_s0.sh` | `main`'s two conda environments (simulation and artifact), `R/envs/s0_simulation` and `R/envs/s0_artifact`, built by `main`'s own `make build-env`, with Jobmon held at 10.12.x (vivarium-cluster-tools 4.10.0, numpy 1.26.4) | the `dagger` YAML runner of vivarium-cluster-tools 4.10.0 | `src/vivarium_gates_mncnh/model_specifications/verification/workflow_s0.yaml` |
| S1 | the branch at 1e26969 | the clone's single `.venv`, built from `uv.lock` by `uv sync --locked` (vivarium-dagger 0.1.1.dev34+g663016de1, numpy 2.4.6) | the YAML runner of vivarium-dagger 663016de1 | `src/vivarium_gates_mncnh/model_specifications/verification/workflow_s1.yaml` |
| D | the branch at 1e26969 | the same kind of `.venv` as S1 | the dagger Python pipeline, `dagger run -c vivarium_gates_mncnh.pipelines.verification`, through the Jobmon bridge | `src/vivarium_gates_mncnh/pipelines/verification.py` |
| d-local | the branch at 5e1fffb | the same kind of `.venv` as S1 | the same pipeline as D, run with `dagger run --local` (every step in one Slurm allocation) | `src/vivarium_gates_mncnh/pipelines/verification.py` |

The code and entry points in the table are those at the commits that ran, in the
layout of 1e26969. [Conventions](#conventions-used-in-this-document) maps them to the
current paths.

Three pairs were compared:

- S1 against D, in strict mode. The two arms share the code and the environment, so they
  differ only in the orchestrator. Any difference between them is a failure.
- S0 against S1, in report mode. These arms differ in everything the branch changes: one
  environment in place of two, uv, vivarium-cluster-tools 5 with psimulate 1.0.x, numpy 2
  in place of numpy 1, pyarrow 26 in place of 25, and the code changes inherited from PR
  #424, such as routing GBD calls through `vivarium_gbd_access` (84dc0a9). A difference
  here is reported and must be traced to one of those changes. It is not a failure by
  itself.
- d-local against D, in strict mode. This checks that dagger gives the same outputs with
  `--local` as through the Jobmon bridge.

The d-local arm is the third `--local` run (Slurm job 16510118), at 5e1fffb. 5e1fffb is
two commits before 1e26969: fcb3749 changes only the comparison script and its test, and
1e26969 raises the memory request of `results_tests`. A `--local` run takes its memory
from its own allocation, which was already 16 GB, so the memory change did not apply to
it.

At the G1 gate Patrick Nast decided to bring the branch's vivarium patch releases up to
`main`'s (commit b1124e8), so that S0 and S1 run the same model packages. [Versions per
environment](#versions-per-environment) has the full table from the `pip freeze` of each
cluster environment, and names the packages that still differ.

The YAML runner in vivarium-dagger 663016de1, which S1 uses, also differs from the
vivarium-cluster-tools 4.10 runner, which S0 uses, in five small ways: the run-root
collision check, the check at parse time that psimulate is installed, the module path of
the psimulate worker, how a step inherits the project and queue, and dispatch by file
suffix.

### The result

The final comparison ran as Slurm job 16561896, with
`src/vivarium_gates_mncnh/tools/verification/compare_arms.py` at commit f671e62. Its
reports are in `verification/mic-7876/evidence/comparison/`. All three pairs exited 0.
[Results](#results) gives the arm runs, the full comparison table and the counts.

These results show three things:

- Arm D, the dagger Python pipeline with stock simulation steps run through the Jobmon
  bridge, produced the same simulation results, specifications and executed notebook
  outputs as arm S1, bit for bit. S1 is the same code run by the YAML runner.
- Arm D gave the same outputs when run with `--local` (the d-local arm).
- The status quo, S0 (`main` on vivarium-cluster-tools 4.10 and numpy 1.26.4), produced
  the same 9,920 result files as S1 (the branch on numpy 2.4.6 and dagger), bit for bit,
  and its specification files are equal to S1's after normalisation.

The S0 against S1 notebook differences are 47 cell parts across the five notebooks. All
of them were classified, and none is unexplained: 16 are source changes from the
branch's GBD rerouting (84dc0a9), 28 are log lines, and 3 are numpy 2's scalar repr of
equal values. An audit of the raw executed notebooks also found that every table, scalar
and plot image is byte-identical between S0 and S1. [The notebook
audit](#s0-against-s1-the-notebook-audit) has the details.

The test criterion that G0 set was that all five notebook tests pass in every arm. At
G3, Patrick Nast changed it: every results notebook passes in every arm, except
`neonatal.ipynb` cell 58, which must fail identically in all arms. At 2 draws that check
fails in one group of 8 (Pakistan, male, early neonatal, +0.09%). [Neonatal cell 58
diagnostic](#neonatal-cell-58-diagnostic) gives the numbers.

The runs also found a dagger problem that does not affect equivalence. vivarium-dagger
is in an alpha release, and this problem matters for it. In both bridge runs (Jobmon
workflows 660770 and 660797), the first attempt of `simulation[pakistan]` failed within
about 40 s, the Jobmon retry succeeded, and dagger reported the step as succeeded with
no record of the failed attempt. [The bridge silently retried
`simulation[pakistan]`](#the-bridge-silently-retried-simulationpakistan) describes it.

Patrick Nast accepted the comparison result as the Option 1 equivalence evidence at G4,
on 2026-11-30.

### What comes next

Option 4 is the next step, after its own scoping decision in the style of G0. It is a
one-location slice (Ethiopia) through both halves of the status quo. [Next step: Option
4](#next-step-option-4) describes it.

### Gates and phases

The plan divided the work into phases, with a gate between them at which Patrick Nast
reviewed the work and decided how to go on. The phases were:

1. Local work on the branch: merge `main`, point dagger at 663016de1, re-lock, and write
   a version table per arm.
2. Local work on the code: the pipeline definition, the verification commits and the
   comparison script, with `dagger show`, `preview` and `graph`, and tests of the
   comparison script.
3. Smoke runs at 1 draw, 1 seed and the baseline scenario only. This phase was dropped
   at G2.
4. The reduced equivalence runs of S0, S1 and D, and the comparison.
5. One full-scale location. This phase was dropped at G0.
6. The walkthrough, which is this document.
7. Option 4, after a separate decision.

| Gate | Date | What was reviewed | What Patrick Nast decided |
| --- | --- | --- | --- |
| G0 | 2026-11-29 | The scoping proposal | Option 1, then Option 4; arms S0, S1 and D; reduced scale only, with no full-scale run; pins based on PR #424's head; dagger at 663016de1 and Jobmon as it was, with two attempts; the equivalence criteria; the notebook parameter as a commit on the branch; a comparison script written for this work |
| G1 | 2026-11-29 | Phase 1: the branch, the lock and the version table | Approved the branch; upgraded four vivarium patch releases to `main`'s (b1124e8); approved pushing the branch and the cluster builds and smoke checks |
| G2 | 2026-11-29 | Phase 2: commits A, B, C and D | Approved the commits. Dropped the separate smoke runs of Phase 3, because at that scale the notebooks fail on the scenarios they need; the first cluster run became arm D with `--local` at the reduced scale (the d-local arm) |
| G3 | 2026-11-29 | The d-local runs | Approved Phase 4, the arm runs; amended the test criterion so that `neonatal.ipynb` cell 58 must fail identically in all arms |
| G4 | 2026-11-30 | The comparison reports | Accepted the comparison result as the Option 1 equivalence evidence; this walkthrough goes on the MNCNH branch; Option 4 comes next, after its own scoping decision |

Between gates, Patrick Nast also decided how to fix each failed run. [Run
history](#run-history) gives those decisions.

## The status-quo machinery

### The two YAML pipelines

MNCNH has two YAML pipelines in `src/vivarium_gates_mncnh/model_specifications/`. On
`main` both are run by the `dagger` console script from vivarium-cluster-tools 4.x. The
pin on `main` is `>=4.8.0,<5.0.0`, so the newest allowed release is 4.10.0, which is what
the S0 environments resolved to.

`artifact_workflow.yaml` is the data-generation half. It has ten steps, which run in
this order:

1. `check_clean_working_tree`, the clean-tree guard.
2. `hemoglobin_effects_birth`, the hemoglobin birth effects (shifts in LBWSG, the low
   birth weight and short gestation risk), fanned across draws by `parallel_runner.py`
   on 5 cores.
3. `hemoglobin_iv_iron_stillbirth`, the IV-iron stillbirth effects, in one task.
4. `hemoglobin_effects_sepsis`, the hemoglobin effects on neonatal sepsis, fanned across
   draws by `parallel_runner.py`.
5. `hgb_maternal_disorders_pafs`, the maternal-disorder PAFs.
6. to 8. `lbwsg_caps_ethiopia`, `lbwsg_caps_nigeria` and `lbwsg_caps_pakistan`, the
   LBWSG relative-risk caps, one step per location.
9. `lbwsg_pafs`, which runs `run_paf_sim.py`. That script runs five phases per location
   in order: initial artifact, early-neonatal PAF simulation, early-neonatal artifact,
   late-neonatal PAF simulation, and final artifact. On `main` the phases switch between
   the artifact and simulation environments.
10. `make_artifacts`, run as `bash -lc "yes y | make_artifacts -l all -o INSERT_VALID_DIRECTORY/"`.

This pipeline cannot run as committed. Its output directory and, on `main`, its two
environment paths are `INSERT_*` placeholders in a tracked file, and editing them makes
the clean-tree guard fail. Nearly every intermediate output is written into the git
source tree. The hemoglobin steps read the hard-coded model16.3 artifacts, and the
sepsis and PAF steps read the artifact that `model_spec.yaml` names (the `emotive`
artifacts). The pipeline therefore depends on artifacts from an earlier run of itself.
No end-to-end run of it is on record.

`workflow_config.yaml` is the simulation and test half, and it is the half that Option 1
reproduces. On `main` it has five steps, in a workflow called `test_pipeline` that
charges `proj_simscience` on `all.q`:

| Step | Type | Resources | What it does |
| --- | --- | --- | --- |
| `check_clean_working_tree` | python | 1 GB, 1 min | runs `src/vivarium_gates_mncnh/tools/check_working_tree.py` |
| `run_simulation_ethiopia` | simulation | 4 GB, 20 min per task | `model_spec.yaml` with `branches/scenarios.yaml` on `artifacts/test_workflow/ethiopia.hdf` |
| `run_simulation_nigeria` | simulation | 4 GB, 20 min per task | the same, on `artifacts/test_workflow/nigeria.hdf` |
| `run_simulation_pakistan` | simulation | 4 GB, 20 min per task | the same, on `artifacts/test_workflow/pakistan.hdf` |
| `tests_artifact` | pytest | 2 GB, 1 h, 4 cores | `pytest tests/ -k results --runslow`, in the conda environment `vivarium_gates_mncnh_artifact` |

The `artifact_path` values are under
`/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/`, and the workflow's
`output_directory` is `results/model40.1` under the same folder. Each simulation step
runs 800 tasks (8 scenarios, 10 draws and 10 seeds). On the branch, PR #424 renamed the
test step to `tests_results` and removed its `environment`, so that every step runs in
the active `.venv`.

The pytest step runs the five results notebooks in `tests/model_notebooks/results/`
(facility_choice, hemoglobin, maternal, neonatal and neonatal_checks_validation_context)
through papermill, by way of `test_results_notebook` in
`tests/model_notebooks/test_notebooks.py`. On `main` that test runs each notebook in the
artifact environment, which the harness finds by globbing
`<repo>/.venv/*_artifact/bin/python`. The test calls `pytest.skip` when it is not on
Slurm, and `tests/conftest.py` skips every test when `JENKINS_URL` is set. A skipped test
is not a failure, so the G0 criterion required that the notebook tests pass on a Slurm
node, with no skips.

The notebooks do not read the results that the simulation steps just wrote. Each
notebook sets `base_results_dir` to
`/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/results/` joined with
`MODEL_RESULTS_DIR`, which is `"emotive"` in `constants/paths.py`. It then takes the
newest timestamp folder under each location. As committed, the test step therefore tests
the `results/emotive` run, and not the `results/model40.1` simulations that run before
it. Commit 8f5334a (A) adds a papermill parameter, `results_base_dir`, so that a run can
point the notebooks at its own results (see [The notebook base-directory
parameter](#the-notebook-base-directory-parameter)).

### How the YAML runner runs them

The `dagger` command of vivarium-cluster-tools 4.10 parses the YAML and builds one
Jobmon workflow from it. These details of the runner matter for the comparison, and they
were read from the vivarium-cluster-tools 4.10 source:

- Steps are strictly sequential. Every task of step N depends on every task of step N-1
  (`dagger/config/builder.py`).
- Each task gets `DEFAULT_MAX_ATTEMPTS`, which is 2 Jobmon attempts, unless the workflow
  sets `max_attempts`.
- A simulation step puts one Jobmon task per draw, seed and branch straight into the
  workflow, with the same task-runner code as `psimulate run`. The step's `resources`
  (4 GB and 20 min here) apply to each task, and the backup frequency defaults to 30
  minutes. The run is written to `<output_directory>/<location>/<timestamp>/`.
- A pytest step is one command task. When `cores` is more than 1, the runner adds
  `--numprocesses <cores>`, so pytest-xdist runs the tests in that many worker processes
  inside the one job.
- `resources` accepts `requires_archive_node`, which becomes the archive constraint in
  the Slurm native specification. The status-quo `workflow_config.yaml` does not set it.

The dagger Python pipeline runs the simulations differently. Its stock simulation step
runs `psimulate run` as one task, and psimulate then starts its own nested Jobmon
workflow with its own command-line settings. The pipeline definition therefore passes
the YAML runner's per-task settings to psimulate explicitly (see [Steps 2 and
3](#steps-2-and-3-the-simulation-steps)). The difference in Jobmon topology that
results is reported, and it is not an equivalence failure.

### Manual steps outside the YAMLs

A status-quo run also needs several steps that neither YAML performs:

- sourcing `environment.sh`, which also runs `git pull`;
- filling in the `INSERT_*` placeholders in `artifact_workflow.yaml`;
- committing the regenerated outputs that the data-generation steps write into the
  source tree;
- pointing `model_spec.yaml` at the new artifacts;
- running `commit_and_tag.py` (the step is commented out in `workflow_config.yaml`, with
  a note that a user is expected to do it by hand between workflows);
- editing `MODEL_RESULTS_DIR` in `constants/paths.py` so that the notebooks read the new
  results.

MIC-7498 (To Do) describes automating a status-quo run, and it has not been built.

Some paths in the data-generation half can report success while they serve stale or
missing files. `generate_nn_sepsis_effects.py` swallows exceptions, `generate_pafs.py`
skips missing draws, the IV-iron shift calculation reuses existing per-draw files, and
`run_paf_sim_step.py` reuses an existing artifact when stdin is not a terminal. These
come from reading the code during scoping, and this verification did not exercise them.
They do not affect Option 1, but an equivalence check for Option 4 must confirm that each
output is fresh as well as that it matches.

### Three problems found in `workflow_config.yaml`

The verification runs found three problems in `main`'s `workflow_config.yaml`. Each one
alone keeps it from running as committed, and each one can stop a researcher who runs it
today. None of them is a dagger defect. The verification arms fixed each one in the same
way in all three arms, in the verification YAML files and the pipeline definition only;
`workflow_config.yaml` itself is unchanged.

#### 1. The `test_workflow` artifacts are stale

The first cluster run of arm D, with `--local` (Slurm job 16510008, commit 249f886),
failed in all 32 of its simulation tasks during component setup, with the same error:

```
ArtifactException: risk_effect.hemorrhage_hemoglobin_shift.pph_shift_0_6w should be in
/mnt/team/.../artifacts/test_workflow/ethiopia.hdf
```

The `test_workflow` artifacts that `workflow_config.yaml` names were built on
2026-05-13. They do not contain the key that `main`'s `Hemoglobin` component now loads,
which arrived with the work on postpartum hemorrhage (PPH) and the E-MOTIVE
intervention. S0 and S1 would fail in the same way,
because they use the same YAML inputs. A read-only survey
(`verification/mic-7876/cluster/check_artifact_keys.py`, output in
`verification/mic-7876/evidence/runs/artifact-keys-survey.txt`) found that
`artifacts/emotive/{ethiopia,pakistan}.hdf`, built on 2026-10-22, holds the key among its
141 keys. `emotive` is the artifact folder that `main`'s `model_spec.yaml` names by
default, and the results notebooks read `results/emotive`.

Patrick Nast decided that all three arms use `artifacts/emotive`. Commit f599214 (E)
changes `artifact_path` in both verification YAMLs and the default artifact folder in
the pipeline definition. Patrick Nast also said he would tell the MNCNH team about the
stale artifacts.

#### 2. No archive constraint for the `/snfs1` input

The second `--local` run of arm D (Slurm job 16510079, commit f599214) passed 3 of the 5
notebooks. `hemoglobin.ipynb` failed at cell 23 (source index 20) with
`FileNotFoundError`. The cell reads this file:

```
/snfs1/Project/simulation_science/mnch_grant/MNCNH portfolio/anc_bloodsample_prop_st-gpr_results_aggregates_scaled2025-05-29.csv
```

The file exists; it was seen from the login node, dated 2025-06-19. `/snfs1` is mounted
only on archive nodes, which are the nodes with the `archive` Slurm feature, and the
tests ran on an exec node. The status-quo test step sets no archive constraint, so on
`main` this notebook passes or fails depending on which node the job lands on.

Patrick Nast decided to run the results tests on archive nodes in every arm. Commit
ac64284 (F) adds `requires_archive_node: true` to the `results_tests` resources in both
verification YAMLs (both the vivarium-cluster-tools 4.10 parser and the vivarium-dagger
663016de1 parser read it), and `"constraints": "archive"` to the `results_tests`
resources in the pipeline definition. `verification/mic-7876/cluster/run_d_local.sh` asks
for `#SBATCH -C archive`, because with `--local` the steps run inside that allocation.
The `/snfs1` file and the live GBD queries in the notebooks are inputs that this
verification does not control.

#### 3. 2 GB for four notebook kernels

The status-quo test step asks for 2 GB and 4 cores. With 4 cores, pytest-xdist runs four
workers, and each worker runs a notebook in its own Jupyter kernel, all inside the one
2 GB job. The first S1 run (Slurm job 16527673) completed all 160 simulations, but Slurm
killed both Jobmon attempts of `results_tests` (16528245_1 and 16528881_1) with
`OUT_OF_MEMORY` at 2 GB, with a MaxRSS of about 2.1 GB on 4 CPUs on
gen-slurm-sarchive-p0262. Three notebooks (maternal, facility_choice and
neonatal_checks_validation_context) died partway through with `DeadKernelError`. The
retry asked for the same 2 GB. The first run of D through the bridge (Slurm job
16527674, Jobmon workflow 660770) failed in the same way (16531773_1 and 16531779_1,
both at 2G). The earlier `--local` runs of D had passed only because their tests ran
inside a 16 GB allocation; job 16510118 peaked at a MaxRSS of 11.2 GB. [Run
history](#s1-first-run-slurm-16527673-tests-killed-for-memory) notes a disagreement
between the record and the JUnit report of the first S1 run.

Patrick Nast decided to give the results tests 16 GB in every arm. Commit 1e26969 (I)
sets `memory_gb: 16` in both verification YAMLs and `"memory": 16` in the pipeline
definition, and the final S1, D and S0 runs used it.

## Environments and pins

This section describes how the branch got its environment, how the status-quo
environments for arm S0 were built, and what the cluster smoke checks showed before any
verification run.

### The base: PR #424's head

The branch starts from the head of draft PR #424 at commit 17337d6. PR #424 replays
MNCNH's `epic/uv-environments` work for `main`. It gives MNCNH a single environment for
simulations and artifacts, with no environment switching anywhere. It routes GBD calls
through `vivarium_gbd_access`, commits a `uv.lock`, and takes vivarium-cluster-tools,
vivarium-psimulate and vivarium-dagger from vivarium-suite's `epic/uv-environments`
branch through `[tool.uv.sources]` in `pyproject.toml`.

The dagger work benefits from that single environment. At 663016de1 a dagger Python step
cannot take its own environment and always runs in the pipeline's interpreter. On a
single environment this costs nothing, because every MNCNH step can run in that one
environment. Patrick Nast decided at gate G0 to base the pins on PR #424's head rather
than on the epic itself. The epic and #424 have the same pins.

The PR #424 environment resolved, before any change on this branch, to
vivarium-cluster-tools 5.0.1.dev11 and vivarium-psimulate 1.0.1.dev11, both from
vivarium-suite commit 636b37590, and to vivarium-dagger 0.1.1.dev11 from the same commit.
That dagger is too old for this work: it does not have the Python pipeline API that the
MNCNH definition uses, and it brings no pytask.

### Merging `main`

Commit a72657d merges `origin/main` at 329c800 into 17337d6. `main` had 60 commits after
the point where #424 left it, among them the PPH and E-MOTIVE work. Git handled `main`'s
rename of `hemorrhage_split_proportions.ipynb` to `hemorrhage.ipynb` on its own. There
were two conflicts, both in notebooks:

| File | Resolution |
| --- | --- |
| `tests/model_notebooks/results/maternal.ipynb` | Kept #424's single-environment kernelspec and Python version. This also dropped an `nbdime-conflicts` block that `main` had committed in the notebook's metadata. |
| `interactive/interactive_simulation_aph_temporal_ordering.ipynb` | `main` deleted it, and #424 had changed only one kernelspec line in it, so the deletion stands. |

No conflict touched code or `pyproject.toml`. `main` had not changed `pyproject.toml`
since the merge base, so the merged pins are #424's pins. Two things outside this ticket
were seen while merging; they are listed under [Status-quo problems for the MNCNH
team](#status-quo-problems-for-the-mncnh-team).

### vivarium-dagger at `epic/dagger-docs` 663016de1, with only the `simulation` extra

Commit c8b3681 changes one dependency line and one source line in `pyproject.toml`:

```toml
# [dependency-groups].dev
"vivarium-dagger[simulation]>=0.1.0,<0.2.0",

# [tool.uv.sources]
vivarium-dagger = { git = "https://github.com/ihmeuw/vivarium-suite.git", subdirectory = "libs/dagger", rev = "663016de1c610c1ecdf1e631d76862c090edd840" }
```

663016de1 was the tip of vivarium-suite's `epic/dagger-docs` when the work was scoped.
It has the Python pipeline API (`vivarium.dagger.frontend.Pipeline`), the stock
simulation step and the Jobmon bridge. vivarium-cluster-tools and vivarium-psimulate
stay on vivarium-suite's `epic/uv-environments` (locked at 636b37590). That branch has
the uv support this environment needs: psimulate working in a venv without pip, and
cluster-tools finding the project `.venv`. dagger at 663016de1 does not have that
support, so taking all three packages from 663016de1 was not an option.

The `simulation` extra brings in psimulate for dagger's simulation step. The `cluster`
extra is left out on purpose, because it pins `jobmon_installer_ihme` to exactly 10.12.2.
The G0 scoping tried both choices on scratch locks:

- Variant V1, `[simulation]` only, kept the Jobmon that #424 resolves: installer 10.12.3,
  client 3.7.10, core 3.7.20, slurm 1.15.0.
- Variant V2, `[cluster,simulation]`, also locked, but it downgraded Jobmon to dagger's
  exact pin: installer 10.12.2, client 3.7.9, core 3.7.19.

The bridge checks only the Jobmon release series (client 3.7, core 3.7, slurm 1) at
`bridge/_jobmon_adapter.py:31-35` in dagger, so it accepts 10.12.3. Jobmon itself still
comes in through the branch's own dev dependency `jobmon_installer_ihme>=10.12.0`.
Patrick Nast decided at G0 to take V1 and to keep Jobmon and dagger as they were. On
2026-11-25, three changes had been decided for the dagger alpha release: one Jobmon
attempt per step by default, `bash -o pipefail` for command steps, and a Jobmon pin
range. None of them is in 663016de1, and this work did not wait for them. The cost,
which is a judgment call, is that the bridge had been tested against Jobmon 10.12.2 and
not 10.12.3.

At G0, every symbol that dagger at 663016de1 imports from cluster-tools and psimulate
was checked by name against 636b37590, without running the code. The symbols checked
were `handle_exceptions`, `NativeSpecification`, `get_workflow_timeout_seconds`,
`resolve_env_bin_path`, `resolve_env_prefix`, `send_slack_notification`,
`hash_output_path`, `COMMANDS`, `InputPaths`, `simulation_tasks`, `paths`,
`cluster/validation.py`, `jobmon/client.py` and `core/logs.py`. All of them exist. The
[cluster smoke checks](#cluster-smoke-checks-g1) then ran the code.

This choice has three consequences:

- The branch carries git sources in `[tool.uv.sources]`, so it must not merge to MNCNH
  `main`. #424's workflow `no_unreleased_sources_on_main.yml` would block that once it
  lands.
- The `dagger` command on the branch comes from vivarium-dagger at 663016de1. That
  includes the YAML runner that arm S1 uses, which differs from vivarium-cluster-tools
  4.10's runner (arm S0) in the five small ways listed under [The arms](#the-arms).
- The branch holds #424's code changes as well as its pins. The one that matters for the
  comparison is "Route GBD calls through vivarium_gbd_access" (84dc0a9), which changes
  `data/extra_gbd.py` and the GBD calls in the results notebooks. It explains most of the
  S0-against-S1 notebook differences.

### The lock changes

Both lock commits were made with uv 0.13.6, the uv version that #424 pins. A scratch lock
made earlier with uv 0.5.24 wrote an older lock format and produced roughly 8,900 lines
of noise, so it was used only to study the variants, never committed.

Commit c8b3681 changes 367 lines of `uv.lock`. Exactly ten packages change.
vivarium-dagger moves from 0.1.1.dev11+g636b37590 to 0.1.1.dev34+g663016de1, and nine
packages are added, all of them pytask and its dependencies:

| Added package | Version |
| --- | --- |
| pytask | 0.6.0 |
| click-default-group | 1.2.4 |
| fsspec | 2026.9.0 |
| msgspec | 0.23.0 |
| optree | 0.20.0 |
| pathlib-abc | 0.5.2 |
| sqlalchemy | 2.1.9 |
| tomli-w | 1.2.0 |
| universal-pathlib | 0.3.11 |

No other package moved. vivarium-engine, pandas, numpy, cluster-tools, psimulate and
Jobmon kept their #424 versions.

### Matching `main`'s vivarium patch releases

After c8b3681, a dry-run resolve of `main` showed four vivarium patch releases newer than
the branch's lock: vivarium-engine 6.0.2 against 6.0.1, vivarium-public-health 6.8.1
against 6.8.0, vivarium-config-tree 5.2.2 against 5.2.1, and vivarium-risk-distributions
3.2.2 against 3.2.1. With that gap, an S0-against-S1 difference could have come from any
of four model packages as well as from numpy.

At G1 three options were put to Patrick Nast: leave the gap and explain every difference
by package; upgrade the branch's four packages to `main`'s versions; or constrain S0 to
the branch's versions, which would make S0 no longer what researchers get today. Patrick
Nast chose the upgrade. Commit b1124e8 runs `uv lock --upgrade-package` for the four
packages. It changes 12 lines of `uv.lock`, and no other package moved. After it, the
numeric difference left between S0 and the branch is numpy and pyarrow, which the
[version table](#versions-per-environment) shows.

### The S0 environments

Arm S0 is `main` as researchers run it today, so its environments were built with
`main`'s own `make build-env` at 329c800 (`329c8002f989fcdb71183b3c6a7e077e51bcfc0f`),
not with uv's lock. The script is `verification/mic-7876/cluster/build_s0.sh` and it ran
as Slurm job 16510002. It builds two conda environments, as `main` expects:

| Environment | Path | What `make build-env` installs |
| --- | --- | --- |
| simulation | `R/envs/s0_simulation` | `conda create ... python=3.11`, then `uv pip install -e '.[dev]'` |
| artifact | `R/envs/s0_artifact` | `conda create ... python=3.11`, then `uv pip install -e '.[data]'` |

Both environments hold `vivarium_gates_mncnh` as an editable install of the build clone
`R/clones/s0`.

One input had to be held. A fresh resolve of `main` now picks Jobmon installer 11.0.0,
which was published on 2026-11-21 and is untested with vivarium-cluster-tools 4.10. The
build therefore sets a uv constraint before `make build-env` runs:

```bash
printf 'jobmon_installer_ihme>=10.12.0,<10.13\n' > "$S/s0-constraints.txt"
export UV_CONSTRAINT=$S/s0-constraints.txt
```

The constraint held Jobmon at installer 10.12.3, client 3.7.10, which is the same Jobmon
set the branch uses. Nothing else was constrained.

Two more S0 details matter when the arm runs, and both are handled in
`verification/mic-7876/cluster/run_s0.sh`. `main`'s notebook harness finds the artifact
kernel only by globbing `REPO_ROOT/.venv/*_artifact/bin/python`, so the S0 clone needs
`.venv/vivarium_gates_mncnh_artifact` as a symlink to `R/envs/s0_artifact`. Without it,
the notebooks silently run in a different kernel. The S0 run itself happens in the build
clone `R/clones/s0`, because the S0 environments install that clone in editable mode, so
the model code, the test harness and the notebooks come from one tree.

### Versions per environment

The table comes from the `uv pip freeze` of each environment, taken by the G1 build jobs
(Slurm 16510001 for the branch, 16510002 for S0). The freeze files and build logs are
kept outside the repository, in `R/logs/`; the scripts that wrote them are in
`verification/mic-7876/cluster/`. Arms S1 and D each build their own `.venv` from the
same `uv.lock` with `uv sync --locked`, so they share the branch column.

| Package | S0 simulation env | S0 artifact env | Branch (S1 and D) |
| --- | --- | --- | --- |
| Python | 3.11.18 | 3.11.18 | 3.11.18 (CPython, uv-managed) |
| vivarium-engine | 6.0.2 | 6.0.2 | 6.0.2 |
| vivarium-public-health | 6.8.1 | 6.8.1 | 6.8.1 |
| vivarium-config-tree | 5.2.2 | 5.2.2 | 5.2.2 |
| vivarium-risk-distributions | 3.2.2 | 3.2.2 | 3.2.2 |
| vivarium-artifact | 1.1.1 | 1.1.1 | 1.1.1 |
| vivarium-gbd-mapping | 6.0.7 | 6.0.7 | 6.0.7 |
| vivarium-dependencies | 1.3.1 | 1.3.1 | 1.3.1 |
| vivarium-interactive | 1.0.1 | 1.0.1 | 1.0.1 |
| vivarium-fuzzy-checker | 0.5.1 | 0.5.1 | 0.5.1 |
| vivarium-build-utils | 4.14.3 | 4.14.3 | git, vivarium-suite 636b37590 |
| vivarium-inputs | not installed | 9.1.3 | 9.2.0 |
| vivarium-gbd-access | not installed | 7.0.1 | 8.0.0 |
| vivarium-validation | not installed | 0.4.3 | 0.5.0 |
| vivarium-cluster-tools | 4.10.0 | 4.10.0 | 5.0.1.dev11+g636b37590 |
| vivarium-psimulate | inside vivarium-cluster-tools 4.10 | inside vivarium-cluster-tools 4.10 | 1.0.1.dev11+g636b37590 |
| vivarium-dagger | vivarium-cluster-tools 4.10's `dagger` | vivarium-cluster-tools 4.10's `dagger` | 0.1.1.dev34+g663016de1 |
| pytask | not installed | not installed | 0.6.0 |
| pandas | 2.3.3 | 2.3.3 | 2.3.3 |
| numpy | 1.26.4 | 1.26.4 | 2.4.6 |
| scipy | 1.16.3 | 1.16.3 | 1.16.3 |
| tables | 3.11.1 | 3.11.1 | 3.11.1 |
| pyarrow | 25.0.1 | 25.0.1 | 26.0.0 |
| sqlalchemy | not installed | 2.1.9 | 2.1.9 |
| jobmon-installer-ihme | 10.12.3 | 10.12.3 | 10.12.3 |
| jobmon-client | 3.7.10 | 3.7.10 | 3.7.10 |
| jobmon-core | 3.7.20 | 3.7.20 | 3.7.20 |
| jobmon-slurm | 1.15.0 | 1.15.0 | 1.15.0 |
| papermill | 2.7.0 | 2.7.0 | 2.7.0 |
| pytest | 9.2.0 | 9.2.0 | 9.2.0 |
| ipykernel | 7.4.0 | 7.4.0 | 7.4.0 |
| nbclient | 0.11.0 | 0.11.0 | 0.11.0 |
| nbformat | 5.11.1 | 5.11.1 | 5.11.1 |
| loguru | 0.8.0 | 0.8.0 | 0.7.3 |
| uv (inside the environment) | 0.13.10 | 0.13.10 | not installed; the branch was built with uv 0.13.6 |

Every vivarium model package, pandas, scipy, tables and the whole Jobmon set are
identical across all three environments. Two differences can change numbers: numpy
1.26.4 against 2.4.6, and pyarrow 25.0.1 against 26.0.0. The orchestration packages
differ, as intended: vivarium-cluster-tools 4.10.0 on S0 against 5.0.1.dev11 with
separate psimulate and dagger packages on the branch. The rest are tooling and patch
differences, and the branch's single environment carries the data packages
(vivarium-inputs, vivarium-gbd-access, vivarium-validation) that `main` keeps only in its
artifact environment. Arm S1 against arm D shares one environment, so that comparison is
the strict test of the orchestrator. S0 against S1 tests everything the branch changes.

### Cluster smoke checks (G1)

Patrick Nast approved the cluster builds at G1. Both build jobs ran on 2026-11-29 on node
gen-slurm-sexec-p0142, each with 8 cores and 32 GB. [Step 1](#step-1-build-the-environments)
of the reproduction gives the commands and what each script does.

The branch build, `verification/mic-7876/cluster/build_branch.sh`, ran as Slurm job
16510001 from 13:16:09 to 13:24:13 (about 8 min). It installed uv 0.13.6 into the scratch
root, cloned the branch at b1124e8 (`b1124e8164362ce496f891ef5b3e17e400546f85`) into
`R/clones/branch`, and ran `uv sync --locked`, which took 1 min 30.5 s. It then checked
the following, and every check passed:

- These imports work: `vivarium_gates_mncnh`, `vivarium.dagger`,
  `vivarium.dagger.bridge.runner`, `pytask`, `vivarium.psimulate`,
  `vivarium.cluster_tools`, `vivarium.public_health`, `vivarium_inputs`,
  `vivarium_gbd_access` and `jobmon.client`.
- The installed versions are the locked versions in the table above.
- The bridge's `check_environment("slurm")` passes with Jobmon 10.12.3.
- dagger's YAML runner (`vivarium.dagger.config.parsing.load_workflow_config`) parses
  `workflow_config.yaml` as five steps (`check_clean_working_tree`,
  `run_simulation_ethiopia`, `run_simulation_nigeria`, `run_simulation_pakistan`,
  `tests_results`) and `artifact_workflow.yaml` as ten steps. Both report `max_attempts
  2`. That value is the YAML default that the Python definition matches.
- `dagger --help` and `psimulate --help` print their usage.
- A GBD call, `get_location_metadata(release_id=33, location_set_id=35)`, works from the
  compute node through `vivarium_gbd_access`'s worker process and returns a frame of
  shape (925, 31). The results notebooks need this.
- The fast test suite: 36 passed and 24 skipped, in 304 s. On the laptop, 15 of these
  tests had failed with `FileNotFoundError` because they read the emotive artifact under
  `/mnt/team`. On the cluster they pass.

The S0 build, `verification/mic-7876/cluster/build_s0.sh`, ran as Slurm job 16510002 from
13:16:09 to 13:29:46 (about 14 min). `make build-env type=simulation` took 4 min 32.6 s
and `type=artifact` took 2 min 39.8 s. In both S0 environments, every check passed:

- `vivarium_gates_mncnh`, `vivarium.cluster_tools` and `jobmon.client` import.
- The versions are those in the table, with Jobmon held at installer 10.12.3 (client
  3.7.10, core 3.7.20, slurm 1.15.0), vivarium-engine 6.0.2, vivarium-cluster-tools
  4.10.0 and numpy 1.26.4.
- vivarium-cluster-tools 4.10's YAML runner (`vivarium.cluster_tools.dagger.config.parsing`)
  parses `main`'s `workflow_config.yaml` as five steps, the last named `tests_artifact`,
  and `artifact_workflow.yaml` as ten steps.
- `dagger --help` prints its usage.
- The fast test suite: 28 passed and 8 skipped in the simulation environment (256 s),
  and 8 passed and 16 skipped in the artifact environment (27 s).

These checks prove that the environments build and import. They do not prove that the
verification runs work. The first runs found the [three problems in
`workflow_config.yaml`](#three-problems-found-in-workflow_configyaml).

## The dagger pipeline definition

The definition is in two files, which keep apart what would merge to `main` and what
exists only for this verification:

| File | Kind | What it holds |
| --- | --- | --- |
| `src/vivarium_gates_mncnh/pipelines/simulation.py` | the model's pipeline (would merge) | `pipeline()`, which adds one stock simulation step per location for the current model run |
| `verification/mic-7876/pipelines/simulation_verification.py` | verification scaffolding | arm D: the same stock simulation steps on the frozen Option 1 artifacts, with the reduced branch file and the YAML runner's per-task settings, plus the guard, the results view and the notebook tests |

Option 1's runs used an earlier, single-file form of arm D,
`src/vivarium_gates_mncnh/pipelines/verification.py` at 1e26969, which read its output
root and artifact folder from environment variables. Commit 19f5ae2 split it into the
two files above and removed the environment variables. `dagger show` of arm D before and
after the split differs only in moved paths and in the two scripts becoming declared
inputs; every psimulate command, option and resource is identical. At first the two
files shared a helper, `add_simulation_steps()`; commit d7511d5 removed it, so that
each file writes its simulation steps out, and `dagger show` of arm D, d-local and the
model's pipeline is identical before and after that commit. The run scripts that
reproduce Option 1 are those in c4eeee9
(see [Reproducing the runs](#reproducing-the-runs)).

### The model's pipeline: `pipelines/simulation.py`

```python
PROJECT = "proj_simscience"


def pipeline() -> Pipeline:
    run_name = paths.MODEL_RESULTS_DIR
    locations = [location.lower() for location in metadata.LOCATIONS]
    p = Pipeline(
        paths.PIPELINE_ROOT,
        run_name=run_name,
        root_inputs={
            f"artifacts/{location}.hdf": paths.ARTIFACT_ROOT / run_name / f"{location}.hdf"
            for location in locations
        },
        resources={"project": PROJECT},
    )
    for location in locations:
        p.add_simulation_step(
            spec=paths.MODEL_SPEC_PATH,
            branches=paths.BRANCHES_DIR / "scenarios.yaml",
            artifact=f"artifacts/{location}.hdf",
            outputs=f"simulation/{location}",
            env=sys.prefix,
            options={"project": PROJECT},
            resources={"memory": 4, "runtime": 24 * 3600},
            name=f"simulation[{location}]",
        )
    return p
```

A researcher runs it from the repository root with
`dagger run -c vivarium_gates_mncnh.pipelines.simulation`. Every path comes from
`constants/paths.py`, which gained `BRANCHES_DIR` and `PIPELINE_ROOT` for this. Each
location is one stock `add_simulation_step`, named `<step>[<location>]` as MIC-7768, a
linked ticket, set for steps fanned out over locations. Each step reads its artifact by
the key `artifacts/<location>.hdf`, a root input here, which lets a later pipeline put a
step that builds the artifact in front of it.

Two lines remain that dagger could make unnecessary: `env=sys.prefix` (dagger requires an
environment on every simulation step and has no pipeline-wide default) and the
`"project"` in `options` (the simulation step requires it even when `Pipeline(resources=...)`
already sets the project). [Requests for the dagger alpha](#requests-for-the-dagger-alpha)
lists them with three others.

Every psimulate run in the pipeline is a stock simulation step, and none is a command
step that runs an MNCNH script which then calls psimulate. This is the dagger behavior
the work sets out to verify. The stock step runs `psimulate run` as its own command, and
dagger owns the rest:

- It keeps one fixed run directory at the output key (`simulation/ethiopia`), while
  psimulate writes into a scratch folder beside it (`simulation/ethiopia.psimulate`).
- A collection check then confirms that every simulation finished, moves the run into
  the run directory, replacing any earlier one, and writes the sentinel file `_SUCCESS`
  into it last. If a simulation did not finish, the step fails, the earlier complete run
  stays in place, and the partial run stays in the scratch folder.
- The whole command, with every option and path, is hashed with the step, and the spec,
  branches and artifact are declared inputs. A changed option or an edited spec therefore
  marks the step stale. At 663016de1 dagger treats every step as stale, so every
  simulation step re-runs on every build.

A script that launched psimulate itself would hide all of that from dagger, and the run
would test the script, not dagger. `tools/run_main_sim.py`, `run_paf_sim.py` and
`run_paf_sim_step.py` stay out of the pipeline for that reason.

The step's own `resources` are those of the one dagger task that runs `psimulate run`.
psimulate holds that node, or that local process, until its nested Jobmon workflow ends,
so the step needs the runtime of the whole simulation, not of one simulation task. The
model's pipeline asks for 4 GB and 24 h.

### Arm D: `verification/mic-7876/pipelines/simulation_verification.py`

The file has one entry function per arm, each with its output root written out, so no
environment variables are needed:

```bash
dagger run -c verification/mic-7876/pipelines/simulation_verification.py:pipeline_d -P proj_simscience
dagger run -c verification/mic-7876/pipelines/simulation_verification.py:pipeline_d_local --local
```

`pipeline_d` writes under `R/arms/d/root` and `pipeline_d_local` under
`R/arms/d-local/root`. Both build the same pipeline with `run_name="verification"`, the
two frozen Option 1 artifacts (`artifacts/emotive/{ethiopia,pakistan}.hdf`) as root
inputs, and the two scripts the steps run (`tools/check_working_tree.py` and
`verification/mic-7876/tools/results_view.py`) as root inputs as well, so dagger passes
them by path and records them. `run_d_bridge.sh` and `run_d_local.sh` call these entry
functions from the root of the arm's clone.

#### Step 1: the working-tree guard

```python
p.add_command_step(
    f"cd {repo} && python {{guard}} && git rev-parse HEAD > {{head}}",
    inputs={"guard": "scripts/check_working_tree.py"},
    outputs={"head": "guard/head.txt"},
    env=sys.prefix,
    resources={"memory": 1, "runtime": 60},
    name="check_clean_working_tree",
)
```

The status quo's first step runs `tools/check_working_tree.py` as a YAML `python` step,
with 1 GB and one minute. dagger has no step type that produces nothing: every step must
declare at least one output. The guard therefore runs as a command step and writes the
commit it checked to `guard/head.txt`, which also records which commit the arm ran. The
guard checks the tree it runs in, and dagger has no per-step working folder, so the
command changes to the clone root first. `{{guard}}` and `{{head}}` become dagger's
`{guard}` and `{head}` placeholders; the clone root is the one literal path, quoted for
the shell.

#### Steps 2 and 3: the simulation steps

```python
runs = {}
for location in LOCATIONS:
    runs[location] = f"simulation/{location}"
    p.add_simulation_step(
        spec=paths.MODEL_SPEC_PATH,
        branches=BRANCHES,
        artifact=f"artifacts/{location}.hdf",
        outputs=runs[location],
        env=sys.prefix,
        options={"project": PROJECT, **SIMULATION_OPTIONS},
        resources=SIMULATION_STEP_RESOURCES,
        name=f"simulation[{location}]",
    )
```

These are the same stock simulation steps as in `pipelines/simulation.py`, on the same
model specification, with the reduced branch file (`verification/mic-7876/model_specifications/branches/verification.yaml`,
[the reduced run](#the-reduced-run)) and with `options` that give psimulate the same
per-task settings the YAML runner gives each simulation task. The YAML runner puts every
simulation task straight into the run's one Jobmon workflow and applies the step's
`resources` (`memory_gb: 4`, `runtime: "00:20:00"`) to each task, with a 30-minute
backup frequency and its default attempt count (see [How the YAML runner runs
them](#how-the-yaml-runner-runs-them)). The stock step instead runs `psimulate run` once,
and psimulate starts its own nested Jobmon workflow with psimulate's CLI defaults.
Without explicit options, the arms would differ in memory, runtime, attempts and backups
for every simulation task.

```python
SIMULATION_OPTIONS = {
    "queue": "all.q",
    "peak_memory": 4,
    "max_runtime": "00:20:00",
    "max_attempts": 2,
    # psimulate takes the backup interval in minutes; the YAML runner's is 1800 s.
    "backup_freq": 30,
    "no_slack": True,
}
SIMULATION_STEP_RESOURCES = {"memory": 4, "runtime": 14400}
```

| YAML runner, per simulation task | psimulate option in arm D |
| --- | --- |
| `memory_gb: 4` | `peak_memory: 4` |
| `runtime: "00:20:00"` | `max_runtime: "00:20:00"` |
| default attempts, `max_attempts 2` (parsed at G1) | `max_attempts: 2` |
| backup every 1800 s | `backup_freq: 30` (psimulate's unit is minutes) |
| workflow `project` and `queue` | `project: "proj_simscience"`, `queue: "all.q"` |
| no counterpart | `no_slack: True`, so that psimulate posts no Slack notice |

Patrick Nast decided at G0 to keep Jobmon's default of two attempts, and since the YAML
default is `max_attempts: 2`, arm D passes `max_attempts=2` to psimulate to match. The
step resources (4 GB, 14,400 s) cover the nested run at this scale and apply only
through the Jobmon bridge. The resulting difference in Jobmon topology, one dagger task
per location that waits on a nested psimulate workflow, against one flat workflow of
simulation tasks in the YAML arms, is an orchestration difference and not an equivalence
failure.

#### Step 4: the results view

```python
p.add_command_step(
    f"python {{script}} --view {view_dir} --manifest {{manifest}} "
    "--run ethiopia={eth} --run pakistan={pak}",
    inputs={
        "script": "scripts/results_view.py",
        "eth": runs["ethiopia"],
        "pak": runs["pakistan"],
    },
    outputs={"manifest": "results_view.json"},
    env=sys.prefix,
    name="results_view",
)
```

The results view gives the notebooks a folder of the shape they expect, holding only
this arm's runs. [The results view](#the-results-view) in the verification design
explains the layout, the timestamp-named links and the script's rules. In arm D the view
is a separate step. Its inputs are the two run directories, by key, so it waits for both
simulation steps. Its declared output is the manifest. The view folder itself cannot be
declared, because a command step cannot declare a folder as an output, so the definition
computes its path as dagger computes every key's path (the resolved output root joined
with the run name) and passes it as the one literal path in the command. In arm D,
dagger names each run directory after its output key, so the script reads each link's
timestamp from the `_SUCCESS` sentinel.

#### Step 5: the results tests

```python
p.add_command_step(
    f"cd {repo} && MNCNH_RESULTS_BASE_DIR={view_dir} pytest tests/ -k results "
    "--runslow --numprocesses 4 -p no:cacheprovider --junitxml={junit}",
    inputs={"manifest": "results_view.json", "guard": "guard/head.txt"},
    outputs={"junit": "results_tests/pytest.xml"},
    env=sys.prefix,
    resources={"memory": 16, "runtime": 3600, "cores": 4, "constraints": "archive"},
    name="results_tests",
)
```

dagger has no pytest step type, so the tests run as a command step that writes a JUnit
XML report as its declared output. The command selects the same tests as the status
quo's `tests_artifact` step, which PR #424 renamed `tests_results` on the branch
(`tests/`, `-k results`, `--runslow`), with four workers, and points them at the view
through `MNCNH_RESULTS_BASE_DIR`. `test_results_notebook` passes that variable to each
results notebook as the papermill parameter `results_base_dir`; without it, the
notebooks read the shared results folder as before. `-p no:cacheprovider` keeps pytest
from writing its cache into the clone. The step takes the manifest and the guard's
`head.txt` as inputs, so it runs only after the view is built and the guard has passed.

The resources started as the status quo's (2 GB, 1 h, 4 cores) and were changed twice by
run evidence, in all three arms at once (problems
[2](#2-no-archive-constraint-for-the-snfs1-input) and
[3](#3-2-gb-for-four-notebook-kernels) above):

- The archive constraint, commit ac64284 (F). Arm D adds `"constraints": "archive"`,
  which is the key that cluster-tools' `NativeSpecification` uses and which the bridge
  passes to Jobmon's compute resources unchanged. The YAML arms add
  `requires_archive_node: true`, which both the vivarium-cluster-tools 4.10 and the
  dagger parsers read. A `--local` run executes in its own allocation, so
  `run_d_local.sh` asks for `#SBATCH -C archive` itself.
- 16 GB of memory, commit 1e26969 (I). Patrick Nast approved 16 GB for the tests in every
  arm, against the measured peak of 11.2 GB. The 2 GB comes from `main`'s
  `workflow_config.yaml`, which therefore cannot run these notebooks either.

The executed notebooks are written into the clone at
`tests/model_notebooks/results/executed`, as the status quo writes them. They are not
declared outputs of `results_tests`. The comparison reads them from each arm's clone.
The pipeline design (decision 7) would instead run each notebook as a notebook step that
writes to the output root, with a copy script that copies the executed notebooks back
to the repository for review; this verification kept the status quo's harness so that
the arms run the same test code.

### Deliberate orchestration differences from the YAML arms

1. The simulation steps do not depend on the guard. A stock simulation step takes no
   inputs other than its spec, branches and artifact, so it cannot wait for another
   step. The guard's output is an input of `results_tests` instead. A dirty tree still
   fails the guard, and `results_tests` then does not run, but the simulations can start
   on a dirty tree. In the YAML arms, every task of one step depends on every task of the
   step before it, so the guard runs first.
2. The results view is its own step. The YAML arms build the view and run pytest in one
   bash command in their `results_tests` step. They use a bash step and not the pytest
   step type, because the pytest step type cannot set an environment variable or run the
   view first.
3. The executed notebooks are written into the clone and are not declared outputs, as
   described above.

The comparison does not cover the differences that come from how the steps are run:
logs, timestamps, Jobmon ids, submission order, wall time and the Jobmon topology. They
are reported as orchestration differences.

### What `dagger show`, `preview` and `graph` print

Before any cluster run, `dagger show`, `dagger preview` and `dagger graph` ran on the
cluster login node against the definition at 249f886, with the output root set to
`R/preview` and the real artifacts. All three exited 0. The exact command lines were not
recorded. The full output is in
`verification/mic-7876/evidence/runs/g2-show-preview-graph.txt`. Because it was taken at
249f886, it shows the `test_workflow` artifact paths that commit f599214 later replaced,
and the environment `R/clones/branch/.venv` of the G1 build clone. `show` does not print
resources, so the later resource commits do not change it.

`dagger show` prints each step with its environment, its inputs and outputs by key and
path, and the exact command it runs. For `simulation[ethiopia]` the command is, with the
long paths shortened here to `<root>`, `<clone>` and `<artifacts>`:

```
mkdir -p <root>/verification/simulation
  && rm -rf <root>/verification/simulation/ethiopia.psimulate
  && mkdir <root>/verification/simulation/ethiopia.psimulate
  && psimulate run -M <clone>/src/vivarium_gates_mncnh/model_specifications/model_spec.yaml
       -B <clone>/src/vivarium_gates_mncnh/model_specifications/branches/verification.yaml
       -i <artifacts>/ethiopia.hdf
       -o <root>/verification/simulation/ethiopia.psimulate
       --backup-freq 30 --max-attempts 2 --max-runtime 00:20:00 --no-slack
       --peak-memory 4 --project proj_simscience --queue all.q
  && python -I "${DAGGER_COLLECT_SIMULATION:?is set by dagger when it runs the step}"
       <root>/verification/simulation/ethiopia.psimulate
       <root>/verification/simulation/ethiopia
  # check e4c1985fc999
```

This shows the stock step's pieces in order: the scratch folder is cleared and
recreated, `psimulate run` writes into it with the matched options, and dagger's
collection check moves the finished run into the run directory. The collection script's
path comes from `DAGGER_COLLECT_SIMULATION`, which dagger sets when it runs the step. The
trailing comment is the first 12 hex digits of a SHA-256 of that script, so a change to
the check changes the step's command and marks it stale. The psimulate options confirm
the match with the YAML runner: psimulate's backup frequency is in minutes, so
`--backup-freq 30` equals the YAML runner's 1800 s.

The other steps print as expected. The guard runs in the clone and writes
`<root>/verification/guard/head.txt`. `results_view` receives both run directories and
writes `<root>/verification/results_view.json`, with the view at
`<root>/verification/results_view`. `results_tests` runs pytest in the clone with
`MNCNH_RESULTS_BASE_DIR` set to that view and writes
`<root>/verification/results_tests/pytest.xml`.

`dagger preview` reported `5 of 5 steps would run`. The guard and both simulation steps
would run because nothing had recorded state yet and their outputs were missing.
`results_view` and `results_tests` would run because `simulation[ethiopia]` would run
first.

`dagger graph` printed this Mermaid flowchart:

```mermaid
flowchart LR
  s0["check_clean_working_tree<br/>command step"]
  s1["simulation[ethiopia]<br/>simulation step"]
  s2["simulation[pakistan]<br/>simulation step"]
  s3["results_view<br/>command step"]
  s4["results_tests<br/>command step"]
  i0[/"artifacts/ethiopia.hdf"/]
  i1[/"artifacts/pakistan.hdf"/]
  o0[/"results_tests/pytest.xml"/]
  i0 --> s1
  i1 --> s2
  s1 -->|"simulation/ethiopia"| s3
  s2 -->|"simulation/pakistan"| s3
  s3 -->|"results_view.json"| s4
  s0 -->|"guard/head.txt"| s4
  s4 --> o0
```

The graph shows the first orchestration difference directly: the guard `s0` feeds only
`results_tests`, and the two simulation steps start from the root inputs alone.

## Verification design

The verification tests whether the dagger pipeline definition for MNCNH (arm D) does the
same work, with the same results, as the YAML workflow that the MNCNH team runs today. It
does this with arms that run the same reduced simulation and the same results notebook
tests, and with a comparison script that checks every output of one arm against another.
[The arms](#the-arms) in the Summary defines the arms and the three compared pairs.

### The reduced run

The status quo `workflow_config.yaml` runs three locations (Ethiopia, Nigeria and
Pakistan). Each location runs 800 simulation tasks: 8 scenarios, 10 draws and 10 seeds,
at 4 GB and 20 minutes each. The verification run uses a reduced branch file,
`verification/mic-7876/model_specifications/branches/verification.yaml`, in all four
arms. It has the same structure as `scenarios.yaml`:

| Setting | `scenarios.yaml` | `verification.yaml` |
| --- | --- | --- |
| Locations (in the workflow) | Ethiopia, Nigeria, Pakistan | Ethiopia, Pakistan |
| `input_draw_count` | 10 | 2 |
| `input_draws` | `[115, 60, 118, 197, 79, 244, 22, 167, 146, 71]` | `[115, 60]` |
| `random_seed_count` | 10 | 10 |
| Scenarios | 8 | 4: `baseline`, `emotive_total_scaleup`, `anemia_screening_and_iv_iron_scaleup`, `mms_total_scaleup` |
| `population_size` | 20,000 | 20,000 |
| Simulations per location | 800 | 80 |

Each arm therefore runs 160 simulations. Each simulation writes one parquet file per
metric, and there are 62 metrics, so each location run holds 4,960 result files and each
arm holds 9,920.

Locations. The results notebooks hard-code two locations. `maternal.ipynb` hard-codes
Pakistan, and `neonatal_checks_validation_context.ipynb` sets `location = "ethiopia"`.
Ethiopia alone was therefore not enough, and Ethiopia and Pakistan are the smallest set on
which all five notebooks can run. Nigeria was left out to keep the cost low.

Draws. Two draws keep the run small. The first two draws of `scenarios.yaml` were kept,
and they follow that file's rule that no two draws may be equal modulo 100. At two draws,
one check fails on sampling noise (see the expected failure below). Patrick Nast decided
to keep two draws and to require that this check fail identically in every arm, rather
than raise the draw count to 10, which would have made each arm five times as large.

Seeds. The branch file first used 2 seeds (commit 0e1133a, B). The second `--local` run
(Slurm job 16510079) failed `neonatal.ipynb` cell 57 (source index 54), which asserts
that MMS (multiple micronutrient supplementation) scale-up lowers other-causes mortality
risk in at least 85% of strata. The notebook calls this check noisy itself, and it was
tuned on 10 seeds. Patrick Nast decided to raise the seed count to the 10 of
`scenarios.yaml` (commit 5e1fffb, G), and the check then passed.

Scenarios. The plan first had three scenarios. While the code was built, it was found
that `neonatal.ipynb` uses `mms_total_scaleup` with no guard (in source cells 27, 41-43
and 50-57), so it was added. `maternal.ipynb` uses
`emotive_total_scaleup` with no guard, and `hemoglobin.ipynb` checks
`anemia_screening_and_iv_iron_scaleup` when it is present. The four scenarios are the
ones the notebooks need. The comment at the top of `verification.yaml` records these
reasons.

Artifacts. All arms read
`/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/artifacts/emotive/{ethiopia,pakistan}.hdf`,
not the stale `test_workflow` artifacts that the status quo names (see
[problem 1](#1-the-test_workflow-artifacts-are-stale)). The `emotive` artifacts are also
the ones that `model_spec.yaml` names by default.

Test resources. The two other status-quo problems changed the resources of the test
step in every arm: an archive node for the `/snfs1` CSV (commit ac64284) and 16 GB for
the four notebook kernels (commit 1e26969). Patrick Nast approved both changes. They are
described under [problems 2 and 3](#2-no-archive-constraint-for-the-snfs1-input).

### The notebook base-directory parameter

The five results notebooks in `tests/model_notebooks/results/` (facility_choice,
hemoglobin, maternal, neonatal and neonatal_checks_validation_context) hard-code the
shared results folder `/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/results/`
joined with `MODEL_RESULTS_DIR` (`emotive` on this branch). As committed, the status quo
test step therefore tests the latest `emotive` results, not the simulations that run
before it. Each arm needs to point the notebooks at its own runs.

Commit 8f5334a (A) adds one code cell tagged `parameters` to each notebook, just before
the cell that sets `base_results_dir`. The new cell holds `results_base_dir = None`. The
next cell uses `Path(results_base_dir)` when the parameter is set, and the shared folder
otherwise. Nothing else in the notebooks changes. `tests/model_notebooks/test_notebooks.py`
passes the parameter: in `test_results_notebook`, when the environment variable
`MNCNH_RESULTS_BASE_DIR` is set and not empty, the test gives `{"results_base_dir":
<value>}` to `NotebookTestRunner`, which papermill injects as a new cell tagged
`injected-parameters`. Without the variable, the notebooks behave as before.

Patrick Nast decided at G0 that this goes in as a commit on the MIC-7876 branch, not as a
separate pull request to `main`, and that S0 gets the same change on top of `main`. The
other option considered was to write the arm outputs under the shared results tree. The
parameter was chosen because it keeps each arm's outputs in scratch and does not touch
the shared tree.

### The results view

The notebooks expect a fixed layout under the base folder. They find their runs as
`<base>/<location>/<newest child>/results`: they list the location folders,
`maternal.ipynb` asserts that every entry in the base folder is a location folder, and
each notebook takes the newest child of `<base>/<location>/` and reads `results/` and
`model_specification.yaml` inside it. The YAML runner writes
`<out>/<location>/<timestamp>/`, which nearly fits. dagger writes each run to the step's
output key, for example `simulation/ethiopia/`, with no timestamp level.

`verification/mic-7876/tools/results_view.py` builds a folder with the
expected layout that holds only the runs of one arm:

```
python results_view.py --view VIEW_DIR --manifest MANIFEST_JSON \
    --run ethiopia=PATH --run pakistan=PATH
```

```
results_view/
    ethiopia/<timestamp> -> <resolved ethiopia run directory>
    pakistan/<timestamp> -> <resolved pakistan run directory>
```

`PATH` is either a run directory (it holds `results/` and `model_specification.yaml`) or
a folder whose only child folder is such a run directory, which is the YAML runner's
shape. The script creates `VIEW_DIR/<location>/<timestamp>` as a symlink to each resolved
run directory, and writes a JSON manifest with the link names (`links`), the resolved run
directories (`locations`) and the view folder (`view`). The comparison tool reads the
manifest. The script uses only the standard library, so the same file runs in arm S0's
conda environment and in the branch's `.venv`.

The link name matters. `ValidationContext` in `neonatal_checks_validation_context.ipynb`
parses the name of the folder that holds `results/` with `%Y_%m_%d_%H_%M_%S`. An early
version named every link `run`, which would have failed that notebook in every arm, S0
included. Each link is therefore named after the run's psimulate launch timestamp, which
comes from two places:

- In the YAML arms, the run folder is psimulate's own timestamped folder, so its name is
  the timestamp.
- In arm D, dagger names the run directory after the output key, so the script reads the
  timestamp from the `psimulate_run` field (`"<model name>/<timestamp>"`) of the
  `_SUCCESS` sentinel that dagger's simulation step writes into the run directory.

The second `--local` run of D (Slurm 16510079) built the links
`ethiopia/2026_11_29_14_20_00` and `pakistan/2026_11_29_14_24_03`, and
`neonatal_checks_validation_context` passed in it, which confirmed the timestamp naming.
Because the timestamps differ between arms, `compare_arms.py` replaces the link paths and
the rendered "Run Time" with placeholders before it compares notebook outputs (see
[Normalisation](#normalisation)).

The script has some safety rules. The manifest may not be inside the view, because the
notebooks require every entry in the view to be a location folder. A run path that holds
more than one child folder is an error, because the notebooks would take the newest, the
view would no longer say which run was tested, and the script will not guess. An existing
view is removed first only if it holds nothing but location folders of symlinks, and it
is removed one link and one empty folder at a time.

The YAML arms build the view inside the `results_tests` bash step, just before pytest,
because the YAML runner's pytest step type cannot set an environment variable or run a
command first. D builds it in a separate `results_view` step (see [Step
4](#step-4-the-results-view)). Its manifest, `results_view.json`, is a declared output,
and the view folder beside it is not declared, because dagger cannot declare a folder as
an output.

### Equivalence criteria

Patrick Nast accepted the proposed criteria at G0 and amended the test criterion at G3.
They are:

- Every expected output exists and is newer than the start of its arm.
- Each step produces the expected number of tasks.
- Each arm records the commit it ran (`head.txt`) and the resolved package versions (a
  `pip freeze` of each environment).
- Simulation results: each metric has the same set of `<task id>.parquet` files in both
  arms, and each pair of files is exactly equal after sorting. Any difference between S1
  and D is a failure. A difference between S0 and S1 is reported and explained.
- The saved model specification and the keyspace match once paths are normalised.
- Tests: every results notebook passes in every arm, on a Slurm node, with no skips,
  except `neonatal.ipynb` cell 58, which must fail identically in all arms. Requiring
  passes rules out two ways of getting "the same outcome" for the wrong reason:
  `pytest.skip` fires off Slurm and when `JENKINS_URL` is set, and two identical failures
  would also match.
- Executed notebooks are compared cell by cell on text and stream outputs, after
  arm-specific paths are normalised. Images, execution counts and timestamps are ignored.
- Live GBD queries and the `/snfs1` CSV are uncontrolled inputs.

Logs, timestamps, Jobmon ids, submission order and wall time are not compared. They are
reported as differences in orchestration.

`neonatal.ipynb` cell 58, the expected failure, asserts that, in every location, sex and
age group, the mean other-causes mortality risk under MMS scale-up is below baseline. At
2 draws one group of 8 fails: Pakistan, male, early neonatal, with 0.004227 under MMS
against 0.004223 at baseline (+0.09%). The other seven groups are between -0.75% and
-2.9%. The read-only diagnostic is
`verification/mic-7876/cluster/diagnose_neonatal_cell58.py`, with its output in
`verification/mic-7876/evidence/runs/cell58-diagnostic.txt`; the full table is under
[Neonatal cell 58 diagnostic](#neonatal-cell-58-diagnostic). The options and Patrick
Nast's decision are in the [run
history](#d-local-third-run-slurm-16510118-neonatal-cell-58).

Because the neonatal test fails by design, the `results_tests` task fails in every arm,
and no arm's Jobmon workflow ends with every task DONE. The expected end state is 161 of
162 Jobmon tasks DONE for the YAML arms (160 simulations, the guard and the test step)
and 4 of 5 steps succeeded for D, with the one failure being the expected neonatal test.
That is what each arm reached.

### The comparison script

`verification/mic-7876/tools/compare_arms.py` compares two arms. It
imports nothing from the MNCNH package and needs only pandas, pyarrow and PyYAML, so it
runs in any arm's environment.

```
python compare_arms.py ARM_A.json ARM_B.json [--strict] [--report REPORT.md] \
    [--expected-failure TEST_ID ...]
```

Each arm is described by a JSON file that the run script writes before it starts the
orchestrator:

```json
{
  "name": "s1",
  "view_manifest": "<arm>/view.json or <root>/verification/results_view.json",
  "junit": "<path to pytest.xml>",
  "executed_notebooks": "<clone>/tests/model_notebooks/results/executed",
  "started_at": "<ISO 8601 time with a time zone>"
}
```

The script finds the clone root from `executed_notebooks`, which must end in
`tests/model_notebooks/results/executed`. It reads the run directories from the view
manifest. It writes a markdown report to standard output, and to `REPORT.md` with
`--report`. Every check is listed with PASS or FAIL and a reason.

| Check | What it requires |
| --- | --- |
| 1. Locations | Both view manifests can be read and name the same locations. |
| 2. Result files | Per location and metric (`results/<metric>/*.parquet`), both arms have the same task file names, and each pair of files is equal under `pd.testing.assert_frame_equal(check_exact=True)` after the frames are put in a canonical order. The report gives the number of files compared. |
| 3. Freshness | Every result file, the JUnit report and every executed notebook of an arm is newer than the arm's `started_at`. No result file is missing that the other arm has, or that a task recorded in the run's `metadata/` folder should have written. |
| 4. Specification files | `model_specification.yaml` (required), and `keyspace.yaml` and `branches.yaml` when present, are equal as parsed YAML after normalisation. Every differing key is reported. |
| 5. JUnit | Each arm has exactly 5 test cases whose name contains `test_results_notebook`, with the same test ids in both arms. Every test passed, except a test named with `--expected-failure`, which must fail in both arms. |
| 6. Executed notebooks | Both arms have the same notebook files. Per notebook, the same number of cells, the same cell sources and the same text outputs after normalisation. Images, execution counts and metadata are ignored. Every differing cell is reported. |

The `_SUCCESS` sentinel and the `logs/` and `metadata/` folders of a run are not
compared. Check 3 uses only the file names in `metadata/`.

psimulate writes `metadata/<task id>.json` beside `results/` before it starts each task,
and it does not fail the run when a task fails. A task that failed in both arms would
leave no result file in either arm, so comparing the two listings of `results/` alone
would not find it. Check 3 therefore also reads the task ids in `metadata/`. The first
version of the script looked in `results/metadata/`, where nothing is written, so this
part of the check could never fire. That was found and fixed while the code was built
(Phase 2 of the plan), before the first cluster run.

Check 5 and check 6 work together for the expected failure. `--expected-failure TEST_ID`
(commit fcb3749, H) makes check 5 require that the named test end in a JUnit `failure` in
both arms. A pass, an error or a skip does not count, and a named test that did not run
at all is a failure of the check. The test may be named with or without its class, for
example `test_results_notebook[neonatal]`. Check 6 compares each cell's error output as
`<error name>: <error message>`, so the failure must be the same error in the same cell
in both arms. The traceback is left out, because it holds paths and colour codes.

Strict mode and report mode differ only in the exit status. Every check runs and is
reported in both modes.

| Exit status | Meaning |
| --- | --- |
| 0 | Every check passed. In report mode, every one of checks 1, 3 and 5 passed. |
| 1 | With `--strict`, any check failed. Without it, check 1, 3 or 5 failed. |
| 2 | An arm file is missing, is not valid JSON, lacks a field, has a `started_at` without a time zone, or has a bad `executed_notebooks` path; or both arms have the same name. |

Checks 1, 3 and 5 always decide the exit status because their failure means that a run
is incomplete, stale or broken. Checks 2, 4 and 6 report content. In report mode, which
is the S0 against S1 mode, a content difference is listed but does not fail the run.

### Normalisation

Some outputs change on every run or differ by arm without any difference in content.
Each normalisation below has a reason, and each was added because a real or synthetic
pair of arms showed the need.

| Where | What is normalised | Why |
| --- | --- | --- |
| Check 2 | Columns are sorted by name. Rows are sorted by every column except `value` (a stable sort). A named index is turned into columns first, and the index is reset. | The comparison must not depend on the order in which an arm writes rows or columns. The values themselves are compared exactly. |
| Checks 4 and 6 | The clone root becomes `<CLONE>`, the view folder `<VIEW>`, and each run directory `<RUN:location>`. Each path is replaced as given and in its resolved form. A relative path is used only in its resolved form, because a short relative path such as `.` would match ordinary text. The longest path is replaced first, and a path is not replaced where it is only the start of a longer name. | Each arm has its own clone, view and run folders. A run directory can lie inside another path of the same arm. The view folder must not match inside `view.json`. |
| Checks 4 and 6 | The view link `<view>/<location>/<timestamp>` also becomes `<RUN:location>`. | The link resolves to the run directory, so both are names for one folder. Before commit f671e62 the link had its own placeholder, and in S1 the resolved link shadowed the run directory's placeholder, so `results_directory` read `<VIEW>/ethiopia/<RUN>` in S1 and `<RUN:ethiopia>` in D. |
| Check 4 | The `results_directory` that psimulate recorded in `model_specification.yaml` becomes `<RUN:location>`. | dagger's simulation step runs psimulate into a scratch folder (`<run>.psimulate`) and then moves the run to its output path, so the recorded path differs from the run directory. |
| Check 4 | In `keyspace.yaml`, every list of scalars is sorted. | psimulate writes the keyspace's values in an order that varies from run to run, even between the two locations of one arm. Task ids come from each branch, not from this order. |
| Check 4 | YAML tags are read as plain values, and no constructor runs. | psimulate writes its YAML files with `yaml.dump`, which tags any Python object that reaches it. Only the values matter, and the comparison must not run code. |
| Check 6 | The rendered run time (`%b %d %H:%M %Y`) of each link timestamp becomes `<RUN_TIME>`. | `ValidationContext` prints a "Run Time" from the link name. The YAML runner and psimulate stamp runs at different moments, so the timestamps differ between arms. |
| Check 6 | The source of the cell tagged `injected-parameters` is replaced by one placeholder, and the cell keeps its place. | The cell holds only the arm's view folder, and papermill wraps a long path over several lines, so path replacement alone does not make it equal. |
| Check 6 | Terminal colour codes are removed. | Only so that the report shows readable lines. |
| Check 6 | Loguru timestamps become `<TIME>`. The pattern needs the fraction of a second and then either a UTC offset or loguru's ` \| ` separator. | Log lines carry the wall-clock time. The notebooks' log handler prints no UTC offset, which the first pattern required. The strict pattern keeps a date printed as data, such as a simulation event time, in the comparison. |
| Check 6 | `ipykernel_<pid>` becomes `ipykernel_<PID>`. | Warnings name the kernel's temporary cell file (`/tmp/ipykernel_<pid>/`), which holds the kernel's process id. |
| Check 6 | ` at 0x...` memory addresses become ` at <ADDR>`. | Object reprs carry their memory address, which changes on every execution. |

The first comparison of the real arms (Slurm job 16558792, script at 1e26969) found every
result file equal, but failed the two strict pairs on checks 4 and 6. A diagnosis with
`verification/mic-7876/cluster/local_notebook_check.py`, which runs the script's notebook
and specification checks on local copies of the arms, showed that each failure was a gap
in the script, not a difference between arms. The five gaps were the keyspace order, the
view link shadowing the run's placeholder, papermill's wrapping of the injected path,
loguru lines without a UTC offset, and `ipykernel_<pid>`. Commit f671e62 (J) normalises
each of them, as the table above shows.

### How the comparison script was tested

`verification/mic-7876/tests/test_compare_arms.py` has one shared fixture that writes two small
synthetic arms, `s1` and `d`, with two locations, two task ids and the five notebooks.
The arms differ in every way that the normalisation must absorb: every path, the link
timestamps and rendered run times, the row and column order of the result frames, the
keyspace order, the recorded `results_directory`, log timestamps with and without an
offset, memory addresses, kernel process ids, and papermill's wrapping of the injected
parameter. There are five tests:

- identical arms pass under `--strict`, with no FAIL line in the report;
- a test named with `--expected-failure` that passes fails the comparison, and passes
  once it fails in both arms, while the same failures without the option fail it;
- a value perturbed by `1e-12` fails under `--strict` and is only reported without it;
- a task file missing in both arms fails, which only the `metadata/` listing can show;
- a stale result file and a stale executed notebook each fail check 3.

After commit f671e62, a mutation check showed that switching off any one of the
normalisations makes the identical-arms test fail.

From the repository root, `pytest verification/mic-7876/tests -p no:cacheprovider -n0`
runs the five tests. `conftest.py` puts `verification/mic-7876/tools` on the import path,
because the tools are scripts and not part of the package. All five pass at d7511d5.

## Reproducing the runs

This section gives the steps that produced the evidence in
`verification/mic-7876/evidence/`, in the order they were run, with the commands, the
outputs and the times. It describes the scripts in `verification/mic-7876/cluster/` as
committed in c4eeee9, which are the copies that ran on the cluster. They check out
1e26969 and use its paths. To reproduce Option 1, take the scripts from that commit,
for example with `git show c4eeee9:verification/mic-7876/cluster/run_s1.sh`.

The scripts at the head of the branch are not the ones to use for this. The head holds
the scripts of Option 4, the one-location slice: `run_arm.sh` runs any arm at a commit
given on the command line, and `compare.sh` compares the arms. They replaced the Option 1
run scripts, which commit ec18723 had pinned to 19f5ae2 and which nobody ran in that
form. The head of the branch also includes `main`'s PR #425, which rewrote
`hemoglobin.ipynb` and changed one line of `maternal.ipynb`, so a run from the head is
a new run of different notebooks and does not reproduce Option 1.

### Before you start

The scripts and the two workflow YAMLs hard-code the scratch root

```
R=/mnt/share/scratch/users/pnast/mic-7876
```

`workflow_s0.yaml` and `workflow_s1.yaml` also name it in `output_directory`, in each
step's `environment` and in the `results_tests` command. The scripts also clone
`https://github.com/ihmeuw/vivarium_gates_mncnh.git` and name the branch
`pnast/mic-7876/dagger-pipeline`. The definition for arm D takes its output root from
`MNCNH_PIPELINE_ROOT` and needs no change.

To reproduce the runs under another root, the following changes are needed. This list
comes from reading the scripts; it has not been tested as a procedure.

1. Change the root in every place it is written out:
   - `S` in `build_branch.sh` and `build_s0.sh`;
   - `R` in `run_s0.sh`, `run_s1.sh`, `run_d_bridge.sh`, `run_d_local.sh` and
     `run_compare.sh`;
   - the `#SBATCH -o` line of every Slurm script (`build_branch.sh`, `build_s0.sh` and
     the five `run_*.sh` scripts), because sbatch does not expand shell variables there;
   - `R` in `list_specs.py` and `local_notebook_check.py`;
   - the paths in both workflow YAMLs.
2. Commit the YAML change on a branch, because the guard step requires a clean tree and
   the run scripts check out fixed commits. Push that branch to a remote that the
   cluster can clone. The scripts clone from the GitHub URL above and fetch from it as
   `origin`, so a commit that is not on that remote is not found: `prepare_s0.sh` fails
   at `git diff "$A" "$G"`, and `run_compare.sh` fails at its checkout.
3. Name the new branch in place of `pnast/mic-7876/dagger-pipeline`: `BRANCH` in
   `build_branch.sh` and `prepare_s0.sh`, and the `--branch` of the clone command in
   `run_s1.sh`, `run_d_bridge.sh` and `run_d_local.sh`.
4. Change the pinned commits: `COMMIT` in `run_s1.sh`, `run_d_bridge.sh` and
   `run_d_local.sh`, `G` in `prepare_s0.sh` and the commit in `run_compare.sh`.

You also need:

- a Slurm account that can charge `proj_simscience` on `all.q`, and access to archive
  nodes (the `archive` Slurm feature);
- read access to the `emotive` artifacts under `/mnt/team` and to `/snfs1`;
- GBD access from compute nodes, which the notebooks use through `vivarium_gbd_access`
  (S1 and D) or `db_queries` (S0);
- conda at `$HOME/miniconda3`, which `main`'s `make build-env` uses for S0;
- the folder `$R/logs`, which must exist before the first `sbatch`, because each script
  writes its Slurm log to `$R/logs/%x-%j.out`;
- a copy of `prepare_s0.sh` at `$R/scripts/prepare_s0.sh`, because `run_s0.sh` calls it
  there.

From the repository root, before Step 1:

```
mkdir -p $R/logs $R/scripts
cp verification/mic-7876/cluster/prepare_s0.sh $R/scripts/
```

The arms must run one after another. They share the kernel registrations in `~/.local`,
the user's Jobmon workflows and the newest-timestamp pick of the notebooks.

### Scratch layout

After all runs, the scratch root holds the following. Folders that end in `-failed-N`
keep earlier failed attempts as evidence.

```
$R/
  bin/uv                      uv 0.13.6, installed by build_branch.sh
  uv-cache/  uv-python/       uv's cache and Python installs
  s0-constraints.txt          jobmon_installer_ihme>=10.12.0,<10.13 (build_s0.sh)
  logs/                       Slurm logs and pip freezes (branch, s0_simulation, s0_artifact, s1, d, d-local)
  scripts/prepare_s0.sh       called by run_s0.sh
  envs/s0_simulation          S0 simulation environment (main's make build-env)
  envs/s0_artifact            S0 artifact environment (main's make build-env)
  clones/branch/              build_branch.sh's clone and .venv; used by run_compare.sh
  clones/s0/                  build_s0.sh's clone of main; the S0 environments install it in editable mode
  clones/s1/  clones/d/  clones/d-local/    one clone and .venv per arm
  arms/s0/  arms/s1/
    arm.json  head.txt
    out/<location>/<timestamp>/     the YAML runner's psimulate runs
    view/<location>/<timestamp>     symlinks built by results_view.py
    view.json  pytest.xml
  arms/d/  arms/d-local/
    arm.json  head.txt
    root/.dagger/verification/      dagger's state
    root/verification/
      guard/head.txt
      simulation/<location>/        collected psimulate runs, with _SUCCESS
      results_view/<location>/<timestamp>
      results_view.json
      results_tests/pytest.xml
  compare/                    first comparison reports (Slurm 16558792)
  compare-2/                  final comparison reports (Slurm 16561896)
```

The executed notebooks of each arm are written into its clone, at
`R/clones/<arm>/tests/model_notebooks/results/executed/`, as the status quo writes them.

### Step 1: build the environments

```
sbatch verification/mic-7876/cluster/build_branch.sh
sbatch verification/mic-7876/cluster/build_s0.sh
```

`build_branch.sh` (8 cores, 32 GB, 3 h limit) installs uv 0.13.6 into `$R/bin` if it is
missing, clones the branch `pnast/mic-7876/dagger-pipeline` to `$R/clones/branch`, runs
`uv sync --locked` and writes `$R/logs/branch-freeze.txt`. It then checks the imports and
versions, runs the bridge's `check_environment("slurm")`, parses both status quo YAMLs
with the vivarium-dagger YAML runner, runs `dagger --help` and `psimulate --help`, makes
one GBD call from the compute node, and runs the fast tests. It refuses to run if
`$R/clones/branch` exists. It clones the tip of the branch, not a pinned commit. When it
ran, the tip was b1124e8.

`build_s0.sh` (8 cores, 32 GB, 4 h limit) clones MNCNH to `$R/clones/s0`, checks out
`main` at 329c8002f, and runs `main`'s own `make build-env` twice, for `type=simulation`
and `type=artifact`, into `$R/envs/s0_simulation` and `$R/envs/s0_artifact`, with the
Jobmon `UV_CONSTRAINT` described under [The S0 environments](#the-s0-environments). It
writes a freeze of each environment, checks the imports and versions, parses both YAMLs
with the vivarium-cluster-tools 4.10 runner, and runs the fast tests in each environment.

`build_branch.sh` switches to `set +e` before its GBD call and fast tests, and
`build_s0.sh` before its fast tests, so each job exits 0 even if those fail. Read the
`GBD exit` line (branch build only) and the `pytest exit` lines in the log.

The G1 builds were Slurm jobs 16510001 (branch) and 16510002 (S0). Their times and check
results are under [Cluster smoke checks (G1)](#cluster-smoke-checks-g1).

Optionally, before the first run of arm D, check the definition without running it with
`dagger show`, `dagger preview` and `dagger graph`, with `MNCNH_PIPELINE_ROOT` set to a
scratch folder such as `$R/preview`. [What `dagger show`, `preview` and `graph`
print](#what-dagger-show-preview-and-graph-print) gives the output of that check at
249f886.

### Step 2: prepare the S0 tree

S0 is `main` at 329c8002f plus only the verification changes: commit 8f5334a (A, the
notebooks' parameter cell and its wiring in `test_notebooks.py`) and the verification-only
files of commits B, E, F, G and I (the branch file, the two workflow YAMLs and the
results view). It does not get the comparison script or the dagger definition, which S0
does not run.

The first plan was to cherry-pick the commits. That worked in a laptop clone, where the
only conflict was the import block of `test_notebooks.py`, but it failed on the cluster
(Slurm job 16527672; see [Run history](#the-arm-chain-and-the-s0-setup-failure-slurm-16527672)).

`prepare_s0.sh CLONE` replaces the cherry-picks with patches and checked edits, and stops
at the first step that does not apply:

1. It refuses unless `CLONE` is a clean checkout of 329c8002f, then fetches the branch.
2. It applies commit A's notebook hunks with `git diff 8f5334a^ 8f5334a --
   tests/model_notebooks/results/`, `git apply --check` and `git apply`.
3. It edits `main`'s `test_notebooks.py` with a checked text edit. It adds `import os`
   beside `import shlex` and adds the parameter wiring inside `test_results_notebook`
   only, keeping `main`'s `environment_type="artifact"`. The same body appears in other
   test functions, so the edit is confined to that function, and it fails if the text is
   not as expected.
4. It applies the verification-only files at their state in 1e26969 as one patch from
   8f5334a, with `git apply --check` first. The files are `branches/verification.yaml`,
   `model_specifications/verification/`, `tools/verification/__init__.py` and
   `tools/verification/results_view.py`. In the script this commit is held in a variable
   named `G`, although it is commit I.
5. It asserts that each of the five notebooks has exactly one `parameters` cell.
6. It commits the result, so that the guard step sees a clean tree, and fails if the tree
   is not clean afterwards.

It was tested on a throwaway cluster clone before use (11 files, 658 insertions and 5
deletions). In the S0 run, the commit it made was 9855486, which `R/arms/s0/head.txt`
records. The commit carries the time it was made, so a new run is expected, though this
was not tested, to produce a different hash for the same tree.

You do not run `prepare_s0.sh` yourself. `run_s0.sh` calls the copy at
`$R/scripts/prepare_s0.sh` that you made under [Before you start](#before-you-start).

### Step 3: run the arms

Run arm d-local first, on its own, and let it finish:

```
sbatch verification/mic-7876/cluster/run_d_local.sh
```

In the work, d-local ran before the other arms: G2 approved it as the first cluster run,
and its runs were reviewed at G3. `run_compare.sh` compares it against D, so all four
arm folders, including `$R/arms/d-local`, must exist before [Step
4](#step-4-compare-the-arms). The d-local description at the end of this step gives the
details.

The other three arms were submitted as one chain with Slurm `afterany` dependencies, in
the order S1, D, S0, then the comparison. The order planned at G3 was S0, S1, D, with D
through the bridge last so that a bridge defect could not hold up the YAML arms. S0 moved
to the end because its first submission failed at setup and it was resubmitted after D
(see [Run history](#the-arm-chain-and-the-s0-setup-failure-slurm-16527672)). The re-run
chain kept that order. `afterany` starts each job whatever the previous job's exit
status, so a failed D would not stop S0 from starting. This also matters because, with
the expected neonatal failure, every arm ends with a failed test step. The submission
command lines were not recorded; this is their form:

```
s1=$(sbatch --parsable verification/mic-7876/cluster/run_s1.sh)
d=$(sbatch --parsable --dependency=afterany:$s1 verification/mic-7876/cluster/run_d_bridge.sh)
s0=$(sbatch --parsable --dependency=afterany:$d verification/mic-7876/cluster/run_s0.sh)
sbatch --dependency=afterany:$s0 verification/mic-7876/cluster/run_compare.sh
```

| Order | Arm | Slurm job | Jobmon workflow |
| --- | --- | --- | --- |
| 1 | S1 | 16558789 | 660790 |
| 2 | D (through the bridge) | 16558790 | 660797 |
| 3 | S0 | 16558791 | 660810 |
| 4 | compare | 16558792 (first); 16561896 (final, submitted separately after commit f671e62) | none |

The three arm scripts in the chain share a pattern. Each asks for 1 core, 4 GB and 12
hours, because the job only holds the orchestrator while Jobmon runs the work. Each
refuses with exit 1 if its arm folder already exists, and `run_s1.sh` and
`run_d_bridge.sh` also refuse if their clone exists, so a re-run needs the old folders
moved aside. Each writes `head.txt` and an `arm.json` whose `started_at` is taken just
before the orchestrator starts, after the clone and `uv sync` (for S0, after
`prepare_s0.sh`). Each ends with `exec`, so the job's exit status is the orchestrator's.
The record lists the outcome of each task and step, not the Slurm exit codes. Because
`results_tests` fails by design, every arm job is expected to exit non-zero, but this
was not checked. The outcomes of
the final runs are under [Re-runs](#re-runs-slurm-16558789-16558790-and-16558791).

Arm S1, `run_s1.sh`. The script clones the branch to `$R/clones/s1`, checks out 1e26969
detached, runs `uv sync --locked -q`, writes `$R/logs/s1-freeze.txt`, puts the `.venv` on
`PATH`, and runs:

```
dagger run -c src/vivarium_gates_mncnh/model_specifications/verification/workflow_s1.yaml
```

The YAML runner from vivarium-dagger 663016de1 puts each of the 160 simulation tasks in
one Jobmon workflow, with 4 GB, 20 minutes and two attempts each. The `results_tests`
step builds the view and runs pytest with 16 GB and 4 cores on an archive node. Expected
outputs: `R/arms/s1/out/<location>/<timestamp>/`, `R/arms/s1/view/`,
`R/arms/s1/view.json` and `R/arms/s1/pytest.xml`.

Arm D, `run_d_bridge.sh`. The script clones to `$R/clones/d`, checks out 1e26969, syncs,
writes the freeze, sets `MNCNH_PIPELINE_ROOT=$R/arms/d/root`, and runs:

```
.venv/bin/dagger run -c vivarium_gates_mncnh.pipelines.verification -P proj_simscience
```

Through the bridge, each dagger step is one Jobmon task. Each simulation step holds a
node (4 GB, 4 h) while psimulate runs its own nested Jobmon workflow with the same
per-task settings as the YAML runner. Expected outputs are under
`R/arms/d/root/verification/` as listed in the scratch layout. To see whether the silent
retry of `simulation[pakistan]` happens in a new run, check the task instances of each
simulation step with Jobmon's `task_status` (see [The bridge silently
retried](#the-bridge-silently-retried-simulationpakistan)).

Arm S0, `run_s0.sh`. This arm does not clone. It runs in `$R/clones/s0`, for the reason
given under [The S0 environments](#the-s0-environments). The script puts
`$R/envs/s0_simulation/bin` first on `PATH`, refuses unless the clone is a clean checkout
of 329c8002f, runs `prepare_s0.sh`, and links `.venv/vivarium_gates_mncnh_artifact` to
`$R/envs/s0_artifact`. It then runs:

```
dagger run -c src/vivarium_gates_mncnh/model_specifications/verification/workflow_s0.yaml
```

The `dagger` here is vivarium-cluster-tools 4.10.0's. The simulation steps run in the
simulation environment, and the guard and `results_tests` run in the artifact
environment, as `main` runs its notebook tests. Expected outputs have the same shape as
S1's, under `R/arms/s0/`.

Because `prepare_s0.sh` commits on top of 329c8002f, a second S0 run needs the clone
returned to a clean checkout of 329c8002f first. The record does not say how the clone
was reset after the failed attempt 16527672.

Arm d-local, `run_d_local.sh`. This arm ran first: G2 approved it, and its runs were
reviewed at G3. The script asks for 4 cores, 16 GB, 8 hours and an archive node
(`#SBATCH -C archive`), because with `--local` every step runs inside this allocation,
including the notebook tests. psimulate still submits its own Jobmon workflow for the
simulations. It clones to `$R/clones/d-local`, sets
`MNCNH_PIPELINE_ROOT=$R/arms/d-local/root`, and runs:

```
.venv/bin/dagger run -c vivarium_gates_mncnh.pipelines.verification --local
```

The script in the repository is pinned to 1e26969, as are `run_s1.sh` and
`run_d_bridge.sh`. The d-local run used in the comparison was Slurm job 16510118 at
5e1fffb, so a reader who re-runs the script will not reproduce exactly that run. The two
later commits change only the comparison script and its test (fcb3749) and the memory
request of `results_tests` (1e26969), which a `--local` run does not use, because its
steps run inside the job's allocation. The [run
history](#d-local-third-run-slurm-16510118-neonatal-cell-58) gives the outcome of
16510118 and of the earlier attempts.

### Step 4: compare the arms

```
sbatch verification/mic-7876/cluster/run_compare.sh
```

The script (2 cores, 16 GB, 2 h limit) runs in `$R/clones/branch`, fetches, checks out
f671e62 detached, and runs `compare_arms.py` from that clone's `.venv` three times, each
with `--expected-failure "test_results_notebook[neonatal]"`:

```
compare_arms.py $R/arms/s1/arm.json $R/arms/d/arm.json --strict ...
compare_arms.py $R/arms/s0/arm.json $R/arms/s1/arm.json ...
compare_arms.py $R/arms/d-local/arm.json $R/arms/d/arm.json --strict ...
```

Each report goes to `$R/compare-2/<a>-vs-<b>.md`, and the script prints one line per
comparison with its exit status. The script does not use `set -e`, so all three
comparisons run, and the job's own exit status does not reflect them. Read the printed
lines. The comparison runs as a batch job because it reads every parquet file of both
arms over NFS. A self-comparison of d-local on the login node timed out after 280 s.

The final comparison was Slurm job 16561896. Its reports are in
`verification/mic-7876/evidence/comparison/` as `s1-vs-d.md`, `s0-vs-s1.md` and
`d-local-vs-d.md`. The record does not give its run time. [Results](#results) gives what
they show.

To diagnose a failing comparison, `verification/mic-7876/cluster/local_notebook_check.py`
runs checks 4 and 6 on local copies of the arms, using the cluster paths for the
normalisation, and `dump_cell_diffs.py` writes every differing cell in full after
normalisation. `list_specs.py` prints the `model_specification.yaml` path of every
location run of the four arms, which is useful when copying them.

### Times

| Job | What | Time |
| --- | --- | --- |
| 16510001 | branch environment build and checks | about 8 min |
| 16510002 | S0 environment builds and checks | about 14 min |
| 16510118 | d-local | 15.1 min |
| 16558789 | S1 | about 20 min |
| 16558790 | D through the bridge | about 20 min |
| 16558791 | S0 | about 19 min |
| 16561896 | comparison | not recorded |

The S1, D and S0 times are derived, not measured directly. Each runs from the arm's
`started_at` to the end of its pytest session, which is the JUnit `timestamp` plus the
suite time: S1 from 21:56:30 to about 22:16:32 (pytest 285.8 s), D from 22:19:24 to about
22:39:12 (291.8 s), and S0 from 22:39:47 to about 22:58:59 (290.8 s). They leave out the
Slurm queue wait and, for S1 and D, the clone and `uv sync` before `started_at`. In the
final runs the notebook tests ran on gen-slurm-sarchive-p0262 (S1 and D) and
gen-slurm-sarchive-p0288 (S0).

## Run history

This section lists every cluster run of MIC-7876 in the order it happened. For each run
it gives the Slurm job id, what happened, the diagnosis, the fix commit and the decision
that Patrick Nast took.

### Summary of the runs

| Slurm job | Run | Commit | Outcome |
| --- | --- | --- | --- |
| 16510001 | Build the branch environment (arms S1 and D) | b1124e8 | Built; smoke checks passed |
| 16510002 | Build the S0 environments from `main` | `main` 329c800 | Built; smoke checks passed |
| 16510008 | d-local, first run | 249f886 (D) | Every simulation failed in setup: stale artifacts |
| 16510079 | d-local, second run | f599214 (E) | 4 of 5 steps; 3 of 5 notebooks passed |
| 16510118 | d-local, third run | 5e1fffb (G) | 4 of 5 notebooks passed; neonatal cell 58 failed |
| 16527672 | S0, first submission | `main` 329c800 | Failed at setup (exit 128), nothing ran |
| 16527673 | S1, first run | 5e1fffb (G) | 160 simulations done; tests killed for memory |
| 16527674 | D through the bridge, first run | 5e1fffb (G) | 4 of 5 steps; tests killed for memory; silent retry |
| 16527675 | Comparison | fcb3749 (H) | Cancelled before it ran |
| 16527678 | S0, second submission | `main` 329c800 | Held, then cancelled |
| 16527679 | Comparison | fcb3749 (H) | Held, then cancelled |
| 16558789 | S1, re-run | 1e26969 (I) | 4 of 5 notebooks passed, neonatal failed as expected |
| 16558790 | D through the bridge, re-run | 1e26969 (I) | 4 of 5 notebooks passed, neonatal failed as expected; silent retry again |
| 16558791 | S0 | 9855486 (`main` plus verification files at I) | 4 of 5 notebooks passed, neonatal failed as expected |
| 16558792 | First comparison | 1e26969 (I) | All result files equal; strict pairs failed on gaps in the comparison tool |
| 16561896 | Final comparison | f671e62 (J) | All three pairs exit 0 |

### Environment builds (Slurm 16510001 and 16510002)

After G1, `cluster/build_branch.sh` and `cluster/build_s0.sh` built the environments.
Both succeeded, and every smoke check passed. [Cluster smoke checks
(G1)](#cluster-smoke-checks-g1) gives the details. Before the first cluster run, `dagger
show`, `dagger preview` and `dagger graph` ran on the cluster login node at 249f886 (see
[What `dagger show`, `preview` and `graph`
print](#what-dagger-show-preview-and-graph-print)).

### d-local, first run (Slurm 16510008): stale artifacts

`cluster/run_d_local.sh` ran arm D with `--local` from a fresh clone at 249f886. dagger
behaved as designed. The guard succeeded, both simulation steps failed, and
`results_view` and `results_tests` did not run. dagger's message named each failed step,
the count ("psimulate finished 0 of 16 simulations"), the partial run and psimulate's
worker-log folder.

All 32 simulation tasks failed in component setup on the missing key
`risk_effect.hemorrhage_hemoglobin_shift.pph_shift_0_6w` in
`artifacts/test_workflow/ethiopia.hdf`. [Problem 1](#1-the-test_workflow-artifacts-are-stale)
gives the diagnosis, the artifact survey, and Patrick Nast's decision to move all three
arms to `artifacts/emotive` in commit f599214 (E). The failed run's folders were moved to
`R/arms/d-local-failed-1` and `R/clones/d-local-failed-1`.

### d-local, second run (Slurm 16510079): `/snfs1` and a noise check

The run used f599214 on node gen-slurm-sexec-p0157 and took 15.7 minutes. The guard
passed. Both stock simulation steps passed, with all 32 simulations finished and
collected, at about 4 minutes of wall time per location. `results_view` built links named
after the psimulate timestamps that it read from `_SUCCESS` (`ethiopia/2026_11_29_14_20_00`
and `pakistan/2026_11_29_14_24_03`). `results_tests` passed 3 of 5 notebooks:
facility_choice, maternal and neonatal_checks_validation_context. The last one uses
`ValidationContext`, so this run confirmed that the links must carry the timestamp name.

Two notebooks failed:

- `hemoglobin.ipynb` cell 23 (source index 20) could not read the CSV under `/snfs1`,
  because the tests ran on an exec node. [Problem
  2](#2-no-archive-constraint-for-the-snfs1-input) describes it.
- `neonatal.ipynb` cell 57 (source index 54) asserts that MMS scale-up (the
  `mms_total_scaleup` scenario) lowers other-causes mortality risk in at least
  85% of strata. The notebook itself calls this check noisy, and it was tuned on 10
  seeds. The run used 2 seeds.

Patrick Nast decided on both. Commit ac64284 (F) runs the results tests on archive nodes
in every arm. Commit 5e1fffb (G) sets `random_seed_count: 10`, the count in
`scenarios.yaml`. That is 80 simulations per location and 160 per arm. The second run's
folders were moved aside under the name `d-local-failed-2`, in the same way as the first
run's.

During this run, a self-comparison of the d-local arm with `compare_arms.py` on the login
node timed out after 280 s, because it reads every parquet file in both arms over NFS.
All later comparisons ran as batch jobs.

### d-local, third run (Slurm 16510118): neonatal cell 58

The run used 5e1fffb on the archive node gen-slurm-sarchive-p0262 and took 15.1 minutes.
The guard, both simulation steps (160 simulations, about 4 minutes of wall time per
location) and the results view passed. 4 of 5 notebooks passed: hemoglobin now that the
tests ran on an archive node, and neonatal cell 57 at 10 seeds. The tests ran in the
job's 16 GB allocation and peaked at a MaxRSS of 11.2 GB. This run is the d-local arm of
the final comparison, and it started at 2026-11-29T14:46:18-08:00.

`neonatal.ipynb` cell 58 failed. It asserts that the mean other-causes mortality risk
under MMS scale-up is lower than baseline in every location, sex and age group. A
read-only diagnostic (`cluster/diagnose_neonatal_cell58.py`, run as a 2-core srun) found
one group of 8 where it is not. The table is under [Neonatal cell 58
diagnostic](#neonatal-cell-58-diagnostic).

The options were to raise `input_draw_count` to 10 (800 simulations per arm, about five
times the cost), to raise `population_size`, or to keep the scale and amend the
criterion. Patrick Nast chose the third option at G3. The reduced scale stays at 2 draws,
10 seeds and 4 scenarios, and the test criterion became: every results notebook passes
in every arm, except `neonatal.ipynb` cell 58, which must fail identically in all arms,
with the diagnostic attached. Commit fcb3749 (H) adds `compare_arms.py
--expected-failure TEST_ID` (see [The comparison script](#the-comparison-script)).

### The arm chain and the S0 setup failure (Slurm 16527672)

At G3, Patrick Nast approved the arm runs (Phase 4 of the plan). The chain was submitted
with Slurm `afterany` dependencies: S0 (16527672), S1 (16527673), D through the bridge
(16527674) and the comparison (16527675). The arms ran at 5e1fffb and the comparison at
fcb3749.

S0 failed at setup with exit 128 before it ran anything. On the cluster clone,
cherry-picking commit A onto `main` aborted while merging
`neonatal_checks_validation_context.ipynb`, with "add_cacheinfo failed to refresh", and
the working file came out with mode 755 against `main`'s 644. The same cherry-pick had
worked in a laptop clone. `.gitattributes` sets `merge=jupyternotebook` for notebooks. An
unconfirmed guess is that this merge driver (nbdime) is configured on the laptop and not
on the cluster. The script's `|| true` after the cherry-pick hid the first
failure, but `set -e` stopped it at the next step, so no run used a broken tree.

The fix is `cluster/prepare_s0.sh`, described under [Step 2](#step-2-prepare-the-s0-tree).
It was tested on a throwaway cluster clone (11 files, +658 and -5 lines), and `run_s0.sh`
now calls it. The pending comparison 16527675 was cancelled. S0 was resubmitted as
16527678 to run after D, and the comparison as 16527679 to run after S0, so the order
became S1, D, S0, comparison.

### S1, first run (Slurm 16527673): tests killed for memory

S1 ran `workflow_s1.yaml` through the YAML runner of vivarium-dagger 663016de1. 161 of
162 Jobmon tasks were DONE, including all 160 simulations (62 metrics with 80 task files
each, per location). The results view built with the links `2026_11_29_19_18_52`. The
Jobmon workflow id of this run is not recorded.

The one failed task was `results_tests`. Slurm killed both of its Jobmon attempts
(16528245_1 and 16528881_1) with `OUT_OF_MEMORY` at 2 GB (see [problem
3](#3-2-gb-for-four-notebook-kernels)). The record says that maternal,
facility_choice and neonatal_checks_validation_context died partway with
`DeadKernelError`, that hemoglobin passed, and that neonatal reached its expected failure
at cell 58. The JUnit report that the run left behind records four failures and one
error, and the error is hemoglobin's pytest-xdist worker crash. Whether the two
describe different attempts could not be confirmed.

The `--local` runs had passed because their tests ran in a 16 GB allocation. S0
(16527678) and the comparison (16527679) were put on hold with `scontrol hold` so that S0
would not hit the same limit.

### D through the bridge, first run (Slurm 16527674, Jobmon workflow 660770)

This was the first run of real MNCNH simulation steps through the dagger Jobmon bridge
(MIC-7801 had run a toy model). It took 13.5 minutes. Four of its five steps succeeded:
the guard, `simulation[ethiopia]`, `simulation[pakistan]` and `results_view`. psimulate's
own workflows were 660771 (Ethiopia) and 660772 (Pakistan). `results_tests` failed with
the same 2 GB `OUT_OF_MEMORY` as S1 (Slurm 16531773_1 and 16531779_1, both asking for
2 GB). The kernels died, and hemoglobin failed too. Jobmon also retried
`simulation[pakistan]` without dagger reporting it; [The bridge silently
retried](#the-bridge-silently-retried-simulationpakistan) describes that retry.

Patrick Nast decided to raise the test memory and to hold the two candidate dagger
tickets. Commit 1e26969 (I) sets `results_tests` to 16 GB in both YAML arms and in the
definition, against the measured peak of 11.2 GB. The run scripts were pinned to
1e26969, and `prepare_s0.sh` takes the verification files at that commit. The failed S1
and D attempts were moved to `R/arms/*-failed-1` and `R/clones/*-failed-1`, and the held
jobs 16527678 and 16527679 were cancelled. The re-run chain used `afterany` dependencies:
S1 (16558789), D through the bridge (16558790), S0 (16558791) and the comparison
(16558792).

### Re-runs (Slurm 16558789, 16558790 and 16558791)

S1 (16558789, Jobmon workflow 660790) had 161 of 162 Jobmon tasks DONE, with 1 retry.
The record does not say which task was retried. 4 of 5 notebooks passed, neonatal failed
as expected, and no kernel died at 16 GB. The links were `2026_11_29_21_56_49` for both
locations.

D through the bridge (16558790, Jobmon workflow 660797) had 4 of 5 steps succeed.
`results_tests` failed only on the expected neonatal test, and 4 of 5 notebooks passed.
The silent retry of `simulation[pakistan]` happened again. The links were
`2026_11_29_22_21_15` (Ethiopia) and `2026_11_29_22_22_34` (Pakistan).

S0 (16558791, Jobmon workflow 660810) ran with vivarium-cluster-tools 4.10.0's YAML
runner from the tree that `prepare_s0.sh` built: commit 9855486, which is `main` 329c800
plus the verification changes. 161 of 162 Jobmon tasks were DONE, 4 of 5 notebooks
passed, and neonatal failed as expected. Both links were named `2026_11_29_22_40_03`. Its
tests ran on gen-slurm-sarchive-p0288.

In each re-run the one task that did not end DONE is `results_tests`. For D the record
says so directly. For S1 and S0 it follows from the counts: the notebook tests ran, and
the YAML runner starts a step only after every task of the step before it is done. The
likely reason, which is an inference, is that pytest exits non-zero because the neonatal
test fails as expected, so Jobmon marks the task as failed even though the outcome is
the one the criterion requires.

### Comparisons (Slurm 16558792 and 16561896)

The first comparison (16558792) ran `compare_arms.py` at 1e26969. Check 2 passed in all
three pairs: every result file was equal. Checks 1, 3 and 5 also passed. Checks 4 and 6
failed in the two strict pairs. In S1 against D, 9 items failed: `model_specification.yaml`
for both locations, `keyspace.yaml` for both locations and all five notebooks. In d-local
against D, 7 items failed: both `keyspace.yaml` files and all five notebooks. A diagnosis
on local copies of the arms (`cluster/local_notebook_check.py`) found that each of these
failures was a gap in the comparison tool and not a difference between the arms. Commit
f671e62 (J) closes the five gaps (see [Normalisation](#normalisation)).

The final comparison (16561896) ran `cluster/run_compare.sh` at f671e62, with
`--expected-failure "test_results_notebook[neonatal]"`. All three pairs exited 0. Its
reports are in `evidence/comparison/`.

At G4, on 2026-11-30, Patrick Nast accepted the comparison result as the Option 1
equivalence evidence. He also decided that the walkthrough goes on this MNCNH branch
under `verification/mic-7876/`, and that Option 4 comes next after its own scoping
decision.

## Results

### Final arm comparison

Four arms took part in the final comparison. Each one ran the same [reduced
run](#the-reduced-run) on the `artifacts/emotive` artifacts. [The arms](#the-arms)
describes the code, environment and orchestrator of each.

| Arm | Slurm job | Jobmon workflow | Commit | Started (from the arm file) |
| --- | --- | --- | --- | --- |
| S1 | 16558789 | 660790 | 1e26969 | 2026-11-29T21:56:30-08:00 |
| D (through the bridge) | 16558790 | 660797 | 1e26969 | 2026-11-29T22:19:24-08:00 |
| S0 | 16558791 | 660810 | 9855486 (`main` 329c800 plus verification changes) | 2026-11-29T22:39:47-08:00 |
| d-local | 16510118 | none (steps run in the allocation) | 5e1fffb | 2026-11-29T14:46:18-08:00 |

The six checks of `compare_arms.py` are described under [The comparison
script](#the-comparison-script).

The final comparison was Slurm job 16561896, with `compare_arms.py` at f671e62:

| Pair | Mode | 1 Locations | 2 Result files | 3 Freshness | 4 Specs | 5 Tests | 6 Notebooks | Exit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 against D | strict | pass | 124 metric folders, 9,920 file pairs, 0 differ | pass | 6 of 6 equal | 4 passed, neonatal failed as expected, in both arms | 5 of 5 equal | 0 |
| d-local against D | strict | pass | 124 metric folders, 9,920 file pairs, 0 differ | pass | 6 of 6 equal | 4 passed, neonatal failed as expected, in both arms | 5 of 5 equal | 0 |
| S0 against S1 | report | pass | 124 metric folders, 9,920 file pairs, 0 differ | pass | 6 of 6 equal | 4 passed, neonatal failed as expected, in both arms | 5 notebooks differ, 47 cell parts, all explained | 0 |

The counts come from the reports in `verification/mic-7876/evidence/comparison/`. Each
location has 62 metrics, and each metric folder holds 80 task files, one per simulation.
That gives 124 metric folders (62 metrics in each of the 2 locations), 4,960 result files
per location and 9,920 per arm. Check 2 reports one line per location and metric (124
lines) and one total line, so the record speaks of "125/125". Check 3 found 4,960
result files per location in every arm, none older than its arm's start and none
missing. Check 4 compares `model_specification.yaml`, `keyspace.yaml` and `branches.yaml`
for each location. The executed notebooks have 75 cells (facility_choice), 199
(hemoglobin), 106 (maternal), 86 (neonatal) and 48 (neonatal_checks_validation_context).

[The result](#the-result) in the Summary states what these comparisons show.

### S0 against S1: the notebook audit

In report mode, check 6 found 47 differing cell parts between S0 and S1, and the S0
against S1 report lists FAIL lines for all five notebooks; the run passes because report
mode does not gate on check 6. A cell part is the source or the outputs of one cell. Each
of the 47 was classified in an audit, notebook by notebook, against the diff, the git
history and the raw executed notebooks. None was unexplained.

| Category | Meaning | Count |
| --- | --- | --- |
| A | A source change from the branch's GBD rerouting: commit 84dc0a9 (on the branch's base) replaces `db_queries` (and `ihme_cc_get_estimates`) calls with `vivarium_gbd_access.shared_functions`. In one hemoglobin cell (72, source index 71), `get_age_spans()` became `get_age_metadata(release_id=16)`; every downstream display that uses those columns is identical. | 16 |
| B | Log lines only. Most are the INFO and DEBUG stderr lines that `vivarium_gbd_access`'s remote dispatch writes for each call. The rest are a different line number in a logging package (`extra_gbd.py:30` against `:38`; `vivarium.validation` `age_groups.py:589` against `:582`) or different cache-log wording between vivarium-gbd-access 7.0.1 and 8.0.0, with the same cache hits in the same order. | 28 |
| C | numpy 2's scalar repr with equal values, for example `[60, 115]` against `[np.int64(60), np.int64(115)]`, `0.0` against `np.float64(0.0)` and `0.875` in S0 against `np.float64(0.875)` in S1. | 3 |

| Notebook | Differing cell parts | A | B | C |
| --- | --- | --- | --- | --- |
| facility_choice | 3 | 2 | 1 | 0 |
| hemoglobin | 16 | 4 | 12 | 0 |
| maternal | 6 | 3 | 2 | 1 |
| neonatal | 12 | 5 | 5 | 2 |
| neonatal_checks_validation_context | 10 | 2 | 8 | 0 |
| Total | 47 | 16 | 28 | 3 |

A frequent pattern in the report is an output line where S0 shows `[text/plain]` and S1
shows `[stderr]`. That is category B: S1 prints the dispatch log lines before the cell's
result, so the first output line differs, while the result itself is the same. The audit
also compared the raw executed notebooks, including the outputs that `compare_arms.py`
skips (`text/html` and images). Every table, scalar and plot image is byte-identical
between S0 and S1.

The arms also differ in packages, as [Versions per
environment](#versions-per-environment) shows. Category C is the only visible effect of
the numpy change.

### Neonatal cell 58 diagnostic

`neonatal.ipynb` cell 58 fails identically in every arm: check 5 accepts it only as a
failure in both arms, and check 6 found the same error in the same cell in every pair.
The table comes from `evidence/runs/cell58-diagnostic.txt`, which
`cluster/diagnose_neonatal_cell58.py` produced on the third d-local run (16510118).
Because all four arms have identical result files, the inputs to this assertion are the
same in every arm. The values are mean other-causes mortality risk, sorted by relative
difference.

| Location | Sex | Age group | MMS scale-up | Baseline | Relative difference | MMS lower |
| --- | --- | --- | --- | --- | --- | --- |
| Pakistan | Male | early neonatal | 0.004227 | 0.004223 | +0.09% | no |
| Pakistan | Female | early neonatal | 0.003245 | 0.003269 | -0.75% | yes |
| Ethiopia | Male | late neonatal | 0.002977 | 0.003007 | -1.00% | yes |
| Pakistan | Male | late neonatal | 0.001878 | 0.001908 | -1.58% | yes |
| Ethiopia | Female | late neonatal | 0.002565 | 0.002607 | -1.63% | yes |
| Pakistan | Female | late neonatal | 0.002149 | 0.002203 | -2.46% | yes |
| Ethiopia | Male | early neonatal | 0.006216 | 0.006395 | -2.80% | yes |
| Ethiopia | Female | early neonatal | 0.005652 | 0.005823 | -2.93% | yes |

This is a judgment: the one failing group is most likely sampling noise from 2
draws (the status quo averages 10 draws), in the group where MMS has the least effect,
and not a reversal of the model's effect. The equivalence evidence does not depend on
this model-validation check.

## Findings and open items

### Status-quo problems for the MNCNH team

`main`'s `workflow_config.yaml` cannot run as committed. The verification found three
separate reasons, described in full under [Three problems found in
`workflow_config.yaml`](#three-problems-found-in-workflow_configyaml):

1. It names the stale `test_workflow` artifacts, which lack
   `risk_effect.hemorrhage_hemoglobin_shift.pph_shift_0_6w`, so every simulation fails in
   component setup (Slurm 16510008). Patrick Nast took on telling the MNCNH team about
   this.
2. Its test step sets no archive constraint, while `hemoglobin.ipynb` reads a CSV under
   `/snfs1`, which only archive nodes mount (Slurm 16510079).
3. Its test step asks for 2 GB, and four notebook kernels need more (Slurm 16527673 and
   16527674; measured peak 11.2 GB).

The verification arms carry a fix for each: commits f599214 (E), ac64284 (F) and 1e26969
(I). The fixes are in the verification YAML files and the pipeline definition only, not
in `workflow_config.yaml`.

These further problems were found or confirmed during the work:

- As committed, the test step of `workflow_config.yaml` does not test the simulations
  that run before it. The simulations write to `results/model40.1`, and the notebooks
  read the newest timestamp folder of `results/emotive`. Commit 8f5334a (A) gives the
  five results notebooks a `results_base_dir` parameter so that a run can point them at
  its own results.
- Two neonatal checks are sensitive to scale. Cell 57 was tuned on 10 seeds and fails at
  2 seeds. Cell 58 fails at 2 draws in one group of 8.
- On the cluster, cherry-picking the notebook changes onto `main` failed with
  `add_cacheinfo failed to refresh` (Slurm 16527672). `.gitattributes` sets a notebook
  merge driver, and an unconfirmed guess is that the driver is not configured on the
  cluster. Anyone who merges notebooks there may meet the same failure.
- `main` has committed `nbdime-conflicts` metadata blocks in three notebooks, and several
  executed notebooks on `main` still name the old two-environment kernels. These were
  seen while merging `main` into the branch. The test runner passes its own kernel name,
  so neither affects the tests.
- `artifact_workflow.yaml` cannot run as committed either, and several data-generation
  scripts can report success while they serve stale or missing files. [The two YAML
  pipelines](#the-two-yaml-pipelines) and [Manual steps outside the
  YAMLs](#manual-steps-outside-the-yamls) describe both. This verification did not
  exercise that half.

### The bridge silently retried `simulation[pakistan]`

In both bridge runs, Jobmon ran `simulation[pakistan]` twice. The first attempt failed
within about 40 s, the second succeeded, and dagger reported the step as succeeded with
no sign of the first attempt.

First bridge run, Jobmon workflow 660770, task 431366680 (from Jobmon `task_status -t
431366680`):

| Task instance | Slurm job | Status | Runtime | Error |
| --- | --- | --- | --- | --- |
| 456889581 | 16530336_2 | ERROR | 38 s | "Application encountered an error. Found exit code: 1." |
| 456890229 | 16530766_1 | DONE | 187 s | |

Re-run, Jobmon workflow 660797:

| Task instance | Slurm job | Node | Runtime | Outcome |
| --- | --- | --- | --- | --- |
| 456927483 | 16559008_2 | gen-slurm-sexec-p0155 | 40 s | ERROR, exit code 1 |
| 456927620 | 16559097_1 | gen-slurm-sexec-p0143 | 213 s | DONE |

In the first run, dagger's result file for the step (duration 179 s) shows only the
second attempt. The evidence of the first attempt is gone. Jobmon's stdout and stderr
for the task are `/dev/null`. The bridge's `.result.stdout` and `.result.stderr` were
overwritten by the retry. The step's `rm -rf <run>.psimulate` removed psimulate's
scratch. No psimulate workflow exists for the failed attempt, only 660771 (Ethiopia) and
660772 (Pakistan), so it failed before psimulate created its own workflow.

In both runs the two simulation steps started as one Jobmon array on one node. In the
first run they started in the same second on gen-slurm-sexec-p0142. In the re-run,
`simulation[ethiopia]` (16559008_1) ran on p0155 at the same time as the failed attempt
and completed in 240 s. A guess, which the evidence cannot confirm, is that two
psimulate processes collide at start-up on one node. `--local` runs the steps one after
another and never showed this.

The final run directory was complete both times, so the retry does not affect the
equivalence result. It does mean that a bridged simulation step can fail and be retried
with no record of why. This is the same retry behavior that the MIC-7801 toy-model run
(Slurm 16509942) found: with Jobmon's default of two attempts, a simulation step can be
retried whole and reported as SUCCESS with no trace. Patrick Nast is handling that
finding outside this ticket. Two candidate dagger tickets came from this work: keep the
bridge's capture files per attempt, so that a retry does not overwrite the cause of the
failure; and reproduce the start-up failure of concurrent simulation steps. Patrick Nast
decided that neither is filed for now.

### Comparison-tool gaps

The first comparison (16558792) found every result file equal, but its strict pairs
failed on values that change from run to run. Commit f671e62 (J) closed the five gaps:
the keyspace order, the view link shadowing the run's placeholder, papermill's wrapping
of the injected path, loguru lines without a UTC offset, and `ipykernel_<pid>`.
[Normalisation](#normalisation) gives each rule and its reason, and [How the comparison
script was tested](#how-the-comparison-script-was-tested) describes the shared fixture
that now varies each of them and the mutation check. Two earlier tool problems were fixed
before any real comparison: the `metadata/` location in check 3 and the
`--expected-failure` option added in fcb3749 (H).

### Requests for the dagger alpha

Writing the definitions showed five places where dagger 663016de1 makes a definition
longer than it needs to be. They are listed for the dagger alpha; none is filed as a
ticket.

1. A default environment for the pipeline. Every simulation and command step names
   `env=sys.prefix`, because dagger requires an environment on each of them and has no
   pipeline-wide default.
2. The project in one place. `add_simulation_step` requires `"project"` in its
   psimulate options, even when `Pipeline(resources=...)` already sets the project.
3. A working folder for a step. The guard and `results_tests` start with
   `cd <clone root> &&`, because a command step runs in a folder the definition does
   not choose. This puts a literal path into the command.
4. Parameters for a definition, or the output root on the command line. `dagger run`
   can only select an entry function, so arm D has two entry functions that differ
   only in their output root, and each root is written out in the file.
5. Folder outputs. The results view is a folder, which a step cannot declare as an
   output. The definition computes its path from `p.output_root` and `p.run_name` and
   passes it to two steps as a literal path, and dagger does not track it.

### What this verification does not cover

- The data-generation half. `artifact_workflow.yaml`, the PAF phases and `make_artifacts`
  were not run. All arms read the frozen `artifacts/emotive` files.
- Full scale. The runs used 2 draws, 10 seeds, 4 of the scenarios and a population of
  20,000, for two locations. Patrick Nast dropped the full-scale run at G0.
- S0 is not `main` exactly as committed. It is `main` 329c800 plus the verification
  files, which also carry the three fixes above, and its Jobmon was held at 10.12.x,
  while a fresh resolve of `main` picks Jobmon 11.0.0.
- Uncontrolled inputs. The notebooks make live GBD queries and read the `/snfs1` CSV.
  They matched across arms in these runs, but they are not frozen.
- Some notebook outputs. `compare_arms.py` compares sources, `text/plain`, stream and
  error outputs. It skips `text/html` and images. For S0 against S1 the audit compared
  those too; for S1 against D and d-local against D, only the tool's checks apply.
- Orchestration details. Logs, timestamps, Jobmon ids, submission order, wall time and
  Jobmon topology are not compared. Through the bridge, one dagger task holds a node while
  psimulate runs its own nested Jobmon workflow, and the YAML runner submits each
  simulation task directly.
- dagger features that 663016de1 does not have: staleness detection (every step is
  always stale), resume of a failed run, and the three alpha changes decided on
  2026-11-25 (see [vivarium-dagger at `epic/dagger-docs`
  663016de1](#vivarium-dagger-at-epicdagger-docs-663016de1-with-only-the-simulation-extra)).
  The runs used Jobmon 10.12.3, and the bridge's own tests ran against 10.12.2.
- The ordering guarantee of the guard. In arm D the simulation steps do not depend on the
  guard, because a simulation step takes no other inputs, so the simulations can start on
  a dirty tree. Only `results_tests` waits for the guard.
- Failure paths beyond the ones the runs met. The silent retry shows that a successful
  step can hide a failed attempt.

### Next step: Option 4

Option 4 has since run. Its walkthrough is `WALKTHROUGH-OPTION4.md`, beside this file. The
rest of this section is the plan as it stood at G4.

Patrick Nast decided at G4 that Option 4 comes next, after its own scoping decision in
the style of G0. Option 4 is a one-location slice (Ethiopia) through both halves of the
status quo, data generation and simulation. In it, the five phases of the LBWSG PAF
calculation become stock steps: the two PAF simulations become `add_simulation_step`
calls, and the three artifact phases become command steps. The hemoglobin per-draw steps
stay frozen. The G0 estimate, which was a guess, was 1.5 to 2 weeks of work after Option
1 and 100 to 250 core-hours for three arms.

Under the pipeline design (decision 7), each data-generation step writes its products
to the pipeline's output root and the next step reads them from there, not from the
source tree. Option 4 needs MNCNH changes for that, which are now on the branch:

- `make_artifacts --yes` (8c9d912) answers the overwrite prompts, so that a step can
  run it without a terminal;
- `make_artifacts --caps-dir`, `--pafs-dir`, `--preterm-dir` and `--stillbirth-rrs`
  (817672a) name the generated inputs of a single-location build, which otherwise come
  from fixed paths in the source tree;
- the IV iron stillbirth script takes `-o` (a543977).

The design's copy script, which would copy the tracked products from the output root
back into the repository for review, is a follow-on and is not part of Option 4. The
status-quo arm would run `run_paf_sim.py` unchanged, and the comparison would add the
PAF parquet files and each phase's artifact, compared key by key.

## Appendix

### Branch commits

The branch `pnast/mic-7876/dagger-pipeline` starts from 17337d6, the head of PR #424,
which holds the single uv environment. These are its first-parent commits. The merge
a72657d also brings in `main`'s commits up to 329c800.

| Commit | Name | Date (2026-11-29, -08:00) | What it does |
| --- | --- | --- | --- |
| a72657d | | 13:04 | Merges `origin/main` (329c800); notebook conflicts resolved in `results/maternal.ipynb` and by accepting `main`'s deletion of `interactive_simulation_aph_temporal_ordering.ipynb` |
| c8b3681 | | 13:05 | Points vivarium-dagger at vivarium-suite 663016de1 with the `simulation` extra; re-locks with uv 0.13.6 (adds pytask 0.6.0 and 8 other packages) |
| b1124e8 | | 13:13 | Upgrades vivarium-engine, vivarium-public-health, vivarium-config-tree and vivarium-risk-distributions in `uv.lock` to `main`'s 6.0.2, 6.8.1, 5.2.2 and 3.2.2 |
| 8f5334a | A | 13:44 | Gives the five results notebooks a `results_base_dir` parameter; `test_results_notebook` passes `MNCNH_RESULTS_BASE_DIR` to it |
| 0e1133a | B | 13:44 | Adds `branches/verification.yaml`, `verification/workflow_s0.yaml`, `verification/workflow_s1.yaml` and `tools/verification/results_view.py` |
| d5f467a | C | 13:44 | Adds `tools/verification/compare_arms.py` and `tests/test_verification_compare.py` |
| 249f886 | D | 13:44 | Adds `pipelines/verification.py`, the dagger definition for arm D |
| f599214 | E | 14:17 | Runs the arms on the `emotive` artifacts |
| ac64284 | F | 14:43 | Runs the results tests on archive nodes |
| 5e1fffb | G | 14:44 | Uses 10 seeds in the verification branch file |
| fcb3749 | H | 15:30 | Adds `--expected-failure` to the arm comparison |
| 1e26969 | I | 21:53 | Gives the results tests 16 GB |
| f671e62 | J | 23:25 | Normalises the run-to-run variation the first real comparison showed |

The commits after the runs (2026-11-30, -08:00):

| Commit | Time | What it does |
| --- | --- | --- |
| c4eeee9 | 08:55 | Adds this walkthrough, the run scripts and the evidence |
| 81a86e4 | 11:41 | Merges `origin/main` e3145fe (PRs #425 and #429) |
| 2bd31cc | 11:46 | Merges PR #424's head 7506045, into which its author had merged `main` |
| 8c9d912 | 11:59 | Adds `make_artifacts --yes`, which answers the overwrite prompts so that a pipeline step can run it |
| 0b1ba31 | 12:00 | Lets `make_artifacts` read generated data from given paths, through environment variables (replaced by 817672a) |
| a543977 | 12:01 | Lets the IV iron stillbirth script write to a given file (`-o`) |
| 19f5ae2 | 12:57 | Separates the model's pipeline from the verification files (see [Conventions](#conventions-used-in-this-document)) |
| ec18723 | 12:58 | Pins the run scripts to 19f5ae2 |
| 817672a | 13:00 | Replaces the environment variables of 0b1ba31 with the `make_artifacts` options `--caps-dir`, `--pafs-dir`, `--preterm-dir` and `--stillbirth-rrs` |
| d7511d5 | 13:04 | Writes the simulation steps inside `pipeline()`, removing the shared helper |

### Slurm jobs and Jobmon workflows

| Id | Kind | Purpose | Result |
| --- | --- | --- | --- |
| 16509942 | Slurm | MIC-7801 toy model through the bridge (not part of this ticket) | Found the silent-retry behavior |
| 16510001 | Slurm | Build the branch environment | Built |
| 16510002 | Slurm | Build the S0 environments | Built |
| 16510008 | Slurm | d-local at 249f886 | 32 of 32 simulations failed in setup |
| 16510079 | Slurm | d-local at f599214 (gen-slurm-sexec-p0157) | 3 of 5 notebooks passed |
| 16510118 | Slurm | d-local at 5e1fffb (gen-slurm-sarchive-p0262) | 4 of 5 notebooks passed; the d-local arm |
| 16527672 | Slurm | S0, first submission | Setup failed, exit 128 |
| 16527673 | Slurm | S1, first run | Tests killed for memory |
| 16528245_1, 16528881_1 | Slurm | S1 `results_tests` attempts | `OUT_OF_MEMORY` at 2 GB |
| 16527674 | Slurm | D through the bridge, first run | Tests killed for memory |
| 660770 | Jobmon | D bridge workflow, first run | 4 of 5 steps |
| 660771, 660772 | Jobmon | psimulate workflows of 660770 (Ethiopia, Pakistan) | Done |
| 431366680 | Jobmon task | `simulation[pakistan]` in 660770 | Two instances (456889581 ERROR, 456890229 DONE) |
| 16530336_2, 16530766_1 | Slurm | `simulation[pakistan]` attempts in 660770 | ERROR, then DONE |
| 16531773_1, 16531779_1 | Slurm | D `results_tests` attempts | `OUT_OF_MEMORY` at 2 GB |
| 16527675 | Slurm | Comparison | Cancelled |
| 16527678 | Slurm | S0, second submission | Held, cancelled |
| 16527679 | Slurm | Comparison | Held, cancelled |
| 16558789 | Slurm | S1 re-run | The S1 arm |
| 660790 | Jobmon | S1 re-run workflow | 161 of 162 tasks DONE |
| 16558790 | Slurm | D through the bridge, re-run | The D arm |
| 660797 | Jobmon | D re-run workflow | 4 of 5 steps |
| 16559008_1 | Slurm | `simulation[ethiopia]` in 660797 | DONE, 240 s |
| 16559008_2, 16559097_1 | Slurm | `simulation[pakistan]` attempts in 660797 (instances 456927483, 456927620) | ERROR, then DONE |
| 16558791 | Slurm | S0 | The S0 arm |
| 660810 | Jobmon | S0 workflow | 161 of 162 tasks DONE |
| 16558792 | Slurm | First comparison, at 1e26969 | Strict pairs failed on tool gaps |
| 16561896 | Slurm | Final comparison, at f671e62 | All pairs exit 0 |

The Jobmon workflow id of the first S1 run (16527673) and the psimulate workflow ids of
the D re-run are not recorded.

### Files in `verification/mic-7876/`

The scripts in `cluster/` hold the absolute scratch paths, the branch name and the pinned
commits of the work, so they reproduce the runs under another root only after those are
changed (see [Before you start](#before-you-start)).
At the head of the branch they are pinned to 19f5ae2 and name the separated layout
(ec18723). The copies that ran, pinned to 1e26969, are those in c4eeee9; [Reproducing
the runs](#reproducing-the-runs) explains why only those reproduce Option 1. The
d-local arm of the final comparison came from Slurm 16510118 at 5e1fffb.

| Path | Contents |
| --- | --- |
| `WALKTHROUGH.md` | This document |
| `model_specifications/branches/verification.yaml` | The reduced branch file that every arm runs |
| `model_specifications/workflow_s0.yaml` | Arm S0's workflow for vivarium-cluster-tools 4.10's YAML runner |
| `model_specifications/workflow_s1.yaml` | Arm S1's workflow for vivarium-dagger 663016de1's YAML runner |
| `pipelines/simulation_verification.py` | Arm D's dagger definition, with the entry functions `pipeline_d` and `pipeline_d_local` |
| `tools/results_view.py` | Builds the folder of run links that the results notebooks read |
| `tools/compare_arms.py` | Compares two arms (checks 1 to 6) |
| `tests/conftest.py` and `tests/test_compare_arms.py` | The five tests of `compare_arms.py` |
| `cluster/build_branch.sh` | Slurm script: clone the branch, `uv sync --locked`, smoke checks (16510001) |
| `cluster/build_s0.sh` | Slurm script: build `main`'s two conda environments with Jobmon held at 10.12.x, smoke checks (16510002) |
| `cluster/prepare_s0.sh` | Turns a clean checkout of `main` 329c800 into the S0 tree with checked patches and edits; at the head of the branch it takes the clone and the commit whose verification files it applies |
| `cluster/run_s0.sh` | Slurm script: arm S0 through vivarium-cluster-tools 4.10's YAML runner |
| `cluster/run_s1.sh` | Slurm script: arm S1 through vivarium-dagger 663016de1's YAML runner |
| `cluster/run_d_local.sh` | Slurm script: arm D with `--local` (the d-local arm), on an archive node with 16 GB |
| `cluster/run_d_bridge.sh` | Slurm script: arm D through the Jobmon bridge |
| `cluster/run_compare.sh` | Slurm script: the three comparisons (f671e62 in c4eeee9, 19f5ae2 at the head of the branch) |
| `cluster/check_artifact_keys.py` | Read-only survey of which artifact folders hold the key the model loads |
| `cluster/diagnose_neonatal_cell58.py` | Read-only diagnostic: prints the per-group comparison that cell 58 asserts |
| `cluster/local_notebook_check.py` | Runs `compare_arms`' notebook and specification checks on local copies of the arms |
| `cluster/dump_cell_diffs.py` | Writes every differing executed-notebook cell between two arms, after normalisation |
| `cluster/list_specs.py` | Prints the `model_specification.yaml` path of every location run of the four arms |
| `evidence/comparison/s1-vs-d.md` | Final report, S1 against D, strict |
| `evidence/comparison/d-local-vs-d.md` | Final report, d-local against D, strict |
| `evidence/comparison/s0-vs-s1.md` | Final report, S0 against S1, report mode |
| `evidence/runs/artifact-keys-survey.txt` | Output of `check_artifact_keys.py` |
| `evidence/runs/cell58-diagnostic.txt` | Output of `diagnose_neonatal_cell58.py` on the third d-local run |
| `evidence/runs/g2-show-preview-graph.txt` | `dagger show`, `dagger preview` and `dagger graph` at 249f886 on the login node |
