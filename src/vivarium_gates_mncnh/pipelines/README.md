# Writing a model pipeline with dagger

This guide shows how a model's workflow is written as a Python
pipeline with `vivarium-dagger`, how that compares with the workflow YAML, and which
options you have. It uses this repository as the example. The same pattern applies to
any model repository.

The Python API is an alpha. This guide describes the version that this repository
installs.

## Try it first

`pipelines/example/pipeline.py` is a toy pipeline that uses every kind of step and runs
in about three minutes. Run it on a cluster node, from the repository root, with the
`.venv` activated:

```
dagger inspect steps -c vivarium_gates_mncnh.pipelines.example.pipeline   # look
dagger run -c vivarium_gates_mncnh.pipelines.example.pipeline --local     # run
```

It records the code version, runs four small simulations of a toy model, sums the
deaths by draw, and shows them in a notebook. The four simulations run on the cluster
through psimulate's own Jobmon workflow, also with `--local`. The outputs go to
`/mnt/share/scratch/users/<you>/mncnh_pipeline_example/toy/`. Open `report.ipynb` there.
Then change something, such as the population size in `example/toy_model.yaml`, and run
it again.

## The idea in one minute

A pipeline is a Python function that returns a `Pipeline`. You add steps to it. Each
step names the files it reads (`inputs`) and the files it writes (`outputs`). dagger
works out the order from those names, runs each step, and puts every output under one
output folder.

```python
from pathlib import Path

import pandas as pd
from vivarium.dagger.frontend import Pipeline

HERE = Path(__file__).parent


def summarise(raw: Path) -> pd.DataFrame:
    return pd.read_csv(raw).groupby("sex", as_index=False)["value"].mean()


def pipeline() -> Pipeline:
    p = Pipeline(HERE / "output", run_name="example", root_inputs={"raw.csv": HERE / "raw.csv"})
    p.add_python_step(summarise, inputs={"raw": "raw.csv"}, outputs="summary.parquet")
    return p
```

```
dagger run -c example.py --local
```

The result is `output/example/summary.parquet`.

Three terms are enough to read any pipeline:

- A **file key** is a short name for a file, such as `"summary.parquet"`. An output key
  is a path under `<output root>/<run name>/`. A step that names the same key as an
  input receives that file, and it runs after the step that writes it.
- A **root input** is a file that exists before the pipeline runs, such as raw data or
  a frozen artifact. You list root inputs when you make the `Pipeline`.
- The **run name** separates runs. A new run name gives a new output folder.

## The four kinds of step

| Method | Use it for | You write |
| --- | --- | --- |
| `add_python_step` | Data work in Python | A function that takes input paths and returns a DataFrame. dagger saves it. |
| `add_command_step` | A script or command-line tool | A shell command with `{name}` placeholders for its inputs and outputs. |
| `add_simulation_step` | A `psimulate run` | The model spec, the branches file, and the key of the artifact. |
| `add_notebook_step` | A notebook | The notebook path and its parameters. dagger keeps the executed copy. |

### A command step

The placeholders become absolute paths. Do not put quotes around them.

```python
p.add_command_step(
    "python {script} -o {rrs}",
    inputs={"script": "scripts/stillbirth.py"},
    outputs={"rrs": "generated/iv_iron_stillbirth_rrs.csv"},
    resources={"memory": 16, "runtime": 1800},
    name="stillbirth",
)
```

Every step runs in the pipeline's own environment, so activate the `.venv` before you
run dagger. Pass `env=` only when a step needs another environment. The command runs
under `bash`.

When a tool takes a folder and not a file, name the folder in the command directly, as
`pipelines/data_generation.py` does. `inputs` and `outputs` still name the files.

### A simulation step

```python
p.add_simulation_step(
    spec=paths.MODEL_SPEC_PATH,
    branches=paths.BRANCHES_DIR / "scenarios.yaml",
    artifact="artifacts/ethiopia.hdf",
    outputs="simulation/ethiopia",
    options={"project": "proj_simscience"},
    resources={"memory": 4, "runtime": 24 * 3600},
    name="simulation[ethiopia]",
)
```

- `artifact` is a file key. It can be a root input, or the output of an earlier step
  that builds the artifact. In the second case the simulation waits for the build.
- `options` are the options of `psimulate run`, such as `peak_memory`, `max_runtime`
  and `queue`. `project` is required.
- `resources` are for the step that waits for psimulate, so `runtime` must cover the
  whole simulation.
- The output is one fixed run directory, not a new timestamped folder. dagger replaces
  it only when every simulation finished.

### A notebook step

```python
p.add_notebook_step(
    "notebooks/check.ipynb",
    executed="checks/check.ipynb",
    inputs={"results_dir": "simulation/ethiopia"},
    parameters={"draws": 20},
)
```

The notebook needs a cell with the `parameters` tag. Each input path and each parameter
arrives there as a variable.

## This repository's pipelines

| File | What it runs |
| --- | --- |
| `pipelines/example/pipeline.py` | The toy pipeline above. |
| `pipelines/simulation.py` | One simulation step per location. This is `workflow_config.yaml` as a pipeline. |
| `pipelines/data_generation.py` | The generated inputs and one artifact per location. This is `artifact_workflow.yaml` as a pipeline. |

```
dagger inspect steps -c vivarium_gates_mncnh.pipelines.data_generation     # what each step reads, writes and runs
dagger run  -c vivarium_gates_mncnh.pipelines.simulation          # run it through Jobmon
```

`data_generation.py` is the one to read for a longer example. It shows:

- a check that later steps wait for, because they name its output as an input;
- a loop over locations;
- an artifact that one step builds and a simulation step then reads;
- python steps: one computes the IV iron stillbirth RRs, and one per simulation collects
  its results for the next step;
- a command step that names an input file with a placeholder (`--stillbirth-rrs {rrs}`).

## Commands

| Command | What it does |
| --- | --- |
| `dagger inspect steps -c FILE` | Prints every step with its inputs, outputs and command. Nothing runs. |
| `dagger inspect graph -c FILE graph.md` | Draws the steps and the files between them. |
| `dagger inspect plan -c FILE` | Lists the steps that would run. |
| `dagger run -c FILE` | Runs every step as a Jobmon task on the cluster. |
| `dagger run -c FILE --local` | Runs every step as a process in the current session or allocation. |
| `dagger run -c FILE --until STEP` | Runs only `STEP` and the steps it depends on. |

`FILE` is a path such as `my_pipeline.py`, or a module such as
`vivarium_gates_mncnh.pipelines.simulation`. Add `:function` when the function is not
named `pipeline`.

Options of `dagger run` for a run through Jobmon: `-P` sets the project, `-q` the
queue, and `-m` the number of attempts for each step.

`--local` is about the steps, not about what a step does inside. A simulation step runs
`psimulate run`, and psimulate always sends its simulations to the cluster as its own
Jobmon workflow. So a `--local` run of a pipeline with a simulation step still shows a
psimulate workflow in the Jobmon GUI, and it still needs the cluster. Without `--local`
there are two levels: dagger's workflow with one task per step, and one psimulate
workflow for each simulation step.

## Resources

Each step starts from the defaults `queue="all.q"`, `memory=1` (GB), `runtime=3600`
(seconds) and `cores=1`. You can override them in three places. A later place wins.

1. `Pipeline(..., resources={...})` for every step of the pipeline.
2. `-P` and `-q` on the command line.
3. `resources={...}` on one step.

A step that reads `/snfs1` needs an archive node: `resources={"constraints": "archive"}`.

## Compared with the workflow YAML

| | Workflow YAML | Python pipeline |
| --- | --- | --- |
| Order of steps | The order in the file. Steps run one after another. | From inputs and outputs. Independent steps can run at the same time. |
| Passing a file to a later step | You write the same path in both steps. | You write the same file key in both steps. |
| Output locations | Each script decides. Several write into the source tree. | Every output is under the output root. |
| An artifact built in the workflow | The simulation needs a second YAML file, because the artifact must exist when the workflow starts. | One pipeline. The simulation step names the build's output. |
| Per-location steps | One block of YAML per location. | A `for` loop. |
| Looking before running | Read the YAML. | `dagger inspect steps`, `dagger inspect graph`, `dagger inspect plan`. |
| Running part of it | Edit the YAML. | `--until STEP`. |
| Running the steps without Jobmon | Not available. | `--local`. A simulation step still uses Jobmon inside psimulate. |
| Environments | `environment:` per step. | The pipeline's own. `env=` on a step that needs another. |
| Restart after a failure | `dagger restart`. | Run again. In this alpha every step runs again. |
| A missing or misspelled input | Found when the step runs. | Found when the pipeline is loaded. |

Both forms run with the same `dagger run -c` command, and a YAML file still works.

## Applying it to another model repository

1. Add `vivarium-dagger` to the environment.
2. Make a module with a `pipeline()` function, such as `<package>/pipelines/simulation.py`.
3. Choose the output root and the run name. This repository keeps them in
   `constants/paths.py` (`PIPELINE_ROOT` and `MODEL_RESULTS_DIR`).
4. List the files that already exist as `root_inputs`.
5. Add one step per unit of work. Start with the simulation steps. Then add the steps
   before them.
6. If a script writes into the source tree, give it an output option, so that the step
   can declare what it writes. `make_artifacts --caps-dir` in this repository is an
   example.
7. Check with `dagger inspect steps`. Try it with `dagger run --local --until <a small step>`.
   Then run it through Jobmon.

## Limits of the alpha

- Every step runs on every run. dagger does not yet skip a step whose inputs did not
  change.
- A command step must write every output that it declares on every run.
- A simulation step takes only its spec, its branches file and its artifact as inputs.
  It cannot wait for another kind of step.
- Floating-point results can differ in the last digits between cluster nodes of
  different hardware. This is a property of the cluster, not of dagger, and the YAML
  workflow has it too.

## FAQ

**Does a run skip the steps whose inputs did not change?**
Not yet. In this alpha every step runs on every run. `--until STEP` is the way to run
less: it runs only that step and the steps it depends on. The design allows skipping,
because every step declares its inputs and outputs, but the check that decides whether
a step's code changed is not built.

**Is there a cache that people share?**
There is no cache yet. What people share today is the output folder: one folder per
run name under `PIPELINE_ROOT`, where everyone finds the same files in the same places.
dagger takes a lock on a pipeline while it runs, so two people cannot run the same run
name at the same time.

**Can I run up to the artifacts, look at them, and then continue?**
Yes for the first half. `dagger run -c ... --until 'artifact[ethiopia]'` stops there, and
`--until` can be repeated to name more steps. To continue, run the pipeline again. In
the alpha that also runs the earlier steps again.

**Can I force one step to run, or mark one as unaffected by my change?**
`dagger force STEP` exists. Because every step runs anyway, it does the same as `run`
today. There is no option to skip a step.

**Is there a dry run?**
`dagger inspect plan` lists the steps that would run and why. `dagger inspect steps` prints what each
step reads, writes and runs. Neither runs anything.

**Can I see the dependency graph?**
`dagger inspect graph -c FILE graph.md` writes the steps and the files between them as a Mermaid
diagram, which GitHub and VS Code draw. It is a file that you write again after a
change. It is not an interactive view and it does not reload itself.

**Is the whole model one command with a run name?**
Each pipeline is one command. This repository has two, data generation and simulation,
as it has two workflow YAML files. They are not joined yet: `data_generation.py` writes
its artifacts under `PIPELINE_ROOT`, and `simulation.py` reads artifacts from
`ARTIFACT_ROOT`. Nothing in dagger prevents one pipeline. A simulation step can name an
artifact that an earlier step builds, and it then waits for that step. The run name is
not a command-line option. It is `MODEL_RESULTS_DIR` in `constants/paths.py`.

**What do I do to add a location?**
Add it to `metadata.LOCATIONS`. Both pipelines loop over that list, so the new location
gets its own steps. Data that the steps do not generate must exist for it, such as the
committed files that the first artifact build reads.

**Do steps read and write artifact keys?**
No. Steps pass files to each other. An artifact is one file, which a `make_artifacts`
step builds, and `loader.py` still loads every key. A python step returns a DataFrame,
and dagger saves it as a `.parquet` or `.csv` file, not into an artifact.

**How does a value that we compute ourselves get into the artifact?**
The LBWSG PAFs are this case. A simulation step runs the PAF simulation. A python step
reads its results and returns them, and dagger saves them as files. A `make_artifacts` step copies the artifact, builds
the two PAF keys again with `-r`, and reads the new files through `--pafs-dir`. The
loader function for those keys reads files and not GBD, which is one-time setup in
`loader.py`. `data_generation.py` shows all three steps.

**Do I have to pass the location to every step?**
The loop is a plain Python `for` loop, and you write the location into each step's
command, file keys and name. There is no helper that fills it in.

**Can a failed test stop the run?**
A step that fails stops every step that depends on it. So a command step that runs
`pytest` stops the steps that name its output as an input. One case does not work yet: a
simulation step cannot wait for a test step, because it takes only its spec, its
branches file and its artifact as inputs. A notebook step keeps the executed notebook
as an output, also when the notebook fails.

**What happens after a failure in the middle?**
The outputs of the finished steps stay. A failed simulation step leaves the last
complete run in place and keeps the partial run beside it. Fix the cause and run again.
There is no resume in the alpha, so the finished steps run again. Through Jobmon each
step is tried twice by default, whatever made it fail, and dagger's report does not show
that a step was tried a second time. A second try of a simulation step runs the whole
simulation again. Pass `-m 1` to stop each step after its first failure.

**Do I need separate artifact and simulation environments?**
No. This repository has one `.venv`, and every step runs in it. `env=` on a step is for
the case where one step needs another environment.

**Do I have to set memory and runtime on every step?**
No. A step without `resources` gets 1 GB, one hour and one core on `all.q`.

**Can a step fan out over draws?**
Not by itself. A step is one command, one function or one simulation. A loop in the
pipeline can add one step per draw. A script can also run its draws in parallel inside
one step, as the hemoglobin scripts do with `parallel_runner.py`. Those three steps are
not in `data_generation.py` yet, because they write only into the source tree.

**Does dagger record which data and code a result came from?**
Partly. Every output of a run is under that run's folder, `dagger inspect steps` lists what each
step read and wrote, and the first step of `data_generation.py` writes the commit to
`guard/head.txt`. dagger does not version data. A file that a step reads from outside
the pipeline is recorded by its path only.

**Does the pipeline give the same results as the workflow YAML?**
For a slice of this model (data generation, artifact and simulation for one location),
the generated files and all 141 artifact keys were equal between the two. Of the 124
kinds of simulation result, 100 were equal. The other 24 are sums of floating-point
numbers. They differed by at most 1e-12 relative, and the difference followed the
hardware of the compute node, not the tool that ran the step.
