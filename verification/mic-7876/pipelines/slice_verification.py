"""MIC-7876 Option 4, arm D: a one-location slice through data generation and simulation.

This file is development scaffolding for the verification, not part of the model. For
Ethiopia it generates the data, builds the artifact from it and simulates on the new
artifact. Pakistan is simulated on a frozen artifact, only so that the five results
notebooks can run. The steps follow ``artifact_workflow.yaml`` and
``workflow_config.yaml``:

1. ``check_clean_working_tree``: the status quo's guard, with a sentinel output.
2. ``stillbirth``: the IV iron stillbirth RRs.
3. ``caps[ethiopia]``: the LBWSG RR caps.
4. The LBWSG PAF chain, which is the five phases of ``run_paf_sim.py``. Both PAF
   simulations are stock simulation steps. A results step after each simulation
   collects its results into the files that ``make_artifacts`` reads, as
   ``run_paf_sim_step.py`` does after psimulate.
5. ``artifact[ethiopia]``: a full build from the generated files. The status quo's last
   step, ``make_artifacts`` with every prompt answered yes, deletes the artifact of the
   PAF chain and builds it again in the same way.
6. ``simulation[ethiopia]`` on the new artifact and ``simulation[pakistan]`` on the
   frozen one, then ``results_view`` and ``results_tests``, as in Option 1.

Every step writes under the pipeline's output root. Each ``make_artifacts`` step names
the generated files it reads with ``--caps-dir``, ``--stillbirth-rrs``, ``--pafs-dir``
and ``--preterm-dir``. The first build of the PAF chain is the exception: it runs before
any PAF simulation, so it reads the committed Ethiopia PAF and preterm prevalence files
from the source tree, as the status quo does.

Run it from the root of the arm's clone, in the clone's ``.venv``, naming the arm's
entry function::

    dagger run -c verification/mic-7876/pipelines/slice_verification.py:pipeline_d
    dagger run -c verification/mic-7876/pipelines/slice_verification.py:pipeline_d_local --local
"""

import shlex
import sys
from pathlib import Path

from vivarium.dagger.frontend import Pipeline

from vivarium_gates_mncnh.constants import paths
from vivarium_gates_mncnh.pipelines.simulation import PROJECT

VERIFICATION_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = paths.BASE_DIR.parents[1]
DATA_DIR = paths.BASE_DIR / "data"
PAF_CODE_DIR = DATA_DIR / "lbwsg_paf" / "code"

SCRATCH = Path("/mnt/share/scratch/users/pnast/mic-7876/option4")
FROZEN_PAKISTAN_ARTIFACT = (
    paths.ARTIFACT_ROOT / "emotive_with_live_hemoglobin_sd/pakistan.hdf"
)
BRANCHES = VERIFICATION_DIR / "model_specifications" / "branches" / "verification.yaml"

# The two keys that the status quo's enn-artifact and final-artifact phases regenerate.
REPLACE_PAF_KEYS = (
    "-r risk_factor.low_birth_weight_and_short_gestation.population_attributable_fraction "
    "-r cause.neonatal_preterm_birth.population_attributable_fraction"
)
PAF_FILE = "calculated_lbwsg_paf_on_cause.all_causes.all_cause_mortality_risk.parquet"
PAF_PRETERM_FILE = (
    "calculated_lbwsg_paf_on_cause.all_causes.all_cause_mortality_risk_preterm.parquet"
)
PRETERM_PREVALENCE_FILE = "calculated_late_neonatal_preterm_prevalence.parquet"

# The YAML runner's per-task settings, so that the arms differ only in orchestration.
SIMULATION_OPTIONS = {
    "queue": "all.q",
    "peak_memory": 4,
    "max_runtime": "00:20:00",
    "max_attempts": 2,
    # psimulate takes the backup interval in minutes; the YAML runner's is 1800 s.
    "backup_freq": 30,
    "no_slack": True,
}
# run_paf_sim_step.py gives psimulate only a project, so the PAF simulations keep
# psimulate's defaults.
PAF_SIMULATION_OPTIONS = {"project": PROJECT, "no_slack": True}
SIMULATION_STEP_RESOURCES = {"memory": 4, "runtime": 4 * 3600}
# The loader reads two files under /snfs1, which only archive nodes mount; "constraints"
# is the Jobmon key for the archive feature. The memory and runtime are the status quo's
# for one location's build (MAKE_ARTIFACT_MEM and MAKE_ARTIFACT_RUNTIME).
ARTIFACT_STEP_RESOURCES = {"memory": 10, "runtime": 3 * 3600, "constraints": "archive"}


def pipeline_d() -> Pipeline:
    """Arm D, run through the Jobmon bridge."""
    return _slice_pipeline(SCRATCH / "arms" / "d" / "root")


def pipeline_d_local() -> Pipeline:
    """The d-local arm, run with ``--local`` in one allocation."""
    return _slice_pipeline(SCRATCH / "arms" / "d-local" / "root")


def _slice_pipeline(root: Path) -> Pipeline:
    p = Pipeline(
        root,
        run_name="slice",
        root_inputs={
            "frozen/pakistan.hdf": FROZEN_PAKISTAN_ARTIFACT,
            "scripts/check_working_tree.py": paths.BASE_DIR
            / "tools"
            / "check_working_tree.py",
            "scripts/stillbirth.py": DATA_DIR
            / "hemoglobin_effects"
            / "hgb_birth_effect_generation.py",
            "scripts/generate_caps.py": DATA_DIR / "lbwsg_rr_caps" / "generate_caps.py",
            "scripts/collect_paf_results.py": VERIFICATION_DIR
            / "tools"
            / "collect_paf_results.py",
            "scripts/results_view.py": VERIFICATION_DIR / "tools" / "results_view.py",
        },
        resources={"project": PROJECT, "queue": "all.q"},
    )
    # The view folder cannot be a declared output, so it is written beside the manifest,
    # under the folder that the pipeline's keys resolve into.
    view_dir = _shell((p.output_root / p.run_name).resolve() / "results_view")
    repo = _shell(REPO_ROOT)

    p.add_command_step(
        f"cd {repo} && python {{guard}} && git rev-parse HEAD > {{head}}",
        inputs={"guard": "scripts/check_working_tree.py"},
        outputs={"head": "guard/head.txt"},
        env=sys.prefix,
        resources={"memory": 1, "runtime": 60},
        name="check_clean_working_tree",
    )

    ####################
    # Data generation  #
    ####################

    p.add_command_step(
        "python {script} -o {rrs}",
        inputs={"script": "scripts/stillbirth.py"},
        outputs={"rrs": "generated/iv_iron_stillbirth_rrs.csv"},
        env=sys.prefix,
        resources={"memory": 16, "runtime": 1800},
        name="stillbirth",
    )

    p.add_command_step(
        'python {script} -l Ethiopia -o "$(dirname {caps})"',
        inputs={"script": "scripts/generate_caps.py"},
        outputs={"caps": "generated/caps/ethiopia.csv"},
        env=sys.prefix,
        resources={"memory": 16, "runtime": 3600},
        name="caps[ethiopia]",
    )

    # make_artifacts takes folders: -o is the folder of <location>.hdf, --caps-dir the
    # folder of <location>.csv, and --pafs-dir and --preterm-dir the folder that holds
    # <location>/<file>.parquet. Each command takes them from its declared files with
    # dirname.
    p.add_command_step(
        'make_artifacts -vvv -l Ethiopia --yes -o "$(dirname {artifact})" '
        '--caps-dir "$(dirname {caps})" --stillbirth-rrs {rrs}',
        inputs={
            "caps": "generated/caps/ethiopia.csv",
            "rrs": "generated/iv_iron_stillbirth_rrs.csv",
        },
        outputs={"artifact": "paf/initial/ethiopia.hdf"},
        env=sys.prefix,
        resources=ARTIFACT_STEP_RESOURCES,
        name="paf_initial_artifact[ethiopia]",
    )

    p.add_simulation_step(
        spec=PAF_CODE_DIR / "lbwsg_paf_enn.yaml",
        branches=PAF_CODE_DIR / "lbwsg_paf_branches.yaml",
        artifact="paf/initial/ethiopia.hdf",
        outputs="paf/enn_simulation",
        env=sys.prefix,
        options=PAF_SIMULATION_OPTIONS,
        resources=SIMULATION_STEP_RESOURCES,
        name="paf_enn[ethiopia]",
    )

    p.add_command_step(
        "python {script} {run} 'calculated_lbwsg_paf*' \"$(dirname {paf})\"",
        inputs={"script": "scripts/collect_paf_results.py", "run": "paf/enn_simulation"},
        outputs={
            "paf": f"generated/pafs_enn/ethiopia/{PAF_FILE}",
            "paf_preterm": f"generated/pafs_enn/ethiopia/{PAF_PRETERM_FILE}",
        },
        env=sys.prefix,
        name="paf_enn_results[ethiopia]",
    )

    p.add_command_step(
        "cp {previous} {artifact} && "
        f'make_artifacts -vvv -l Ethiopia --yes -o "$(dirname {{artifact}})" {REPLACE_PAF_KEYS} '
        '--pafs-dir "$(dirname "$(dirname {paf})")"',
        inputs={
            "previous": "paf/initial/ethiopia.hdf",
            "paf": f"generated/pafs_enn/ethiopia/{PAF_FILE}",
            "paf_preterm": f"generated/pafs_enn/ethiopia/{PAF_PRETERM_FILE}",
        },
        outputs={"artifact": "paf/enn/ethiopia.hdf"},
        env=sys.prefix,
        resources=ARTIFACT_STEP_RESOURCES,
        name="paf_enn_artifact[ethiopia]",
    )

    p.add_simulation_step(
        spec=PAF_CODE_DIR / "lbwsg_paf.yaml",
        branches=PAF_CODE_DIR / "lbwsg_paf_branches.yaml",
        artifact="paf/enn/ethiopia.hdf",
        outputs="paf/lnn_simulation",
        env=sys.prefix,
        options=PAF_SIMULATION_OPTIONS,
        resources=SIMULATION_STEP_RESOURCES,
        name="paf_lnn[ethiopia]",
    )

    p.add_command_step(
        "python {script} {run} 'calculated_lbwsg_paf*' \"$(dirname {paf})\" && "
        "python {script} {run} 'calculated_late_neonatal_preterm*' \"$(dirname {preterm})\"",
        inputs={"script": "scripts/collect_paf_results.py", "run": "paf/lnn_simulation"},
        outputs={
            "paf": f"generated/pafs/ethiopia/{PAF_FILE}",
            "paf_preterm": f"generated/pafs/ethiopia/{PAF_PRETERM_FILE}",
            "preterm": f"generated/preterm/ethiopia/{PRETERM_PREVALENCE_FILE}",
        },
        env=sys.prefix,
        name="paf_lnn_results[ethiopia]",
    )

    # The status quo's final-artifact phase. Nothing reads this artifact, in the status
    # quo or here, because the full build below replaces it.
    p.add_command_step(
        "cp {previous} {artifact} && "
        f'make_artifacts -vvv -l Ethiopia --yes -o "$(dirname {{artifact}})" {REPLACE_PAF_KEYS} '
        '--pafs-dir "$(dirname "$(dirname {paf})")"',
        inputs={
            "previous": "paf/enn/ethiopia.hdf",
            "paf": f"generated/pafs/ethiopia/{PAF_FILE}",
            "paf_preterm": f"generated/pafs/ethiopia/{PAF_PRETERM_FILE}",
        },
        outputs={"artifact": "paf/final/ethiopia.hdf"},
        env=sys.prefix,
        resources=ARTIFACT_STEP_RESOURCES,
        name="paf_final_artifact[ethiopia]",
    )

    p.add_command_step(
        'make_artifacts -vvv -l Ethiopia --yes -o "$(dirname {artifact})" '
        '--caps-dir "$(dirname {caps})" --stillbirth-rrs {rrs} '
        '--pafs-dir "$(dirname "$(dirname {paf})")" '
        '--preterm-dir "$(dirname "$(dirname {preterm})")"',
        inputs={
            "caps": "generated/caps/ethiopia.csv",
            "rrs": "generated/iv_iron_stillbirth_rrs.csv",
            "paf": f"generated/pafs/ethiopia/{PAF_FILE}",
            "paf_preterm": f"generated/pafs/ethiopia/{PAF_PRETERM_FILE}",
            "preterm": f"generated/preterm/ethiopia/{PRETERM_PREVALENCE_FILE}",
        },
        outputs={"artifact": "artifact/ethiopia.hdf"},
        env=sys.prefix,
        resources=ARTIFACT_STEP_RESOURCES,
        name="artifact[ethiopia]",
    )

    #########################
    # Simulation and tests  #
    #########################

    for location, artifact in (
        ("ethiopia", "artifact/ethiopia.hdf"),
        ("pakistan", "frozen/pakistan.hdf"),
    ):
        p.add_simulation_step(
            spec=paths.MODEL_SPEC_PATH,
            branches=BRANCHES,
            artifact=artifact,
            outputs=f"simulation/{location}",
            env=sys.prefix,
            options={"project": PROJECT, **SIMULATION_OPTIONS},
            resources=SIMULATION_STEP_RESOURCES,
            name=f"simulation[{location}]",
        )

    p.add_command_step(
        f"python {{script}} --view {view_dir} --manifest {{manifest}} "
        "--run ethiopia={eth} --run pakistan={pak}",
        inputs={
            "script": "scripts/results_view.py",
            "eth": "simulation/ethiopia",
            "pak": "simulation/pakistan",
        },
        outputs={"manifest": "results_view.json"},
        env=sys.prefix,
        name="results_view",
    )

    p.add_command_step(
        f"cd {repo} && MNCNH_RESULTS_BASE_DIR={view_dir} pytest tests/ -k results "
        "--runslow --numprocesses 4 -p no:cacheprovider --junitxml={junit}",
        inputs={"manifest": "results_view.json", "guard": "guard/head.txt"},
        outputs={"junit": "results_tests/pytest.xml"},
        env=sys.prefix,
        # hemoglobin.ipynb reads a file under /snfs1. Four notebook kernels need more
        # than 2 GB; the Option 1 --local run peaked at 11.2 GB.
        resources={"memory": 16, "runtime": 3600, "cores": 4, "constraints": "archive"},
        name="results_tests",
    )
    return p


def _shell(path: Path) -> str:
    """Quote ``path`` for the shell and double its braces for the command template."""
    return shlex.quote(str(path)).replace("{", "{{").replace("}", "}}")
