"""The MNCNH data generation pipeline: generated inputs and one artifact per location.

Run it from the repository root, in the repository's environment::

    dagger run -c vivarium_gates_mncnh.pipelines.data_generation

The steps follow ``model_specifications/artifact_workflow.yaml``:

1. ``check_clean_working_tree``: stop if the source tree has uncommitted changes.
2. ``stillbirth``: the IV iron stillbirth RRs, for every location.
3. For each location:

   - ``caps``: the LBWSG RR caps.
   - The LBWSG PAF chain of ``run_paf_sim.py``: a first artifact, the early neonatal
     PAF simulation, an artifact with those PAFs, and the late neonatal PAF simulation.
     A results step after each simulation collects its results into the files that
     ``make_artifacts`` reads.
   - ``artifact``: the full build from the generated files. This is the pipeline's
     product, ``artifacts/<location>.hdf``. ``run_paf_sim.py`` has a fifth phase that
     puts the late neonatal PAFs into the chain's artifact. The workflow YAML's last
     step then deletes that artifact and builds it in full, so this pipeline goes
     to the full build directly.

Every step writes under ``PIPELINE_ROOT/<run name>/``. Nothing is written into the
source tree, so each ``make_artifacts`` step names the generated files it reads. The
first build of the PAF chain is the exception: it runs before any PAF simulation, so it
reads the committed PAF and preterm prevalence files from the source tree.

Not in this pipeline yet: the three hemoglobin steps that run per draw (birth effects,
sepsis effects and maternal disorder PAFs). Their scripts write only into the source
tree, so ``make_artifacts`` reads their committed outputs.
"""

import sys

from vivarium.dagger.frontend import Pipeline

from vivarium_gates_mncnh.constants import metadata, paths
from vivarium_gates_mncnh.pipelines.simulation import PROJECT

DATA_DIR = paths.BASE_DIR / "data"
PAF_CODE_DIR = DATA_DIR / "lbwsg_paf" / "code"

# The two keys that hold the results of the LBWSG PAF simulations.
REPLACE_PAF_KEYS = (
    " -r risk_factor.low_birth_weight_and_short_gestation.population_attributable_fraction"
    " -r cause.neonatal_preterm_birth.population_attributable_fraction"
)
PAF_FILE = "calculated_lbwsg_paf_on_cause.all_causes.all_cause_mortality_risk.parquet"
PAF_PRETERM_FILE = (
    "calculated_lbwsg_paf_on_cause.all_causes.all_cause_mortality_risk_preterm.parquet"
)
PRETERM_PREVALENCE_FILE = "calculated_late_neonatal_preterm_prevalence.parquet"

# The loader reads two files under /snfs1, which only archive nodes mount.
ARTIFACT_RESOURCES = {"memory": 10, "runtime": 3 * 3600, "constraints": "archive"}
# psimulate holds the step's node until its own Jobmon workflow ends.
PAF_SIMULATION_RESOURCES = {"memory": 4, "runtime": 2 * 3600}


def pipeline() -> Pipeline:
    """Build the generated inputs and the artifact of every location."""
    p = Pipeline(
        paths.PIPELINE_ROOT,
        run_name=paths.MODEL_RESULTS_DIR,
        root_inputs={
            "scripts/check_working_tree.py": paths.BASE_DIR
            / "tools"
            / "check_working_tree.py",
            "scripts/stillbirth.py": DATA_DIR
            / "hemoglobin_effects"
            / "hgb_birth_effect_generation.py",
            "scripts/generate_caps.py": DATA_DIR / "lbwsg_rr_caps" / "generate_caps.py",
            "scripts/collect_paf_results.py": paths.BASE_DIR
            / "tools"
            / "collect_paf_results.py",
        },
        resources={"project": PROJECT},
    )

    # The first data steps read this step's output, so they wait for the check.
    p.add_command_step(
        "python {check} && git rev-parse HEAD > {head}",
        inputs={"check": "scripts/check_working_tree.py"},
        outputs={"head": "guard/head.txt"},
        env=sys.prefix,
        name="check_clean_working_tree",
    )

    p.add_command_step(
        "python {script} -o {rrs}",
        inputs={"script": "scripts/stillbirth.py", "head": "guard/head.txt"},
        outputs={"rrs": "generated/iv_iron_stillbirth_rrs.csv"},
        env=sys.prefix,
        resources={"memory": 16, "runtime": 3600},
        name="stillbirth",
    )

    for location in metadata.LOCATIONS:
        _add_location_steps(p, location)
    return p


def _add_location_steps(p: Pipeline, location: str) -> None:
    """Add the caps, the LBWSG PAF chain and the artifact of one location."""
    loc = location.lower()
    rrs = "generated/iv_iron_stillbirth_rrs.csv"
    caps = f"generated/caps/{loc}.csv"
    enn_pafs = {
        "paf": f"generated/pafs_enn/{loc}/{PAF_FILE}",
        "paf_preterm": f"generated/pafs_enn/{loc}/{PAF_PRETERM_FILE}",
    }
    pafs = {
        "paf": f"generated/pafs/{loc}/{PAF_FILE}",
        "paf_preterm": f"generated/pafs/{loc}/{PAF_PRETERM_FILE}",
    }
    preterm = f"generated/preterm/{loc}/{PRETERM_PREVALENCE_FILE}"

    # make_artifacts takes folders: -o is the folder of <location>.hdf, --caps-dir the
    # folder of <location>.csv, and --pafs-dir and --preterm-dir the folder that holds
    # <location>/<file>.parquet. Each command takes them from its files with dirname.
    make_artifacts = "make_artifacts -l " + location + ' --yes -o "$(dirname {artifact})"'
    caps_and_rrs = ' --caps-dir "$(dirname {caps})" --stillbirth-rrs {rrs}'
    pafs_dir = ' --pafs-dir "$(dirname "$(dirname {paf})")"'
    collect_pafs = "python {script} {run} 'calculated_lbwsg_paf*' \"$(dirname {paf})\""

    p.add_command_step(
        "python {script} -l " + location + ' -o "$(dirname {caps})"',
        inputs={"script": "scripts/generate_caps.py", "head": "guard/head.txt"},
        outputs={"caps": caps},
        env=sys.prefix,
        resources={"memory": 16, "runtime": 2 * 3600},
        name=f"caps[{loc}]",
    )

    p.add_command_step(
        make_artifacts + caps_and_rrs,
        inputs={"caps": caps, "rrs": rrs},
        outputs={"artifact": f"paf/initial/{loc}.hdf"},
        env=sys.prefix,
        resources=ARTIFACT_RESOURCES,
        name=f"paf_initial_artifact[{loc}]",
    )

    p.add_simulation_step(
        spec=PAF_CODE_DIR / "lbwsg_paf_enn.yaml",
        branches=PAF_CODE_DIR / "lbwsg_paf_branches.yaml",
        artifact=f"paf/initial/{loc}.hdf",
        outputs=f"paf/enn_simulation/{loc}",
        env=sys.prefix,
        options={"project": PROJECT},
        resources=PAF_SIMULATION_RESOURCES,
        name=f"paf_enn[{loc}]",
    )

    p.add_command_step(
        collect_pafs,
        inputs={
            "script": "scripts/collect_paf_results.py",
            "run": f"paf/enn_simulation/{loc}",
        },
        outputs=enn_pafs,
        env=sys.prefix,
        name=f"paf_enn_results[{loc}]",
    )

    p.add_command_step(
        "cp {previous} {artifact} && " + make_artifacts + REPLACE_PAF_KEYS + pafs_dir,
        inputs={"previous": f"paf/initial/{loc}.hdf", **enn_pafs},
        outputs={"artifact": f"paf/enn/{loc}.hdf"},
        env=sys.prefix,
        resources=ARTIFACT_RESOURCES,
        name=f"paf_enn_artifact[{loc}]",
    )

    p.add_simulation_step(
        spec=PAF_CODE_DIR / "lbwsg_paf.yaml",
        branches=PAF_CODE_DIR / "lbwsg_paf_branches.yaml",
        artifact=f"paf/enn/{loc}.hdf",
        outputs=f"paf/lnn_simulation/{loc}",
        env=sys.prefix,
        options={"project": PROJECT},
        resources=PAF_SIMULATION_RESOURCES,
        name=f"paf_lnn[{loc}]",
    )

    p.add_command_step(
        collect_pafs + " && python {script} {run} 'calculated_late_neonatal_preterm*' "
        '"$(dirname {preterm})"',
        inputs={
            "script": "scripts/collect_paf_results.py",
            "run": f"paf/lnn_simulation/{loc}",
        },
        outputs={**pafs, "preterm": preterm},
        env=sys.prefix,
        name=f"paf_lnn_results[{loc}]",
    )

    p.add_command_step(
        make_artifacts
        + caps_and_rrs
        + pafs_dir
        + ' --preterm-dir "$(dirname "$(dirname {preterm})")"',
        inputs={"caps": caps, "rrs": rrs, **pafs, "preterm": preterm},
        outputs={"artifact": f"artifacts/{loc}.hdf"},
        env=sys.prefix,
        resources=ARTIFACT_RESOURCES,
        name=f"artifact[{loc}]",
    )
