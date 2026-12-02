"""The MNCNH data generation pipeline: generated inputs and one artifact per location.

Run it from the repository root, with the repository's ``.venv`` activated::

    dagger run -c vivarium_gates_mncnh.pipelines.data_generation

The steps follow ``model_specifications/artifact_workflow.yaml``. Every step writes
under ``PIPELINE_ROOT/<run name>/``, and nothing is written into the source tree:

- ``generated/`` holds the files that ``make_artifacts`` reads: the IV iron stillbirth
  RRs, the LBWSG RR caps, and the LBWSG PAFs and preterm prevalence.
- ``paf/`` holds the working artifacts and simulations of the LBWSG PAF chain.
- ``artifacts/<location>.hdf`` is the product.

The stillbirth RRs and the collection of each PAF simulation's results are python
steps: a function returns DataFrames, and dagger saves them at the declared keys. The
other steps run scripts and ``make_artifacts``. Those take folders, so each command
names its folders directly, and ``inputs`` and ``outputs`` name the files, which gives
dagger the order.

Not in this pipeline yet: the three hemoglobin steps that run per draw (birth effects,
sepsis effects and maternal disorder PAFs). Their scripts write only into the source
tree, so ``make_artifacts`` reads their committed outputs.
"""

from vivarium.dagger.frontend import Pipeline

from vivarium_gates_mncnh.constants import data_keys, metadata, paths
from vivarium_gates_mncnh.data.hemoglobin_effects import hgb_birth_effect_generation
from vivarium_gates_mncnh.pipelines.simulation import PROJECT
from vivarium_gates_mncnh.tools import collect_paf_results

GUARD_SCRIPT = paths.BASE_DIR / "tools" / "check_working_tree.py"
CAPS_SCRIPT = paths.REPO_DATA_DIR / "lbwsg_rr_caps" / "generate_caps.py"
PAF_CODE_DIR = paths.REPO_DATA_DIR / "lbwsg_paf" / "code"

# The files that a LBWSG PAF simulation's results are collected into.
PAF_FILE = f"{collect_paf_results.PAF_METRIC}.parquet"
PAF_PRETERM_FILE = f"{collect_paf_results.PAF_PRETERM_METRIC}.parquet"
PRETERM_PREVALENCE_FILE = f"{collect_paf_results.PRETERM_PREVALENCE_METRIC}.parquet"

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
            "inputs/stillbirth_bop_rrs.csv": hgb_birth_effect_generation.STILLBIRTH_BOP_RRS_CSV,
            "inputs/hemoglobin_exposure_artifact.hdf": (
                hgb_birth_effect_generation.GBD_EXPOSURE_ARTIFACT
            ),
        },
        resources={"project": PROJECT},
    )
    out = p.output_root / p.run_name
    generated = out / "generated"

    # Stop if the source tree has uncommitted changes. The caps steps name this step's
    # output as an input, so they wait for it, and every artifact waits for the caps.
    p.add_command_step(
        f"python {GUARD_SCRIPT} && git rev-parse HEAD > {out}/guard/head.txt",
        outputs={"head": "guard/head.txt"},
        name="check_clean_working_tree",
    )

    # A python step passes each input to the function as a parameter, so this step does
    # not wait for the guard; the artifacts that read its output do.
    p.add_python_step(
        hgb_birth_effect_generation.iv_iron_stillbirth_rrs,
        inputs={
            "bop_rrs": "inputs/stillbirth_bop_rrs.csv",
            "gbd_exposure_artifact": "inputs/hemoglobin_exposure_artifact.hdf",
        },
        outputs="generated/iv_iron_stillbirth_rrs.csv",
        resources={"memory": 16, "runtime": 3600},
        name="stillbirth",
    )

    for location in metadata.LOCATIONS:
        loc = location.lower()
        make_artifacts = f"make_artifacts -l {location} --yes"
        # {rrs} is dagger's placeholder for the step's "rrs" input.
        caps_and_rrs = f"--caps-dir {generated}/caps --stillbirth-rrs {{rrs}}"

        p.add_command_step(
            f"python {CAPS_SCRIPT} -l {location} -o {generated}/caps",
            inputs={"head": "guard/head.txt"},
            outputs={"caps": f"generated/caps/{loc}.csv"},
            resources={"memory": 16, "runtime": 2 * 3600},
            name=f"caps[{loc}]",
        )

        # The LBWSG PAFs come from two simulations, and the second needs the first's
        # PAFs in its artifact. The first artifact is built before either simulation,
        # so it reads the committed PAF and preterm prevalence files.
        p.add_command_step(
            f"{make_artifacts} -o {out}/paf/initial {caps_and_rrs}",
            inputs={
                "caps": f"generated/caps/{loc}.csv",
                "rrs": "generated/iv_iron_stillbirth_rrs.csv",
            },
            outputs={"artifact": f"paf/initial/{loc}.hdf"},
            resources=ARTIFACT_RESOURCES,
            name=f"paf_initial_artifact[{loc}]",
        )

        p.add_simulation_step(
            spec=PAF_CODE_DIR / "lbwsg_paf_enn.yaml",
            branches=PAF_CODE_DIR / "lbwsg_paf_branches.yaml",
            artifact=f"paf/initial/{loc}.hdf",
            outputs=f"paf/enn_simulation/{loc}",
            options={"project": PROJECT},
            resources=PAF_SIMULATION_RESOURCES,
            name=f"paf_enn[{loc}]",
        )

        p.add_python_step(
            collect_paf_results.pafs,
            inputs={"run": f"paf/enn_simulation/{loc}"},
            outputs={
                "paf": f"generated/pafs_enn/{loc}/{PAF_FILE}",
                "paf_preterm": f"generated/pafs_enn/{loc}/{PAF_PRETERM_FILE}",
            },
            name=f"paf_enn_results[{loc}]",
        )

        # A copy of the first artifact, with the two PAF keys built again from the
        # early neonatal results.
        p.add_command_step(
            f"cp {out}/paf/initial/{loc}.hdf {out}/paf/enn/{loc}.hdf && "
            f"{make_artifacts} -o {out}/paf/enn --pafs-dir {generated}/pafs_enn"
            f" -r {data_keys.LBWSG.PAF} -r {data_keys.PRETERM_BIRTH.PAF}",
            inputs={
                "previous": f"paf/initial/{loc}.hdf",
                "paf": f"generated/pafs_enn/{loc}/{PAF_FILE}",
                "paf_preterm": f"generated/pafs_enn/{loc}/{PAF_PRETERM_FILE}",
            },
            outputs={"artifact": f"paf/enn/{loc}.hdf"},
            resources=ARTIFACT_RESOURCES,
            name=f"paf_enn_artifact[{loc}]",
        )

        p.add_simulation_step(
            spec=PAF_CODE_DIR / "lbwsg_paf.yaml",
            branches=PAF_CODE_DIR / "lbwsg_paf_branches.yaml",
            artifact=f"paf/enn/{loc}.hdf",
            outputs=f"paf/lnn_simulation/{loc}",
            options={"project": PROJECT},
            resources=PAF_SIMULATION_RESOURCES,
            name=f"paf_lnn[{loc}]",
        )

        p.add_python_step(
            collect_paf_results.pafs_and_preterm_prevalence,
            inputs={"run": f"paf/lnn_simulation/{loc}"},
            outputs={
                "paf": f"generated/pafs/{loc}/{PAF_FILE}",
                "paf_preterm": f"generated/pafs/{loc}/{PAF_PRETERM_FILE}",
                "preterm": f"generated/preterm/{loc}/{PRETERM_PREVALENCE_FILE}",
            },
            name=f"paf_lnn_results[{loc}]",
        )

        # The full build from the generated files. artifact_workflow.yaml also ends
        # with a full build, which replaces the artifact of run_paf_sim.py's last
        # phase, so this pipeline has no step for that phase.
        p.add_command_step(
            f"{make_artifacts} -o {out}/artifacts {caps_and_rrs}"
            f" --pafs-dir {generated}/pafs --preterm-dir {generated}/preterm",
            inputs={
                "caps": f"generated/caps/{loc}.csv",
                "rrs": "generated/iv_iron_stillbirth_rrs.csv",
                "paf": f"generated/pafs/{loc}/{PAF_FILE}",
                "paf_preterm": f"generated/pafs/{loc}/{PAF_PRETERM_FILE}",
                "preterm": f"generated/preterm/{loc}/{PRETERM_PREVALENCE_FILE}",
            },
            outputs={"artifact": f"artifacts/{loc}.hdf"},
            resources=ARTIFACT_RESOURCES,
            name=f"artifact[{loc}]",
        )
    return p
