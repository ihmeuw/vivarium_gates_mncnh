import os
from pathlib import Path

import vivarium_gates_mncnh
from vivarium_gates_mncnh.constants import metadata


def _from_environment(variable: str, default: Path) -> Path:
    """Return the path in environment variable ``variable`` if it is set, else ``default``.

    A pipeline sets these to hand the files its steps generated to ``make_artifacts``.
    Without them, the files are read from the source tree, where the status quo writes
    them.
    """
    value = os.environ.get(variable)
    return Path(value) if value else default


BASE_DIR = Path(vivarium_gates_mncnh.__file__).resolve().parent

ARTIFACT_ROOT = Path(
    f"/mnt/team/simulation_science/pub/models/{metadata.PROJECT_NAME}/artifacts/"
)
REPO_DATA_DIR = Path(__file__).parent.parent / "data"
CLUSTER_DATA_DIR = Path("/mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/data")
SHARED_DATA_DIR = Path("/mnt/team/simulation_science/pub/data")
HEMOGLOBIN_RELEASE_33_DATA_DIR = SHARED_DATA_DIR / "hemoglobin_release33"
ANC_DATA_DIR = CLUSTER_DATA_DIR / "antenatal_care"
HEMOGLOBIN_SCREENING_DATA_DIR = CLUSTER_DATA_DIR / "hemoglobin_screening"

LBWSG_PAF_OUTPUTS_DIR = REPO_DATA_DIR / "lbwsg_paf" / "outputs"
CALCULATED_PAFS_DIR = _from_environment(
    "MNCNH_CALCULATED_PAFS_DIR", LBWSG_PAF_OUTPUTS_DIR / "paf_outputs"
)
PRETERM_PREVALENCE_DIR = _from_environment(
    "MNCNH_PRETERM_PREVALENCE_DIR", LBWSG_PAF_OUTPUTS_DIR / "preterm_prevalence_outputs"
)

LBWSG_RR_CAPS_DIR = _from_environment(
    "MNCNH_LBWSG_RR_CAPS_DIR", REPO_DATA_DIR / "lbwsg_rr_caps" / "caps"
)
STILLBIRTH_RATIO_DATA_DIR = REPO_DATA_DIR / "stillbirth_ratio"
ORAL_IRON_DATA_DIR = REPO_DATA_DIR / "ifa_mms_gestation_shifts"
HEMOGLOBIN_EFFECTS_DATA_DIR = REPO_DATA_DIR / "hemoglobin_effects"
IV_IRON_STILLBIRTH_RRS_CSV = _from_environment(
    "MNCNH_IV_IRON_STILLBIRTH_RRS_CSV",
    HEMOGLOBIN_EFFECTS_DATA_DIR / "iv_iron_stillbirth_rrs.csv",
)
# Copied from /mnt/team/anemia/pub/emotive/mat_sep/pred_data.csv
MATERNAL_SEPSIS_HEMOGLOBIN_SHIFT_CSV = (
    HEMOGLOBIN_EFFECTS_DATA_DIR / "sepsis_on_hemoglobin" / "pred_data.csv"
)
HEMOGLOBIN_PAF_OUTPUTS_DIR = REPO_DATA_DIR / "hgb_pafs_maternal_disorders" / "outputs"
MODEL_SPEC_PATH = BASE_DIR / "model_specifications" / "model_spec.yaml"
BRANCHES_DIR = BASE_DIR / "model_specifications" / "branches"
FERRITIN_TESTING_COVERAGE_DATA_DIR = REPO_DATA_DIR / "ferritin_testing_coverage"
FACILITY_CHOICE_OPTIMIZATION_RESULTS_CSV = (
    REPO_DATA_DIR / "facility_choice" / "facility_choice_optimization_results.csv"
)
PPH_CROSSWALK_PARAMETERS_CSV = (
    REPO_DATA_DIR / "postpartum_hemorrhage_split" / "crosswalk_parameters.csv"
)
HEMORRHAGE_HEMOGLOBIN_SHIFT_DIR = REPO_DATA_DIR / "hemorrhage_hemoglobin_shift"
# MR-BRT causal attribution model from GBD anemia team: /mnt/team/anemia/pub/emotive/mat_hem/
HEMORRHAGE_HEMOGLOBIN_SHIFT_PRED_DATA_CSV = HEMORRHAGE_HEMOGLOBIN_SHIFT_DIR / "pred_data.csv"

# Update for new model results directory after model changes and runs
# This should match the directory after /mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/results/
MODEL_RESULTS_DIR = "emotive_with_live_hemoglobin_sd"
MODEL_NOTEBOOKS_DIR = BASE_DIR.parent.parent / "tests" / "model_notebooks"

# Where dagger pipeline runs keep their outputs and state, one folder per run name.
PIPELINE_ROOT = Path(
    f"/mnt/team/simulation_science/pub/models/{metadata.PROJECT_NAME}/pipelines/"
)
