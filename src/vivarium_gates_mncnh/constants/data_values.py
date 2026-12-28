from datetime import datetime
from typing import NamedTuple

from vivarium_gates_mncnh.constants.data_keys import (
    FACILITY_CHOICE,
    IFA_SUPPLEMENTATION,
    MMN_SUPPLEMENTATION,
    NO_AZITHROMYCIN_RISK,
    NO_CPAP_RISK,
)
from vivarium_gates_mncnh.utilities import (
    get_lognorm_from_quantiles,
    get_norm,
    get_truncnorm,
    get_uniform_distribution_from_limits,
)

##########################
# Constant scalar values #
##########################

# Time conversion constants
DAYS_PER_YEAR = 365.25
DAYS_PER_WEEK = 7
MONTHS_PER_YEAR = 12

# Postpartum period boundaries (measured from the end of pregnancy) used for the
# hemorrhage hemoglobin shifts and anemia YLD calculations. Early postpartum is
# 0-6 weeks; late postpartum is 6-39 weeks (39 weeks being the point at which the
# GBD 2023 postpartum-hemorrhage hemoglobin shift curve returns to ~0).
EARLY_POSTPARTUM_END_DAYS = 6 * DAYS_PER_WEEK  # 6 weeks
LATE_POSTPARTUM_END_DAYS = 39 * DAYS_PER_WEEK  # 39 weeks

# GBD sequela IDs for maternal hemorrhage severity splits
MODERATE_HEMORRHAGE_SEQUELA_ID = 180
SEVERE_HEMORRHAGE_SEQUELA_ID = 181

# Postpartum period labels (shared between loader and component)
EARLY_POSTPARTUM_PERIOD = "early_postpartum"
LATE_POSTPARTUM_PERIOD = "late_postpartum"

# Threshold for children to be considered underweight (in grams)
LOW_BIRTH_WEIGHT_THRESHOLD = 2500

# Ages (in years) for neonatal period
EARLY_NEONATAL_AGE_START = 0.0  # 0 days
LATE_NEONATAL_AGE_START = 0.01917808  # 7 days
LATE_NEONATAL_AGE_END = 0.07671233  # 28 days

# Neonatal age-group -> (age_start, age_end) bounds. Single source of truth
# shared by the hemoglobin sepsis-effect generator and the artifact loaders.
# Keyed both by GBD age_group_id (2 = early, 3 = late neonatal) and by label.
NEONATAL_AGE_GROUP_ID_BOUNDS = {
    2: (EARLY_NEONATAL_AGE_START, LATE_NEONATAL_AGE_START),
    3: (LATE_NEONATAL_AGE_START, LATE_NEONATAL_AGE_END),
}
NEONATAL_AGE_MAP = {
    "early_neonatal": (EARLY_NEONATAL_AGE_START, LATE_NEONATAL_AGE_START),
    "late_neonatal": (LATE_NEONATAL_AGE_START, LATE_NEONATAL_AGE_END),
}

# Placeholder visit times for those who didn't attend ANC
# The particular values don't matter in terms of the final results,
# and are defined as the earliest possible time that the earliest
# simulant could have visited
TIME_OF_FIRST_ANC_VISIT_PLACEHOLDER = 6 / 52
TIME_OF_LATER_ANC_VISIT_PLACEHOLDER = 12 / 52


class __PregnancyOutcome(NamedTuple):
    PARTIAL_TERM_OUTCOME = "partial_term"
    FULL_TERM_OUTCOME = "full_term"
    LIVE_BIRTH_OUTCOME = "live_birth"
    STILLBIRTH_OUTCOME = "stillbirth"
    INVALID_OUTCOME = "invalid"  ## For sex of partial births


PREGNANCY_OUTCOMES = __PregnancyOutcome()


class _Durations(NamedTuple):
    PARTIAL_TERM_LOWER_WEEKS = 6.0
    PARTIAL_TERM_UPPER_WEEKS = 24.0


DURATIONS = _Durations()


NUM_DRAWS = 250

# GBD 2021 LBWSG-affected cause_ids (human-readable cause names in the inline comments).
# Consumed by the loader that builds the affected-causes mortality-risk artifact key,
# which sums deaths over these cause ids.
LBWSG_AFFECTED_CAUSE_IDS = [
    302,  # diarrheal_diseases
    322,  # lower_respiratory_infections
    328,  # upper_respiratory_infections
    329,  # otitis_media
    332,  # meningitis
    337,  # encephalitis
    381,  # neonatal_preterm_birth
    382,  # neonatal_encephalopathy_due_to_birth_asphyxia_and_trauma
    383,  # neonatal_sepsis_and_other_neonatal_infections
    384,  # hemolytic_disease_and_other_neonatal_jaundice
    385,  # other_neonatal_disorders
    686,  # sudden_infant_death_syndrome
]


class _SimulationEventNames(NamedTuple):
    # Constants for the simulation events. Used for string comparison in components.
    FIRST_TRIMESTER_ANC = "first_trimester_anc"
    LATER_PREGNANCY_SCREENING = "later_pregnancy_screening"
    LATER_PREGNANCY_INTERVENTION = "later_pregnancy_intervention"
    LATER_PREGNANCY_VISIT_TIMING = "later_pregnancy_visit_timing"
    ULTRASOUND = "ultrasound"
    DELIVERY_FACILITY = "delivery_facility"
    AZITHROMYCIN_ACCESS = "azithromycin_access"
    MISOPROSTOL_ACCESS = "misoprostol_access"
    EMOTIVE_ACCESS = "emotive_access"
    CPAP_ACCESS = "cpap_access"
    ACS_ACCESS = "acs_access"
    ANTIBIOTICS_ACCESS = "antibiotics_access"
    PROBIOTICS_ACCESS = "probiotics_access"
    MATERNAL_SEPSIS = "maternal_sepsis_and_other_maternal_infections"
    POSTPARTUM_HEMORRHAGE = "postpartum_hemorrhage"
    OBSTRUCTED_LABOR = "maternal_obstructed_labor_and_uterine_rupture"
    ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY = "abortion_miscarriage_ectopic_pregnancy"
    MATERNAL_HYPERTENSIVE_DISORDERS = "maternal_hypertensive_disorders"
    ANTEPARTUM_MATERNAL_DISORDERS_MORTALITY = "antepartum_maternal_disorders_mortality"
    POSTPARTUM_DEPRESSION = "postpartum_depression"
    RESIDUAL_MATERNAL_DISORDERS = "residual_maternal_disorders"
    MORTALITY = "mortality"
    EARLY_POSTPARTUM = "early_postpartum"
    LATE_POSTPARTUM = "late_postpartum"
    EARLY_NEONATAL_MORTALITY = "early_neonatal_mortality"
    LATE_NEONATAL_MORTALITY = "late_neonatal_mortality"


SIMULATION_EVENT_NAMES = _SimulationEventNames()

SIMULATION_STEPS = [
    SIMULATION_EVENT_NAMES.FIRST_TRIMESTER_ANC,
    SIMULATION_EVENT_NAMES.LATER_PREGNANCY_SCREENING,
    SIMULATION_EVENT_NAMES.LATER_PREGNANCY_INTERVENTION,
    SIMULATION_EVENT_NAMES.LATER_PREGNANCY_VISIT_TIMING,
    SIMULATION_EVENT_NAMES.ULTRASOUND,
    SIMULATION_EVENT_NAMES.ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY,
    SIMULATION_EVENT_NAMES.MATERNAL_HYPERTENSIVE_DISORDERS,
    SIMULATION_EVENT_NAMES.ANTEPARTUM_MATERNAL_DISORDERS_MORTALITY,
    SIMULATION_EVENT_NAMES.DELIVERY_FACILITY,
    SIMULATION_EVENT_NAMES.AZITHROMYCIN_ACCESS,
    SIMULATION_EVENT_NAMES.MISOPROSTOL_ACCESS,
    SIMULATION_EVENT_NAMES.EMOTIVE_ACCESS,
    SIMULATION_EVENT_NAMES.CPAP_ACCESS,
    SIMULATION_EVENT_NAMES.ACS_ACCESS,
    SIMULATION_EVENT_NAMES.ANTIBIOTICS_ACCESS,
    SIMULATION_EVENT_NAMES.PROBIOTICS_ACCESS,
    SIMULATION_EVENT_NAMES.OBSTRUCTED_LABOR,
    SIMULATION_EVENT_NAMES.POSTPARTUM_HEMORRHAGE,
    SIMULATION_EVENT_NAMES.MATERNAL_SEPSIS,
    SIMULATION_EVENT_NAMES.RESIDUAL_MATERNAL_DISORDERS,
    SIMULATION_EVENT_NAMES.MORTALITY,
    SIMULATION_EVENT_NAMES.EARLY_POSTPARTUM,
    SIMULATION_EVENT_NAMES.LATE_POSTPARTUM,
    SIMULATION_EVENT_NAMES.EARLY_NEONATAL_MORTALITY,
    SIMULATION_EVENT_NAMES.LATE_NEONATAL_MORTALITY,
    SIMULATION_EVENT_NAMES.POSTPARTUM_DEPRESSION,
]


ANEMIA_MEASUREMENT_EVENTS = [
    SIMULATION_EVENT_NAMES.FIRST_TRIMESTER_ANC,
    SIMULATION_EVENT_NAMES.LATER_PREGNANCY_VISIT_TIMING,
    SIMULATION_EVENT_NAMES.ULTRASOUND,
    SIMULATION_EVENT_NAMES.EARLY_POSTPARTUM,
    SIMULATION_EVENT_NAMES.LATE_POSTPARTUM,
]


class __UltrasoundTypes(NamedTuple):
    STANDARD: str = "standard"
    NO_ULTRASOUND: str = "no_ultrasound"
    AI_ASSISTED: str = "AI_assisted"


ULTRASOUND_TYPES = __UltrasoundTypes()


class __ANCAttendanceTypes(NamedTuple):
    NONE: str = "none"
    LATER_PREGNANCY_ONLY: str = "later_pregnancy_only"
    FIRST_TRIMESTER_ONLY: str = "first_trimester_only"
    FIRST_TRIMESTER_AND_LATER_PREGNANCY: str = "first_trimester_and_later_pregnancy"


ANC_ATTENDANCE_TYPES = __ANCAttendanceTypes()


class __HemoglobinTestResults(NamedTuple):
    LOW: str = "low"
    ADEQUATE: str = "adequate"


HEMOGLOBIN_TEST_RESULTS = __HemoglobinTestResults()


class __ANCRates(NamedTuple):
    RECEIVED_ULTRASOUND = {
        # https://vivarium-research.readthedocs.io/en/latest/models/concept_models/vivarium_mncnh_portfolio/ai_ultrasound_module/module_document.html#id7
        "Ethiopia": 0.607,
        "Nigeria": 0.587,
        "Pakistan": 0.667,
    }
    # https://vivarium-research.readthedocs.io/en/latest/models/concept_models/vivarium_mncnh_portfolio/ai_ultrasound_module/module_document.html#baseline-coverage
    ULTRASOUND_TYPE = {
        "Ethiopia": {
            ULTRASOUND_TYPES.STANDARD: 1.0,
            ULTRASOUND_TYPES.AI_ASSISTED: 0.0,
        },
        "Nigeria": {
            ULTRASOUND_TYPES.STANDARD: 1.0,
            ULTRASOUND_TYPES.AI_ASSISTED: 0.0,
        },
        "Pakistan": {
            ULTRASOUND_TYPES.STANDARD: 1.0,
            ULTRASOUND_TYPES.AI_ASSISTED: 0.0,
        },
    }
    # https://vivarium-research.readthedocs.io/en/latest/models/concept_models/vivarium_mncnh_portfolio/ai_ultrasound_module/module_document.html#calculation-of-estimated-gestational-age
    STATED_GESTATIONAL_AGE_STANDARD_DEVIATION = {
        ULTRASOUND_TYPES.NO_ULTRASOUND: 10.0 / 7,
        ULTRASOUND_TYPES.STANDARD: 6.7 / 7,
        ULTRASOUND_TYPES.AI_ASSISTED: 5.0 / 7,
    }


ANC_RATES = __ANCRates()


class __Columns(NamedTuple):
    EXIT_TIME = "exit_time"
    MOTHER_SEX = "sex"
    MOTHER_ALIVE = "is_alive"
    CHILD_ALIVE = "child_alive"
    MOTHER_AGE = "age"
    CHILD_AGE = "child_age"
    MOTHER_CAUSE_OF_DEATH = "cause_of_death"
    CHILD_CAUSE_OF_DEATH = "child_cause_of_death"
    CHILD_EXIT_STEP = "child_exit_step"
    MOTHER_YEARS_OF_LIFE_LOST = "years_of_life_lost"
    CHILD_YEARS_OF_LIFE_LOST = "child_years_of_life_lost"
    LOCATION = "location"
    PREGNANCY_OUTCOME = "pregnancy_outcome"
    SEX_OF_CHILD = "sex_of_child"
    BIRTH_WEIGHT_EXPOSURE = "birth_weight.exposure"
    GESTATIONAL_AGE_EXPOSURE = "gestational_age.exposure"
    # Pre-intervention (unmodified) LBWSG exposure: the raw LBWSG-distribution draw
    # WITHOUT the intervention modifiers (IFA/MMS, oral/IV iron) that shift the
    # ``*.birth_exposure`` pipelines. Used to compute the baseline all-cause RR for the
    # LBWSG-unaffected fraction of neonatal mortality (see NeonatalMortality decomposition).
    BIRTH_WEIGHT_UNMODIFIED_EXPOSURE = "birth_weight.unmodified_exposure"
    GESTATIONAL_AGE_UNMODIFIED_EXPOSURE = "gestational_age.unmodified_exposure"
    ANC_ATTENDANCE = "anc_attendance"
    TIME_OF_FIRST_ANC_VISIT = "time_of_first_anc_visit"
    TIME_OF_LATER_ANC_VISIT = "time_of_later_anc_visit"
    DELIVERY_FACILITY_TYPE = "delivery_facility_type"
    ULTRASOUND_TYPE = "ultrasound_type"
    STATED_GESTATIONAL_AGE = "stated_gestational_age"
    MATERNAL_SEPSIS = "maternal_sepsis_and_other_maternal_infections"
    POSTPARTUM_HEMORRHAGE = "postpartum_hemorrhage"
    POSTPARTUM_HEMORRHAGE_SEVERITY = "postpartum_hemorrhage_severity"
    ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY = "abortion_miscarriage_ectopic_pregnancy"
    MATERNAL_HYPERTENSIVE_DISORDERS = "maternal_hypertensive_disorders"
    MATERNAL_HYPERTENSIVE_DISORDERS_SEVERITY = "maternal_hypertensive_disorders_severity"
    OBSTRUCTED_LABOR = "maternal_obstructed_labor_and_uterine_rupture"
    RESIDUAL_MATERNAL_DISORDERS = "residual_maternal_disorders"
    CPAP_AVAILABLE = "cpap_available"
    ACS_AVAILABLE = "acs_available"
    ANTIBIOTICS_AVAILABLE = "antibiotics_available"
    PARTIAL_TERM_PREGNANCY_DURATION = "partial_term_pregnancy_duration"
    PROBIOTICS_AVAILABLE = "probiotics_available"
    AZITHROMYCIN_AVAILABLE = "azithromycin_available"
    MISOPROSTOL_AVAILABLE = "misoprostol_available"
    EMOTIVE_AVAILABLE = "emotive_available"
    HEMOGLOBIN_EXPOSURE = "hemoglobin_exposure"
    ORAL_IRON_INTERVENTION = "oral_iron_intervention"
    IV_IRON_INTERVENTION = "iv_iron_intervention"
    POSTPARTUM_DEPRESSION = "postpartum_depression"
    POSTPARTUM_DEPRESSION_CASE_TYPE = "postpartum_depression_case_type"
    POSTPARTUM_DEPRESSION_CASE_DURATION = "postpartum_depression_case_duration"
    HEMOGLOBIN_SCREENING_COVERAGE = "hemoglobin_screening_coverage"
    FERRITIN_SCREENING_COVERAGE = "ferritin_screening_coverage"
    TESTED_HEMOGLOBIN = "tested_hemoglobin"
    TESTED_FERRITIN = "tested_ferritin"
    FIRST_TRIMESTER_HEMOGLOBIN_EXPOSURE = "first_trimester_hemoglobin_exposure"
    ANEMIA_STATUS_DURING_PREGNANCY = "anemia_status_during_pregnancy"
    ANEMIA_INTERVENTION_PROPENSITY = "anemia_intervention_propensity"
    RDS_INTERVENTION_PROPENSITY = "rds_intervention_propensity"


COLUMNS = __Columns()


# TODO: add other maternal disorders when implemented
MATERNAL_DISORDERS = [
    COLUMNS.OBSTRUCTED_LABOR,
    COLUMNS.POSTPARTUM_HEMORRHAGE,
    COLUMNS.MATERNAL_SEPSIS,
    COLUMNS.ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY,
    COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS,
    COLUMNS.RESIDUAL_MATERNAL_DISORDERS,
]

HEMORRHAGE_CAUSES = [
    COLUMNS.POSTPARTUM_HEMORRHAGE,
]

# The phase picks which mortality pass resolves the death, not when incidence
# happens. HDP incidence is set in the pregnancy band, but its deaths resolve
# in the intrapartum pass.
MATERNAL_DISORDER_PHASE = {
    COLUMNS.ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY: "antepartum",
    COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS: "intrapartum",
    COLUMNS.OBSTRUCTED_LABOR: "intrapartum",
    COLUMNS.POSTPARTUM_HEMORRHAGE: "intrapartum",
    COLUMNS.MATERNAL_SEPSIS: "intrapartum",
    COLUMNS.RESIDUAL_MATERNAL_DISORDERS: "intrapartum",
}

ANTEPARTUM_MATERNAL_DISORDERS = [
    disorder for disorder, phase in MATERNAL_DISORDER_PHASE.items() if phase == "antepartum"
]
INTRAPARTUM_MATERNAL_DISORDERS = [
    disorder for disorder, phase in MATERNAL_DISORDER_PHASE.items() if phase == "intrapartum"
]

if set(MATERNAL_DISORDER_PHASE) != set(MATERNAL_DISORDERS):
    raise ValueError(
        "MATERNAL_DISORDER_PHASE must assign a phase to exactly the MATERNAL_DISORDERS causes."
    )


CHILD_LOOKUP_COLUMN_MAPPER = {
    "sex": COLUMNS.SEX_OF_CHILD,
    "age_start": "child_age_start",
    "age_end": "child_age_end",
}


class __NeonatalCauses(NamedTuple):
    PRETERM_BIRTH_WITH_RDS = "neonatal_preterm_birth_with_rds"
    PRETERM_BIRTH_WITHOUT_RDS = "neonatal_preterm_birth_without_rds"
    NEONATAL_SEPSIS = "neonatal_sepsis_and_other_neonatal_infections"
    NEONATAL_ENCEPHALOPATHY = "neonatal_encephalopathy_due_to_birth_asphyxia_and_trauma"


NEONATAL_CAUSES = __NeonatalCauses()
CAUSES_OF_NEONATAL_MORTALITY = [
    NEONATAL_CAUSES.PRETERM_BIRTH_WITH_RDS,
    NEONATAL_CAUSES.PRETERM_BIRTH_WITHOUT_RDS,
    NEONATAL_CAUSES.NEONATAL_SEPSIS,
    NEONATAL_CAUSES.NEONATAL_ENCEPHALOPATHY,
]


class __Pipelines(NamedTuple):
    LBWSG_ACMR_PAF_MODIFIER = "lbwsg_paf_on_all_causes.all_cause_mortality_risk.paf"
    ACMR = "all_causes.all_cause_mortality_risk"
    ACMR_PAF = "all_causes.all_cause_mortality_risk.paf"
    DEATH_IN_AGE_GROUP_PROBABILITY = "death_in_age_group_probability"
    NEONATAL_PRETERM_BIRTH_WITH_RDS = (
        "neonatal_preterm_birth_with_rds.cause_specific_mortality_risk"
    )
    PRETERM_WITH_RDS_FINAL_CSMR = "neonatal_preterm_birth_with_rds.csmr"
    NEONATAL_PRETERM_BIRTH_WITHOUT_RDS = (
        "neonatal_preterm_birth_without_rds.cause_specific_mortality_risk"
    )
    NEONATAL_SEPSIS = (
        "neonatal_sepsis_and_other_neonatal_infections.cause_specific_mortality_risk"
    )
    NEONATAL_ENCEPHALOPATHY = "neonatal_encephalopathy_due_to_birth_asphyxia_and_trauma.cause_specific_mortality_risk"
    PRETERM_WITHOUT_RDS_FINAL_CSMR = "neonatal_preterm_birth_without_rds.csmr"
    NEONATAL_SEPSIS_FINAL_CSMR = "neonatal_sepsis_and_other_neonatal_infections.csmr"
    NEONATAL_ENCEPHALOPATHY_FINAL_CSMR = (
        "neonatal_encephalopathy_due_to_birth_asphyxia_and_trauma.csmr"
    )
    PRETERM_WITH_RDS_RR = "low_birth_weight_and_short_gestation_on_neonatal_preterm_birth_with_rds.cause_specific_mortality_risk.relative_risk"
    PRETERM_WITHOUT_RDS_RR = "low_birth_weight_and_short_gestation_on_neonatal_preterm_birth_without_rds.cause_specific_mortality_risk.relative_risk"
    NEONATAL_SEPSIS_RR = "low_birth_weight_and_short_gestation_on_neonatal_sepsis_and_other_neonatal_infections.cause_specific_mortality_risk.relative_risk"
    HEMOGLOBIN_NEONATAL_SEPSIS_RR = "hemoglobin_on_neonatal_sepsis_and_other_neonatal_infections.cause_specific_mortality_risk.relative_risk"
    NEONATAL_ENCEPHALOPATHY_RR = "low_birth_weight_and_short_gestation_on_neonatal_encephalopathy_due_to_birth_asphyxia_and_trauma.cause_specific_mortality_risk.relative_risk"
    ACMR_RR = "low_birth_weight_and_short_gestation_on_all_causes.all_cause_mortality_risk.relative_risk"
    # Baseline (pre-intervention exposure) all-cause LBWSG relative risk. Parallel to
    # ACMR_RR but computed from the unmodified birth weight / gestational age exposure.
    ACMR_BASELINE_RR = "low_birth_weight_and_short_gestation_on_all_causes.all_cause_mortality_risk.baseline_relative_risk"
    BIRTH_WEIGHT_EXPOSURE = "birth_weight.birth_exposure"
    GESTATIONAL_AGE_EXPOSURE = "gestational_age.birth_exposure"

    PREGNANCY_DURATION = "pregnancy_duration"
    BIRTH_OUTCOME_PROBABILITIES = "birth_outcome_probabilities"
    MATERNAL_SEPSIS_INCIDENCE_RISK = (
        "maternal_sepsis_and_other_maternal_infections.incidence_risk"
    )
    # Risk of a 300 mL+ postpartum hemorrhage per full-term birth
    POSTPARTUM_HEMORRHAGE_INCIDENCE_RISK = "postpartum_hemorrhage.incidence_risk"
    # Conditional probabilities of progressing along the blood-loss cascade
    POSTPARTUM_HEMORRHAGE_PROBABILITY_500ML_GIVEN_300ML = (
        "postpartum_hemorrhage.probability_500ml_given_300ml"
    )
    POSTPARTUM_HEMORRHAGE_PROBABILITY_1L_GIVEN_500ML = (
        "postpartum_hemorrhage.probability_1l_given_500ml"
    )
    # Risk of any hypertensive disorder of pregnancy per full-term birth
    MATERNAL_HYPERTENSIVE_DISORDERS_INCIDENCE_RISK = (
        "maternal_hypertensive_disorders.incidence_risk"
    )
    # Conditional probabilities of progressing along the HDP severity cascade
    MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_PRE_ECLAMPSIA = (
        "maternal_hypertensive_disorders.probability_pre_eclampsia"
    )
    MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_SEVERE_PRE_ECLAMPSIA = (
        "maternal_hypertensive_disorders.probability_severe_pre_eclampsia"
    )
    MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_ECLAMPSIA = (
        "maternal_hypertensive_disorders.probability_eclampsia"
    )
    IFA_SUPPLEMENTATION = "iron_folic_acid_supplementation.exposure"
    MMN_SUPPLEMENTATION = "multiple_micronutrient_supplementation.exposure"
    HEMOGLOBIN_EXPOSURE = "hemoglobin.exposure"
    FIRST_ANC_HEMOGLOBIN_EXPOSURE = "first_anc_hemoglobin.exposure"
    IFA_DELETED_HEMOGLOBIN_EXPOSURE = "ifa_deleted_hemoglobin.exposure"
    NON_PREGNANT_HEMOGLOBIN_EXPOSURE = "non_pregnant_hemoglobin.exposure"
    ORAL_IRON_INTERVENTION = "oral_iron_intervention.exposure"


PIPELINES = __Pipelines()


# https://vivarium-research.readthedocs.io/en/latest/models/causes/neonatal/preterm_birth.html#id5
PRETERM_DEATHS_DUE_TO_RDS_PROBABILITY = 0.85
# NOTE: This is an arbitrary value that must be greater than 0 and less than LATE_NEONATAL_AGE_START.
# It is used in a tricky-to-understand way to deal with stillbirths. It is the boundary between
# a "stillbirth" child_age_group bin [0, CHILD_INITIALIZATION_AGE) and the early_neonatal bin
# (see get_child_age_bins). Every child is initialized at CHILD_INITIALIZATION_AGE / 2
# (see NewChildren.initialize_children), i.e. into the stillbirth bin. On each neonatal mortality
# step, NewChildren.on_time_step (priority 0, before mortality) ages *only live births* up to the
# real age-group midpoint so their age-based lookups (ACMR, life expectancy, ...) resolve into the
# correct neonatal bin. Stillbirths (child_alive == False) are never aged up and stay in the
# stillbirth bin.
# NOTE: The stillbirth bin is NOT used as a lookup input and we do NOT observe YLLs for stillbirths.
# All mortality/lookup evaluation is gated on child_alive == True, so stillbirths never reach an
# age-based lookup; their child_years_of_life_lost is initialized to 0 and never updated, and they
# are additionally an excluded_cause in the NeonatalBurdenObserver. The stillbirth bin's only live
# role is results stratification: child_age_group maps stillbirths (age ~0) into the "stillbirth"
# category, which is an excluded_category (see ResultsStratifier), keeping stillbirths out of the
# age-stratified outputs rather than contaminating the early_neonatal stratum.
# It is a bit tricky to think through when we need to modify our approach to match this.
# For example, we leave all early neonatal PAFs as starting at 0, which is fine because the early neonatal
# period in GBD (0-7 days) is a superset of the early neonatal period in our sim (0.1 days-7 days) and
# we don't apply any risk effects that would use a PAF to stillbirths.
CHILD_INITIALIZATION_AGE = 0.1 / 365.0


class __DeliveryFacilityTypes(NamedTuple):
    HOME = "home"
    CEmONC = "CEmONC"
    BEmONC = "BEmONC"
    NONE = "none"


DELIVERY_FACILITY_TYPES = __DeliveryFacilityTypes()


# Probability each of these facility types has access to CPAP
CPAP_ACCESS_PROBABILITIES = {
    "Ethiopia": {
        # https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/neonatal/cpap_intervention.html#baseline-coverage-and-rr-data
        NO_CPAP_RISK.P_CPAP_BEMONC: get_norm(0.075, 0.02**2),
        NO_CPAP_RISK.P_CPAP_CEMONC: get_norm(0.393, 0.05**2),
        NO_CPAP_RISK.P_CPAP_HOME: get_norm(0.0, 0.00**2),
    },
    # https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/neonatal/cpap_intervention.html#baseline-coverage-and-rr-data
    "Nigeria": {
        NO_CPAP_RISK.P_CPAP_BEMONC: get_norm(0.075, 0.02**2),
        NO_CPAP_RISK.P_CPAP_CEMONC: get_norm(0.393, 0.05**2),
        NO_CPAP_RISK.P_CPAP_HOME: get_norm(0.0, 0.00**2),
    },
    # https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/neonatal/cpap_intervention.html#baseline-coverage-and-rr-data
    "Pakistan": {
        NO_CPAP_RISK.P_CPAP_BEMONC: get_norm(0.075, 0.02**2),
        NO_CPAP_RISK.P_CPAP_CEMONC: get_norm(0.393, 0.05**2),
        NO_CPAP_RISK.P_CPAP_HOME: get_norm(0.0, 0.00**2),
    },
}
# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/neonatal/cpap_intervention.html#id7
CPAP_RELATIVE_RISK_DISTRIBUTION = get_lognorm_from_quantiles(0.53, 0.34, 0.83)

# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/intrapartum/acs_intervention.html#id22
ACS_RELATIVE_RISK_DISTRIBUTION = get_lognorm_from_quantiles(0.84, 0.72, 0.97)
# Only simulants believed to be delivering an early or moderate preterm infant are eligible
# for ACS. The BMGF assumption is 26-33 weeks, narrower than the WHO 2022 24-34 weeks.
# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/intrapartum/acs_intervention.html#vivarium-modeling-strategy
ACS_ELIGIBLE_GESTATIONAL_AGE_RANGE = (26, 33)  # weeks, inclusive

# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/neonatal/antibiotics_intervention.html#id32
# Model 8.3+ sets coverage values at location level and not birth facility/location level
ANTIBIOTIC_BASELINE_COVERAGE = {
    "Ethiopia": 0.5,
    "Nigeria": 0.0,
    "Pakistan": 0.0,
}
ANTIBIOTIC_RELATIVE_RISK_DISTRIBUTION = get_lognorm_from_quantiles(0.78, 0.60, 1.00)

# http://vivarium-research.readthedocs.io/en/latest/models/intervention_models/neonatal/probiotics_intervention.html#baseline-coverage-data
PROBIOTICS_BASELINE_COVERAGE_PROABILITY = 0.0
# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/neonatal/probiotics_intervention.html#id14
PROBIOTICS_RELATIVE_RISK_DISTRIBUTION = get_lognorm_from_quantiles(0.81, 0.72, 0.91)


class __Interventions(NamedTuple):
    CPAP: str = "cpap"
    ACS: str = "acs"
    ANTIBIOTICS: str = "antibiotics"
    PROBIOTICS: str = "probiotics"
    AZITHROMYCIN: str = "azithromycin"
    MISOPROSTOL: str = "misoprostol"
    IV_IRON: str = "iv_iron"
    EMOTIVE: str = "emotive"


INTERVENTIONS = __Interventions()
INTERVENTION_TYPE_MAPPER = {
    INTERVENTIONS.CPAP: "neonatal",
    INTERVENTIONS.ACS: "neonatal",
    INTERVENTIONS.ANTIBIOTICS: "neonatal",
    INTERVENTIONS.PROBIOTICS: "neonatal",
    INTERVENTIONS.AZITHROMYCIN: "maternal",
    INTERVENTIONS.MISOPROSTOL: "maternal",
    INTERVENTIONS.IV_IRON: "maternal",
    INTERVENTIONS.EMOTIVE: "maternal",
}


AZITHROMYCIN_FACILITY_TYPE_DISTRIBUTION = {
    # https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/intrapartum/azithromycin_intervention.html#id12
    "Ethiopia": {
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_HOME: get_norm(0.0, 0.00**2),
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_BEMONC: get_norm(0.0, 0.00**2),
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_CEMONC: get_norm(0.0, 0.00**2),
    },
    "Nigeria": {
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_HOME: get_norm(0.0, 0.00**2),
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_BEMONC: get_norm(0.0, 0.00**2),
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_CEMONC: get_norm(0.0, 0.00**2),
    },
    "Pakistan": {
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_HOME: get_norm(0.0, 0.00**2),
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_BEMONC: get_norm(0.0, 0.00**2),
        NO_AZITHROMYCIN_RISK.P_AZITHROMYCIN_CEMONC: get_uniform_distribution_from_limits(
            0.153, 0.253
        ),
    },
}
# RR of no azithromycin intervention
# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/intrapartum/azithromycin_intervention.html#id13
AZITHROMYCIN_RELATIVE_RISK_DISTRIBUTION = get_lognorm_from_quantiles(1.54, 1.30, 1.82)
# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/intrapartum/misoprostol_intervention.html#id17
MISOPROSTOL_RELATIVE_RISK_DISTRIBUTION = get_lognorm_from_quantiles(0.61, 0.50, 0.74)
# RRs of receiving E-MOTIVE on the PPH severity cascade, for vaginal deliveries
# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/intrapartum/emotive_intervention.html#vivarium-modeling-strategy
EMOTIVE_RR_500ML_GIVEN_300ML_DISTRIBUTION = get_lognorm_from_quantiles(0.846, 0.822, 0.871)
EMOTIVE_RR_1L_GIVEN_500ML_DISTRIBUTION = get_lognorm_from_quantiles(0.741, 0.689, 0.797)

# Probability that a 300 mL+ postpartum hemorrhage case progresses to 500 mL+ (E-MOTIVE trial)
# https://vivarium-research.readthedocs.io/en/latest/models/causes/maternal_disorders/gbd_2021_mncnh/postpartum_hemorrhage.html
PPH_500ML_PER_300ML_DISTRIBUTION = get_norm(
    0.4533, ninety_five_pct_confidence_interval=(0.4461, 0.4605)
)
# YLDs per 300-500 mL PPH case as a fraction of the 500 mL-1 L (s180) value; an
# assumption of the research spec (postpartum_hemorrhage.rst, "YLDs" section)
PPH_300_TO_500ML_YLDS_PER_CASE_FRACTION = 0.5

# Effects of IV iron intervention
IV_IRON_HEMOGLOBIN_EFFECT_SIZE = {
    # see research documentation here:  https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/mncnh_pregnancy/iv_iron_antenatal/iv_iron_mncnh.html#id16
    "Ethiopia": get_norm(20.2, ninety_five_pct_confidence_interval=(18.9, 21.5)),
    "Nigeria": get_norm(20.2, ninety_five_pct_confidence_interval=(18.9, 21.5)),
    "Pakistan": get_norm(26.3, ninety_five_pct_confidence_interval=(25.7, 26.9)),
}

ORAL_IRON_EFFECT_SIZES = {
    IFA_SUPPLEMENTATION.EFFECT_SIZE: {
        # https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/mncnh_pregnancy/oral_iron_antenatal/oral_iron_antenatal.html#id24
        "hemoglobin.exposure": get_norm(
            9.53, ninety_five_pct_confidence_interval=(6.99, 12.06)
        ),
        # https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/mncnh_pregnancy/oral_iron_antenatal/oral_iron_antenatal.html#id26
        "birth_weight.birth_exposure": get_norm(
            57.73, ninety_five_pct_confidence_interval=(7.66, 107.79)
        ),
    },
    MMN_SUPPLEMENTATION.EFFECT_SIZE: {
        # https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/mncnh_pregnancy/oral_iron_antenatal/oral_iron_antenatal.html#id26
        "birth_weight.birth_exposure": get_norm(
            45.16, ninety_five_pct_confidence_interval=(32.31, 58.02)
        )
    },
    # https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/mncnh_pregnancy/oral_iron_antenatal/oral_iron_antenatal.html#id31
    MMN_SUPPLEMENTATION.STILLBIRTH_RR: {
        "stillbirth": get_lognorm_from_quantiles(0.91, 0.86, 0.98)
    },
}


# Postpartum depression constants
# https://vivarium-research.readthedocs.io/en/latest/models/causes/maternal_disorders/gbd_2021_mncnh/postpartum_depression.html#id17
POSTPARTUM_DEPRESSION_INCIDENCE_RISK = get_truncnorm(
    0.12,
    ninety_five_pct_confidence_interval=(0.04, 0.20),
    lower_clip=0.0,
    upper_clip=1.0,
)
# Case duration is in years
# https://vivarium-research.readthedocs.io/en/latest/models/causes/maternal_disorders/gbd_2021_mncnh/postpartum_depression.html#id17
POSTPARTUM_DEPRESSION_CASE_DURATION = get_truncnorm(
    0.65,
    ninety_five_pct_confidence_interval=(0.59, 0.70),
    lower_clip=0.0,
)


class __PostpartumDepressionCaseTypes(NamedTuple):
    NONE: str = "none"
    ASYMPTOMATIC: str = "asymptomatic"
    MILD: str = "mild"
    MODERATE: str = "moderate"
    SEVERE: str = "severe"


POSTPARTUM_DEPRESSION_CASE_TYPES = __PostpartumDepressionCaseTypes()


class __HemorrhageSeverity(NamedTuple):
    # Postpartum blood loss categories. MODERATE and SEVERE correspond to GBD
    # sequelae s180 (500 mL-1 L) and s181 (1 L+); only SEVERE cases can die.
    # MILD (300-500 mL) has no GBD sequela; its YLDs per case are a fraction of
    # the MODERATE value (PPH_300_TO_500ML_YLDS_PER_CASE_FRACTION).
    NONE: str = "none"  # < 300 mL
    MILD: str = "300_to_500ml"
    MODERATE: str = "500ml_to_1l"
    SEVERE: str = "1l_plus"


HEMORRHAGE_SEVERITY = __HemorrhageSeverity()
# Severities of PPH cases (300 mL+), and of the GBD-defined 500 mL+ cases
HEMORRHAGE_CASE_SEVERITIES = (
    HEMORRHAGE_SEVERITY.MILD,
    HEMORRHAGE_SEVERITY.MODERATE,
    HEMORRHAGE_SEVERITY.SEVERE,
)
HEMORRHAGE_SEVERITIES_500ML_PLUS = (HEMORRHAGE_SEVERITY.MODERATE, HEMORRHAGE_SEVERITY.SEVERE)


class __HDPSeverity(NamedTuple):
    # Most severe level a hypertensive disorder of pregnancy case reaches.
    # PRE_ECLAMPSIA is pre-eclampsia that never became severe.
    NONE: str = "none"
    GESTATIONAL_HYPERTENSION: str = "gestational_hypertension"
    PRE_ECLAMPSIA: str = "pre_eclampsia"
    SEVERE_PRE_ECLAMPSIA: str = "severe_pre_eclampsia"
    ECLAMPSIA: str = "eclampsia"


HDP_SEVERITY = __HDPSeverity()
# Severities of HDP cases, least to most severe
HDP_CASE_SEVERITIES = (
    HDP_SEVERITY.GESTATIONAL_HYPERTENSION,
    HDP_SEVERITY.PRE_ECLAMPSIA,
    HDP_SEVERITY.SEVERE_PRE_ECLAMPSIA,
    HDP_SEVERITY.ECLAMPSIA,
)

# Dummy values from research PR #1989; to be replaced with real severity splits.
HDP_PROBABILITY_PRE_ECLAMPSIA_GIVEN_GESTATIONAL_HYPERTENSION = 0.5
HDP_PROBABILITY_SEVERE_GIVEN_PRE_ECLAMPSIA = 0.5
HDP_PROBABILITY_ECLAMPSIA_GIVEN_SEVERE_PRE_ECLAMPSIA = 0.5


# https://vivarium-research.readthedocs.io/en/latest/models/causes/maternal_disorders/gbd_2021_mncnh/postpartum_depression.html#id18
POSTPARTUM_DEPRESSION_CASE_SEVERITY_PROBABILITIES = {
    POSTPARTUM_DEPRESSION_CASE_TYPES.ASYMPTOMATIC: 0.14,
    POSTPARTUM_DEPRESSION_CASE_TYPES.MILD: 0.59,
    POSTPARTUM_DEPRESSION_CASE_TYPES.MODERATE: 0.17,
    POSTPARTUM_DEPRESSION_CASE_TYPES.SEVERE: 0.10,
}
# https://vivarium-research.readthedocs.io/en/latest/models/causes/maternal_disorders/gbd_2021_mncnh/postpartum_depression.html#id18
POSTPARTUM_DEPRESSION_CASE_SEVERITY_DISABILITY_WEIGHTS = {
    POSTPARTUM_DEPRESSION_CASE_TYPES.ASYMPTOMATIC: get_truncnorm(
        0.0,
        0.00**2,
        lower_clip=0,
        upper_clip=1,
    ),
    POSTPARTUM_DEPRESSION_CASE_TYPES.MILD: get_truncnorm(
        0.145,
        ninety_five_pct_confidence_interval=(0.099, 0.209),
        lower_clip=0,
        upper_clip=1,
    ),
    POSTPARTUM_DEPRESSION_CASE_TYPES.MODERATE: get_truncnorm(
        0.396,
        ninety_five_pct_confidence_interval=(0.267, 0.531),
        lower_clip=0,
        upper_clip=1,
    ),
    POSTPARTUM_DEPRESSION_CASE_TYPES.SEVERE: get_truncnorm(
        0.658,
        ninety_five_pct_confidence_interval=(0.477, 0.807),
        lower_clip=0,
        upper_clip=1,
    ),
}


# Hemoglobin constants
HEMOGLOBIN_DISTRIBUTION = "ensemble"
X_VALUES = {"min": 40, "max": 150}
HEMOGLOBIN_ENSEMBLE_DISTRIBUTION_WEIGHTS = {
    "parameter": [
        "gamma",
        "mgumbel",
        "betasr",
        "exp",
        "gumbel",
        "invgamma",
        "invweibull",
        "llogis",
        "lnorm",
        "mgamma",
        "norm",
        "weibull",
    ],
    "value": [0.4, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
}
# https://vivarium-research.readthedocs.io/en/latest/models/intervention_models/mncnh_pregnancy/anemia_screening.html#hemoglobin-screening-accuracy-instructions
HEMOGLOBIN_TEST_SENSITIVITY = 0.85  # low hemoglobin that tests low
HEMOGLOBIN_TEST_SPECIFICITY = 0.8  # adequate hemoglobin that tests adequate
LOW_HEMOGLOBIN_THRESHOLD = 100

ANEMIA_THRESHOLDS = [70, 100, 110]  # g/L, ascending: severe < moderate < mild
ANEMIA_THRESHOLDS_NON_PREGNANCY = [80, 110, 120]  # g/L, ascending: severe < moderate < mild

RESIDUAL_MATERNAL_DISORDER_CAUSE_NAMES = [
    "gestational_diabetes",  # 1118
    "peripartum_cardiomyopathy",  # 1119
    "other_direct_maternal_disorders_internal",  # 379
    "indirect_maternal_deaths",  # 375
    "late_maternal_deaths",  # 376
    "maternal_deaths_aggravated_by_hiv_aids",  # 741
]
