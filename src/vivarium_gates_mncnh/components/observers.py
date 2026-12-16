from abc import ABC, abstractmethod
from functools import partial
from typing import Any, Callable

import numpy as np
import pandas as pd
from vivarium.config_tree import ConfigTree
from vivarium.engine.framework.engine import Builder
from vivarium.engine.framework.event import Event
from vivarium.engine.framework.population import SimulantData
from vivarium.public_health.results import COLUMNS, PublicHealthObserver
from vivarium.public_health.results import ResultsStratifier as ResultsStratifier_

from vivarium_gates_mncnh.constants.data_keys import (
    IFA_SUPPLEMENTATION,
    MATERNAL_HEMORRHAGE,
    MMN_SUPPLEMENTATION,
    POSTPARTUM_DEPRESSION,
)
from vivarium_gates_mncnh.constants.data_values import (
    ACS_ELIGIBLE_GESTATIONAL_AGE_RANGE,
    ANC_ATTENDANCE_TYPES,
    ANEMIA_MEASUREMENT_EVENTS,
    ANEMIA_THRESHOLDS,
    ANEMIA_THRESHOLDS_NON_PREGNANCY,
    CAUSES_OF_NEONATAL_MORTALITY,
    COLUMNS,
    DAYS_PER_WEEK,
    DAYS_PER_YEAR,
    DELIVERY_FACILITY_TYPES,
    EARLY_POSTPARTUM_END_DAYS,
    HDP_CASE_SEVERITIES,
    HDP_SEVERITY,
    HEMORRHAGE_CASE_SEVERITIES,
    HEMORRHAGE_CAUSES,
    HEMORRHAGE_SEVERITY,
    INTERVENTIONS,
    LATE_POSTPARTUM_END_DAYS,
    LOW_HEMOGLOBIN_THRESHOLD,
    MATERNAL_DISORDERS,
    NEONATAL_CAUSES,
    PIPELINES,
    PREGNANCY_OUTCOMES,
    SIMULATION_EVENT_NAMES,
    TIME_OF_FIRST_ANC_VISIT_PLACEHOLDER,
    TIME_OF_LATER_ANC_VISIT_PLACEHOLDER,
    ULTRASOUND_TYPES,
)
from vivarium_gates_mncnh.constants.metadata import (
    ARTIFACT_INDEX_COLUMNS,
    PRETERM_AGE_CUTOFF,
)
from vivarium_gates_mncnh.utilities import (
    get_child_age_bins,
    load_per_birth_denominator,
)


def get_anemia_status_from_hemoglobin(
    hemoglobin: pd.Series, thresholds: list[float] | None = None
) -> pd.Series:
    """Determine anemia status from hemoglobin values using severity thresholds.

    Bins hemoglobin values into anemia severity categories using ``pd.cut``
    with left-closed intervals (``right=False``). Values at or above the highest
    threshold are classified as "not_anemic".

    Parameters
    ----------
    hemoglobin
        Hemoglobin concentration values in g/L.
    thresholds
        Ascending list of three threshold values (g/L) defining the boundaries
        between severe, moderate, and mild anemia. If None, uses the default
        pregnancy-specific thresholds.

    Returns
    -------
    pd.Series
        Anemia status for each simulant, one of "severe", "moderate", "mild",
        or "not_anemic".
    """
    if thresholds is None:
        thresholds = ANEMIA_THRESHOLDS
    anemia_status = (
        pd.cut(
            hemoglobin,
            bins=[-np.inf] + thresholds,
            labels=["severe", "moderate", "mild"],
            right=False,
        )
        .astype("object")
        .fillna("not_anemic")
    )
    return anemia_status


class ResultsStratifier(ResultsStratifier_):
    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()
        self.age_bins = self.get_age_bins(builder)
        self.child_age_bins = get_child_age_bins(builder)
        self.delivery_facility_types = [
            DELIVERY_FACILITY_TYPES.HOME,
            DELIVERY_FACILITY_TYPES.BEmONC,
            DELIVERY_FACILITY_TYPES.CEmONC,
            DELIVERY_FACILITY_TYPES.NONE,
        ]
        self._sim_step_name = builder.time.simulation_event_name()
        self.register_stratifications(builder)

    def register_stratifications(self, builder: Builder) -> None:
        builder.results.register_stratification(
            "age_group",
            self.age_bins["age_group_name"].to_list(),
            mapper=self.map_age_groups,
            is_vectorized=True,
            requires_attributes=["age"],
        )

        builder.results.register_stratification(
            "pregnancy_outcome",
            list(
                [
                    PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME,
                    PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME,
                    PREGNANCY_OUTCOMES.PARTIAL_TERM_OUTCOME,
                    PREGNANCY_OUTCOMES.FULL_TERM_OUTCOME,
                ]
            ),
            requires_attributes=[COLUMNS.PREGNANCY_OUTCOME],
        )

        builder.results.register_stratification(
            "sex", ["Female", "Male"], requires_attributes=["sex"]
        )
        builder.results.register_stratification(
            "child_sex",
            ["Female", "Male", "invalid"],
            ["invalid"],
            requires_attributes=[COLUMNS.SEX_OF_CHILD],
        )
        builder.results.register_stratification(
            "child_age_group",
            self.child_age_bins["age_group_name"].to_list(),
            excluded_categories=["stillbirth"],
            mapper=self.map_child_age_groups,
            is_vectorized=True,
            requires_attributes=[COLUMNS.CHILD_AGE],
        )
        builder.results.register_stratification(
            "delivery_facility_type",
            self.delivery_facility_types,
            is_vectorized=True,
            requires_attributes=[COLUMNS.DELIVERY_FACILITY_TYPE],
        )
        builder.results.register_stratification(
            "anc_coverage",
            [
                ANC_ATTENDANCE_TYPES.NONE,
                ANC_ATTENDANCE_TYPES.LATER_PREGNANCY_ONLY,
                ANC_ATTENDANCE_TYPES.FIRST_TRIMESTER_ONLY,
                ANC_ATTENDANCE_TYPES.FIRST_TRIMESTER_AND_LATER_PREGNANCY,
            ],
            is_vectorized=True,
            requires_attributes=[COLUMNS.ANC_ATTENDANCE],
        )
        builder.results.register_stratification(
            "ultrasound_type",
            [
                ULTRASOUND_TYPES.STANDARD,
                ULTRASOUND_TYPES.AI_ASSISTED,
                ULTRASOUND_TYPES.NO_ULTRASOUND,
            ],
            is_vectorized=True,
            requires_attributes=[COLUMNS.ULTRASOUND_TYPE],
        )
        builder.results.register_stratification(
            "cpap_availability",
            [True, False],
            requires_attributes=[COLUMNS.CPAP_AVAILABLE],
        )
        builder.results.register_stratification(
            "antibiotics_availability",
            [True, False],
            requires_attributes=[COLUMNS.ANTIBIOTICS_AVAILABLE],
        )
        builder.results.register_stratification(
            "probiotics_availability",
            [True, False],
            requires_attributes=[COLUMNS.PROBIOTICS_AVAILABLE],
        )
        builder.results.register_stratification(
            "believed_preterm",
            [True, False],
            mapper=self.map_believed_preterm,
            is_vectorized=True,
            requires_attributes=[COLUMNS.STATED_GESTATIONAL_AGE],
        )
        builder.results.register_stratification(
            "preterm_birth",
            [True, False],
            mapper=self.map_preterm_birth,
            is_vectorized=True,
            requires_attributes=[COLUMNS.GESTATIONAL_AGE_EXPOSURE],
        )
        builder.results.register_stratification(
            "acs_eligibility",
            [True, False],
            mapper=self.map_acs_eligibility,
            is_vectorized=True,
            requires_attributes=[COLUMNS.STATED_GESTATIONAL_AGE],
        )
        builder.results.register_stratification(
            "acs_availability",
            [True, False],
            requires_attributes=[COLUMNS.ACS_AVAILABLE],
        )
        builder.results.register_stratification(
            "azithromycin_availability",
            [True, False],
            requires_attributes=[COLUMNS.AZITHROMYCIN_AVAILABLE],
        )
        builder.results.register_stratification(
            "misoprostol_availability",
            [True, False],
            requires_attributes=[COLUMNS.MISOPROSTOL_AVAILABLE],
        )
        builder.results.register_stratification(
            "oral_iron_coverage",
            ["ifa", "mms", "none"],
            mapper=self.map_oral_iron_coverage,
            is_vectorized=True,
            requires_attributes=[
                PIPELINES.IFA_SUPPLEMENTATION,
                PIPELINES.MMN_SUPPLEMENTATION,
            ],
        )
        builder.results.register_stratification(
            "iv_iron_coverage",
            ["covered", "uncovered"],
            is_vectorized=True,
            requires_attributes=[COLUMNS.IV_IRON_INTERVENTION],
        )
        builder.results.register_stratification(
            "hemoglobin_screening_coverage",
            [True, False],
            is_vectorized=True,
            requires_attributes=[COLUMNS.HEMOGLOBIN_SCREENING_COVERAGE],
        )
        builder.results.register_stratification(
            "ferritin_screening_coverage",
            [True, False],
            is_vectorized=True,
            requires_attributes=[COLUMNS.FERRITIN_SCREENING_COVERAGE],
        )
        builder.results.register_stratification(
            "true_hemoglobin_exposure",
            ["low", "adequate"],
            mapper=self.map_true_hemoglobin,
            is_vectorized=True,
            requires_attributes=[COLUMNS.FIRST_TRIMESTER_HEMOGLOBIN_EXPOSURE],
        )
        builder.results.register_stratification(
            "tested_hemoglobin_exposure",
            ["low", "adequate", "not_tested"],
            is_vectorized=True,
            requires_attributes=[COLUMNS.TESTED_HEMOGLOBIN],
        )
        builder.results.register_stratification(
            "ferritin_status",
            ["low", "adequate", "not_tested"],
            is_vectorized=True,
            requires_attributes=[COLUMNS.TESTED_FERRITIN],
        )
        builder.results.register_stratification(
            "anemia_status",
            ["severe", "moderate", "mild", "not_anemic"],
            mapper=self.map_anemia_status,
            is_vectorized=True,
            requires_attributes=[PIPELINES.HEMOGLOBIN_EXPOSURE],
        )
        builder.results.register_stratification(
            "timestep",
            ANEMIA_MEASUREMENT_EVENTS,
            mapper=self.map_timestep,
            is_vectorized=True,
            requires_attributes=[COLUMNS.PREGNANCY_OUTCOME],
        )

    def map_child_age_groups(self, pop: pd.DataFrame) -> pd.Series:
        # Overwriting to use child_age_bins
        bins = self.child_age_bins["child_age_start"].to_list() + [
            self.child_age_bins["child_age_end"].iloc[-1]
        ]
        labels = self.child_age_bins["age_group_name"].to_list()
        age_group = pd.cut(pop.squeeze(axis=1), bins, labels=labels).rename("child_age_group")

        return age_group

    def map_preterm_birth(self, pop: pd.DataFrame) -> pd.Series:
        # Overwriting to use child_age_bins
        gestational_age = pop.squeeze(axis=1)
        preterm_births = gestational_age < PRETERM_AGE_CUTOFF
        return preterm_births.rename("preterm_birth")

    def map_believed_preterm(self, pop: pd.DataFrame) -> pd.Series:
        preterm_births = pop[COLUMNS.STATED_GESTATIONAL_AGE] < PRETERM_AGE_CUTOFF
        return preterm_births.rename("believed_preterm")

    def map_acs_eligibility(self, pop: pd.DataFrame) -> pd.Series:
        is_eligible = pop[COLUMNS.STATED_GESTATIONAL_AGE].between(
            *ACS_ELIGIBLE_GESTATIONAL_AGE_RANGE
        )
        return is_eligible.rename("acs_eligibility")

    def map_true_hemoglobin(self, pop: pd.DataFrame) -> pd.Series:
        exposure = pop[COLUMNS.FIRST_TRIMESTER_HEMOGLOBIN_EXPOSURE]
        return pd.Series(
            np.where(exposure < LOW_HEMOGLOBIN_THRESHOLD, "low", "adequate"),
            index=exposure.index,
        )

    def map_oral_iron_coverage(self, pop: pd.DataFrame) -> pd.Series:
        mapped = pop.replace({"cat1": "uncovered", "cat2": "covered"})

        # Create coverage masks
        ifa_covered_mms_uncovered = (mapped[PIPELINES.IFA_SUPPLEMENTATION] == "covered") & (
            mapped[PIPELINES.MMN_SUPPLEMENTATION] == "uncovered"
        )
        mms_covered_ifa_covered = (mapped[PIPELINES.IFA_SUPPLEMENTATION] == "covered") & (
            mapped[PIPELINES.MMN_SUPPLEMENTATION] == "covered"
        )

        # Create the series with the mapping
        oral_iron_coverage = pd.Series("none", index=mapped.index)
        oral_iron_coverage[ifa_covered_mms_uncovered] = "ifa"
        oral_iron_coverage[mms_covered_ifa_covered] = "mms"

        return oral_iron_coverage

    def map_anemia_status(self, pop: pd.DataFrame) -> pd.Series:
        """Map hemoglobin values to anemia status categories.

        Use non-pregnancy thresholds during the late postpartum (6w-9m) step
        to match the thresholds used in disability weight calculations.
        """
        if self._sim_step_name() == SIMULATION_EVENT_NAMES.LATE_POSTPARTUM:
            thresholds = ANEMIA_THRESHOLDS_NON_PREGNANCY
        else:
            thresholds = None
        return get_anemia_status_from_hemoglobin(
            pop[PIPELINES.HEMOGLOBIN_EXPOSURE], thresholds
        )

    def map_timestep(self, pop: pd.DataFrame) -> pd.Series:
        return pd.Series(self._sim_step_name(), index=pop.index)


class PAFResultsStratifier(ResultsStratifier_):
    def setup(self, builder: Builder) -> None:
        self.child_age_bins = get_child_age_bins(builder)
        self.register_stratifications(builder)

    def register_stratifications(self, builder: Builder) -> None:
        builder.results.register_stratification(
            "child_sex",
            ["Female", "Male", "invalid"],
            ["invalid"],
            requires_attributes=[COLUMNS.SEX_OF_CHILD],
        )
        builder.results.register_stratification(
            "child_age_group",
            self.child_age_bins["age_group_name"].to_list(),
            excluded_categories=["stillbirth"],
            mapper=self.map_child_age_groups,
            is_vectorized=True,
            requires_attributes=[COLUMNS.CHILD_AGE],
        )

    def map_child_age_groups(self, pop: pd.DataFrame) -> pd.Series:
        # Overwriting to use child_age_bins
        bins = self.child_age_bins["child_age_start"].to_list() + [
            self.child_age_bins["child_age_end"].iloc[-1]
        ]
        labels = self.child_age_bins["age_group_name"].to_list()
        age_group = pd.cut(pop.squeeze(axis=1), bins, labels=labels).rename("child_age_group")

        return age_group


class BirthObserver(PublicHealthObserver):
    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()

    def get_configuration(self, builder: Builder) -> dict[str, Any]:
        return builder.configuration["stratification"][self.get_configuration_name()]

    def register_observations(self, builder: Builder) -> None:
        self.register_adding_observation(
            builder=builder,
            name="births",
            additional_stratifications=self.configuration.include,
            excluded_stratifications=self.configuration.exclude,
            to_observe=self.to_observe,
        )

    def to_observe(self, event: Event) -> bool:
        return self._sim_step_name() == SIMULATION_EVENT_NAMES.LATE_NEONATAL_MORTALITY


class ANCHemoglobinObserver(PublicHealthObserver):
    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()

    def get_configuration(self, builder: Builder) -> dict[str, Any]:
        return builder.configuration["stratification"][self.get_configuration_name()]

    def register_observations(self, builder: Builder) -> None:
        self.register_adding_observation(
            builder=builder,
            name="anc_hemoglobin",
            additional_stratifications=self.configuration.include,
            excluded_stratifications=self.configuration.exclude,
            to_observe=self.to_observe,
        )

    def to_observe(self, event: Event) -> bool:
        return self._sim_step_name() == SIMULATION_EVENT_NAMES.LATE_NEONATAL_MORTALITY


class ANCOtherObserver(PublicHealthObserver):
    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()

    def get_configuration(self, builder: Builder) -> dict[str, Any]:
        return builder.configuration["stratification"][self.get_configuration_name()]

    def register_observations(self, builder: Builder) -> None:
        self.register_adding_observation(
            builder=builder,
            name="anc_other",
            additional_stratifications=self.configuration.include,
            excluded_stratifications=self.configuration.exclude,
            to_observe=self.to_observe,
        )

    def to_observe(self, event: Event) -> bool:
        return self._sim_step_name() == SIMULATION_EVENT_NAMES.LATE_NEONATAL_MORTALITY


class BurdenObserver(PublicHealthObserver):
    def __init__(
        self,
        burden_disorders: list[str],
        alive_column: str,
        ylls_column: str,
        cause_of_death_column: str,
        excluded_causes: list[str] = [],
    ):
        super().__init__()
        self.burden_disorders = burden_disorders
        self.alive_column = alive_column
        self.ylls_column = ylls_column
        self.cause_of_death_column = cause_of_death_column
        self.excluded_causes = excluded_causes

    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()

    def get_configuration(self, builder: Builder) -> dict[str, Any]:
        return builder.configuration["stratification"][self.get_configuration_name()]

    def register_observations(self, builder: Builder) -> None:
        dead_pop_filter = f"{self.alive_column} == False"
        builder.results.register_stratification(
            name=f"{self.name}_cause_of_death",
            categories=self.burden_disorders + ["not_dead"],
            excluded_categories=["not_dead"] + self.excluded_causes,
            requires_attributes=[self.cause_of_death_column],
        )

        self.register_adding_observation(
            builder=builder,
            name=f"{self.name}_disorder_deaths",
            pop_filter=dead_pop_filter,
            requires_attributes=[self.alive_column],
            additional_stratifications=self.configuration.include
            + [f"{self.name}_cause_of_death"],
            excluded_stratifications=self.configuration.exclude + self.excluded_causes,
            to_observe=self.to_observe,
        )
        self.register_adding_observation(
            builder=builder,
            name=f"{self.name}_disorder_ylls",
            pop_filter=dead_pop_filter,
            requires_attributes=[self.alive_column, self.ylls_column],
            additional_stratifications=self.configuration.include
            + [f"{self.name}_cause_of_death"],
            excluded_stratifications=self.configuration.exclude + self.excluded_causes,
            to_observe=self.to_observe,
            aggregator=self.calculate_ylls,
        )

    @abstractmethod
    def to_observe(self, event: Event) -> bool:
        pass

    def calculate_ylls(self, data: pd.DataFrame) -> float:
        return data[self.ylls_column].sum()


class MaternalDisordersBurdenObserver(BurdenObserver):
    # HDP YLDs are not modeled yet, so HDP has no YLD data or output.
    CAUSES_WITHOUT_YLDS = {COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS}
    # Causes that also get their own deaths and YLLs, stratified by severity. These
    # are a subset of the shared disorder deaths and YLLs.
    CAUSES_WITH_SEVERITY_BURDEN = {COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS}

    @property
    def configuration_defaults(self) -> dict[str, Any]:
        non_hemorrhage_sources = {
            f"{cause}_ylds": partial(self.load_ylds_per_case, cause=cause)
            for cause in self.burden_disorders
            if cause not in HEMORRHAGE_CAUSES and cause not in self.CAUSES_WITHOUT_YLDS
        }
        hemorrhage_sources = {
            "hemorrhage_ylds_300_to_500ml": MATERNAL_HEMORRHAGE.YLDS_PER_CASE_300_TO_500ML,
            "hemorrhage_ylds_moderate": MATERNAL_HEMORRHAGE.YLDS_PER_CASE_MODERATE,
            "hemorrhage_ylds_severe": MATERNAL_HEMORRHAGE.YLDS_PER_CASE_SEVERE,
        }
        return {
            "stratification": {
                self.get_configuration_name(): {
                    "exclude": [],
                    "include": [],
                    "data_sources": {**non_hemorrhage_sources, **hemorrhage_sources},
                },
            },
        }

    def __init__(self):
        super().__init__(
            burden_disorders=MATERNAL_DISORDERS,
            alive_column=COLUMNS.MOTHER_ALIVE,
            ylls_column=COLUMNS.MOTHER_YEARS_OF_LIFE_LOST,
            cause_of_death_column=COLUMNS.MOTHER_CAUSE_OF_DEATH,
        )

    def setup(self, builder: Builder) -> None:
        super().setup(builder)
        self.yld_lookup_tables = {
            cause: self.build_lookup_table(builder, f"{cause}_ylds")
            for cause in self.burden_disorders
            if cause not in HEMORRHAGE_CAUSES and cause not in self.CAUSES_WITHOUT_YLDS
        }
        # Per-case YLD lookup tables for each PPH blood-loss severity category.
        self.hemorrhage_yld_lookup_tables = {
            HEMORRHAGE_SEVERITY.MILD: self.build_lookup_table(
                builder, "hemorrhage_ylds_300_to_500ml"
            ),
            HEMORRHAGE_SEVERITY.MODERATE: self.build_lookup_table(
                builder, "hemorrhage_ylds_moderate"
            ),
            HEMORRHAGE_SEVERITY.SEVERE: self.build_lookup_table(
                builder, "hemorrhage_ylds_severe"
            ),
        }

    def register_observations(self, builder: Builder) -> None:
        super().register_observations(builder)
        # Blood-loss severity stratification, applied only to the hemorrhage
        # counts and YLDs observations. "none" (<300 mL) never passes the
        # `postpartum_hemorrhage == True` filter, but is declared and excluded
        # so that every value of the column maps to a known category.
        builder.results.register_stratification(
            name=COLUMNS.POSTPARTUM_HEMORRHAGE_SEVERITY,
            categories=[*HEMORRHAGE_CASE_SEVERITIES, HEMORRHAGE_SEVERITY.NONE],
            excluded_categories=[HEMORRHAGE_SEVERITY.NONE],
            requires_attributes=[COLUMNS.POSTPARTUM_HEMORRHAGE_SEVERITY],
        )
        # HDP severity stratification, applied only to the HDP outputs. "none"
        # is declared and excluded so every column value maps to a category.
        builder.results.register_stratification(
            name=COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS_SEVERITY,
            categories=[*HDP_CASE_SEVERITIES, HDP_SEVERITY.NONE],
            excluded_categories=[HDP_SEVERITY.NONE],
            requires_attributes=[COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS_SEVERITY],
        )
        for cause in self.burden_disorders:
            additional_stratifications = list(self.configuration.include)
            if cause in HEMORRHAGE_CAUSES:
                additional_stratifications.append(COLUMNS.POSTPARTUM_HEMORRHAGE_SEVERITY)
            if cause == COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS:
                additional_stratifications.append(
                    COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS_SEVERITY
                )
            self.register_adding_observation(
                builder=builder,
                name=f"{cause}_counts",
                pop_filter=f"{cause} == True",
                requires_attributes=[cause],
                additional_stratifications=additional_stratifications,
                excluded_stratifications=self.configuration.exclude,
                to_observe=self.to_observe,
            )
            if cause not in self.CAUSES_WITHOUT_YLDS:
                self.register_adding_observation(
                    builder=builder,
                    name=f"{cause}_ylds",
                    pop_filter=f"{cause} == True",
                    requires_attributes=[cause],
                    additional_stratifications=additional_stratifications,
                    excluded_stratifications=self.configuration.exclude,
                    to_observe=self.to_observe,
                    aggregator=partial(self.calculate_ylds, cause=cause),
                )
            if cause in self.CAUSES_WITH_SEVERITY_BURDEN:
                death_filter = (
                    f"{self.alive_column} == False"
                    f" & {self.cause_of_death_column} == '{cause}'"
                )
                self.register_adding_observation(
                    builder=builder,
                    name=f"{cause}_deaths",
                    pop_filter=death_filter,
                    requires_attributes=[self.alive_column, self.cause_of_death_column],
                    additional_stratifications=additional_stratifications,
                    excluded_stratifications=self.configuration.exclude
                    + self.excluded_causes,
                    to_observe=self.to_observe,
                )
                self.register_adding_observation(
                    builder=builder,
                    name=f"{cause}_ylls",
                    pop_filter=death_filter,
                    requires_attributes=[
                        self.alive_column,
                        self.cause_of_death_column,
                        self.ylls_column,
                    ],
                    additional_stratifications=additional_stratifications,
                    excluded_stratifications=self.configuration.exclude
                    + self.excluded_causes,
                    to_observe=self.to_observe,
                    aggregator=self.calculate_ylls,
                )

    def to_observe(self, event: Event) -> bool:
        return self._sim_step_name() == SIMULATION_EVENT_NAMES.MORTALITY

    def calculate_ylds(self, data: pd.DataFrame, cause: str) -> float:
        if cause in HEMORRHAGE_CAUSES:
            severity = self.population_view.get(
                data.index, COLUMNS.POSTPARTUM_HEMORRHAGE_SEVERITY
            )
            unmapped = set(severity.unique()) - set(self.hemorrhage_yld_lookup_tables)
            if unmapped:
                raise ValueError(
                    f"No YLDs per case defined for {cause} severities {unmapped}."
                )
            ylds = 0.0
            for severity_level, lookup_table in self.hemorrhage_yld_lookup_tables.items():
                idx = severity.index[severity == severity_level]
                if not idx.empty:
                    ylds += lookup_table(idx).sum()
        else:
            yld_per_case = self.yld_lookup_tables[cause](data.index)
            ylds = yld_per_case.sum()
        return ylds

    ##################
    # Helper methods #
    ##################

    def load_ylds_per_case(self, builder: Builder, cause: str) -> pd.DataFrame:
        yld_rate = builder.data.load(f"cause.{cause}.yld_rate").set_index(
            ARTIFACT_INDEX_COLUMNS
        )
        if cause == COLUMNS.RESIDUAL_MATERNAL_DISORDERS:
            incidence_rate = load_per_birth_denominator(builder)
        else:
            incidence_rate = builder.data.load(f"cause.{cause}.incidence_rate").set_index(
                ARTIFACT_INDEX_COLUMNS
            )
        ylds = (yld_rate / incidence_rate).fillna(0).reset_index()

        return ylds


class NeonatalBurdenObserver(BurdenObserver):
    """Observer to capture death counts and ylls for neonatal sub causes."""

    def __init__(self):
        super().__init__(
            burden_disorders=CAUSES_OF_NEONATAL_MORTALITY
            + ["other_causes"]
            + [
                PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME,
                PREGNANCY_OUTCOMES.PARTIAL_TERM_OUTCOME,
            ],
            alive_column=COLUMNS.CHILD_ALIVE,
            ylls_column=COLUMNS.CHILD_YEARS_OF_LIFE_LOST,
            cause_of_death_column=COLUMNS.CHILD_CAUSE_OF_DEATH,
            excluded_causes=[
                PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME,
                PREGNANCY_OUTCOMES.PARTIAL_TERM_OUTCOME,
            ],
        )

    def register_observations(self, builder: Builder) -> None:
        super().register_observations(builder)
        for cause in set(self.burden_disorders) - set(self.excluded_causes):
            self.register_adding_observation(
                builder=builder,
                name=f"{cause}_death_counts",
                pop_filter=f"{self.cause_of_death_column} == '{cause}'",
                requires_attributes=[self.cause_of_death_column],
                additional_stratifications=self.configuration.include,
                excluded_stratifications=self.configuration.exclude,
                to_observe=self.to_observe,
            )

    def to_observe(self, event: Event) -> bool:
        # Need to make single observeration of deaths after all time steps where neonates die.
        return self._sim_step_name() == SIMULATION_EVENT_NAMES.LATE_NEONATAL_MORTALITY


class AnemiaYLDsObserver(PublicHealthObserver):
    @property
    def configuration_defaults(self) -> dict[str, Any]:
        return {
            "stratification": {
                self.get_configuration_name(): {
                    "exclude": [],
                    "include": [
                        "age_group",
                        "anemia_status",
                        "pregnancy_outcome",
                        "timestep",
                    ],
                },
            },
        }

    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()
        self.hemoglobin_name = PIPELINES.HEMOGLOBIN_EXPOSURE
        self.gestational_age_name = COLUMNS.GESTATIONAL_AGE_EXPOSURE
        # The "timestep" stratification this observer's `include` list asks for is
        # registered by ResultsStratifier, which is always in the model spec.

    def register_observations(self, builder: Builder) -> None:
        shared_kwargs = dict(
            builder=builder,
            when="time_step__prepare",
            pop_filter="is_alive == True",
            requires_attributes=[
                COLUMNS.TIME_OF_FIRST_ANC_VISIT,
                COLUMNS.TIME_OF_LATER_ANC_VISIT,
                COLUMNS.ANC_ATTENDANCE,
                PIPELINES.HEMOGLOBIN_EXPOSURE,
                COLUMNS.GESTATIONAL_AGE_EXPOSURE,
            ],
            additional_stratifications=self.configuration.include,
            excluded_stratifications=self.configuration.exclude,
            to_observe=self.to_observe,
        )
        self.register_adding_observation(
            **shared_kwargs,
            name="anemia_ylds",
            aggregator=self.calculate_anemia_ylds,
        )
        self.register_adding_observation(
            **shared_kwargs,
            name="anemia_person_time",
            aggregator=self.calculate_anemia_person_time,
        )

    def to_observe(self, event: Event) -> bool:
        return self._sim_step_name() in ANEMIA_MEASUREMENT_EVENTS

    def calculate_anemia_ylds(self, data: pd.DataFrame) -> float:
        """Calculate YLDs for anemia based on the current simulation event.

        For simulants who do not attend a visit, we use a stand-in value for
        the timing of their visit to simplify calculations. The stand-in values
        are 6 weeks for the first trimester visit and 12 weeks for the later pregnancy visit.

        Gestational age is used as a proxy for pregnancy duration during the
        later pregnancy intervention event because pregnancy duration has not been
        defined for live births and stillbirths by that point. This gestational
        age exposure will be modified by any iron interventions received at a
        first trimester ANC visit.

        For the 6w-9m postpartum period, non-pregnancy-specific anemia
        thresholds are used to determine disability weights.
        """
        # Use non-pregnancy thresholds for the late postpartum (6w-9m) period.
        # The same disability weights are used regardless of threshold set - only the
        # anemia status categorization changes between pregnancy and non-pregnancy periods.
        if self._sim_step_name() == SIMULATION_EVENT_NAMES.LATE_POSTPARTUM:
            thresholds = ANEMIA_THRESHOLDS_NON_PREGNANCY
        else:
            thresholds = ANEMIA_THRESHOLDS
        anemia_status = get_anemia_status_from_hemoglobin(
            self.population_view.get(data.index, self.hemoglobin_name), thresholds
        )
        dw = self.get_disability_weight_from_anemia_status(anemia_status)
        duration_years = self._get_duration_years(data)
        ylds = dw * duration_years
        return ylds.sum()

    def calculate_anemia_person_time(self, data: pd.DataFrame) -> float:
        """Calculate person time for anemia based on the current simulation event.

        Uses the same duration calculations as calculate_anemia_ylds to produce
        person time (in years) for each interval.
        """
        return self._get_duration_years(data).sum()

    ##################
    # Helper methods #
    ##################

    def _get_duration_years(self, data: pd.DataFrame) -> pd.Series | float:
        """Get the duration in years for the current simulation event."""
        duration_calculators = {
            SIMULATION_EVENT_NAMES.FIRST_TRIMESTER_ANC: self._get_first_anc_interval,
            SIMULATION_EVENT_NAMES.LATER_PREGNANCY_VISIT_TIMING: self._get_later_anc_interval,
            SIMULATION_EVENT_NAMES.ULTRASOUND: self._get_later_anc_to_delivery_interval,
            SIMULATION_EVENT_NAMES.EARLY_POSTPARTUM: lambda df: pd.Series(
                EARLY_POSTPARTUM_END_DAYS / DAYS_PER_YEAR, index=df.index
            ),
            SIMULATION_EVENT_NAMES.LATE_POSTPARTUM: lambda df: pd.Series(
                (LATE_POSTPARTUM_END_DAYS - EARLY_POSTPARTUM_END_DAYS) / DAYS_PER_YEAR,
                index=df.index,
            ),
        }
        return duration_calculators[self._sim_step_name()](data)

    # duration calculations

    def _get_first_anc_interval(self, data: pd.DataFrame) -> pd.Series:
        # time from start of sim to first visit
        duration_years = data[COLUMNS.TIME_OF_FIRST_ANC_VISIT] / pd.Timedelta(
            days=DAYS_PER_YEAR
        )
        duration_years = duration_years.fillna(TIME_OF_FIRST_ANC_VISIT_PLACEHOLDER)
        return duration_years

    def _get_later_anc_interval(self, data: pd.DataFrame) -> pd.Series:
        # time from first visit to later visit
        later_visit_years = data[COLUMNS.TIME_OF_LATER_ANC_VISIT] / pd.Timedelta(
            days=DAYS_PER_YEAR
        )
        later_visit_years = later_visit_years.fillna(TIME_OF_LATER_ANC_VISIT_PLACEHOLDER)
        duration_years = later_visit_years - self._get_first_anc_interval(data)
        return duration_years

    def _get_later_anc_to_delivery_interval(self, data: pd.DataFrame) -> pd.Series:
        # time from later visit to delivery
        later_visit_years = data[COLUMNS.TIME_OF_LATER_ANC_VISIT] / pd.Timedelta(
            days=DAYS_PER_YEAR
        )
        later_visit_years = later_visit_years.fillna(TIME_OF_LATER_ANC_VISIT_PLACEHOLDER)
        gestational_age_years = (
            self.population_view.get(data.index, self.gestational_age_name)
            * DAYS_PER_WEEK
            / DAYS_PER_YEAR
        )
        return gestational_age_years - later_visit_years

    # helper methods for disability weights

    def get_disability_weight_from_anemia_status(self, anemia_status: pd.Series) -> pd.Series:
        # https://vivarium-research.readthedocs.io/en/latest/models/other_models/hemoglobin_anemia_and_iron_deficiency/anemia_impairment/index.html#id6
        anemia_status_to_dw = {
            "severe": 0.149,
            "moderate": 0.052,
            "mild": 0.004,
            "not_anemic": 0.0,
        }
        return anemia_status.map(anemia_status_to_dw)


class NeonatalCauseRelativeRiskObserver(PublicHealthObserver):
    def __init__(self):
        super().__init__()
        self.neonatal_causes = CAUSES_OF_NEONATAL_MORTALITY + ["all_causes"]

    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()

    def get_configuration(self, builder: Builder) -> dict[str, Any]:
        return builder.configuration["stratification"][self.get_configuration_name()]

    def register_observations(self, builder: Builder) -> None:
        for cause in self.neonatal_causes:
            measure = (
                "all_cause_mortality_risk"
                if cause == "all_causes"
                else "cause_specific_mortality_risk"
            )
            self.register_adding_observation(
                builder=builder,
                name=f"{cause}_relative_risk",
                pop_filter=f"{COLUMNS.PREGNANCY_OUTCOME} == '{PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME}'",
                requires_attributes=[
                    COLUMNS.PREGNANCY_OUTCOME,
                    f"low_birth_weight_and_short_gestation_on_{cause}.{measure}.relative_risk",
                ],
                additional_stratifications=self.configuration.include,
                excluded_stratifications=self.configuration.exclude,
                to_observe=self.to_observe,
            )

        self.register_adding_observation(
            builder=builder,
            name=f"{NEONATAL_CAUSES.NEONATAL_SEPSIS}_hemoglobin_relative_risk",
            pop_filter=f"{COLUMNS.PREGNANCY_OUTCOME} == '{PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME}'",
            requires_attributes=[
                COLUMNS.PREGNANCY_OUTCOME,
                PIPELINES.HEMOGLOBIN_NEONATAL_SEPSIS_RR,
            ],
            additional_stratifications=self.configuration.include,
            excluded_stratifications=self.configuration.exclude,
            to_observe=self.to_observe,
        )

    def to_observe(self, event: Event) -> bool:
        return (self._sim_step_name() == SIMULATION_EVENT_NAMES.EARLY_NEONATAL_MORTALITY) or (
            self._sim_step_name() == SIMULATION_EVENT_NAMES.LATE_NEONATAL_MORTALITY
        )


class InterventionObserver(PublicHealthObserver):
    @property
    def configuration_defaults(self) -> dict[str, Any]:
        """A dictionary containing the defaults for any configurations managed by
        this component.
        """
        return {
            "stratification": {
                f"intervention_{self.intervention}": super().configuration_defaults[
                    "stratification"
                ][self.get_configuration_name()]
            }
        }

    def __init__(self, intervention: str) -> None:
        super().__init__()
        self.intervention = intervention

    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()

    def get_configuration(self, builder: Builder) -> ConfigTree:
        """Get the stratification configuration for this observer.

        Parameters
        ----------
        builder
            The builder object for the simulation.

        Returns
        -------
            The stratification configuration for this observer.
        """
        return builder.configuration.stratification[
            f"{self.get_configuration_name()}_{self.intervention}"
        ]

    def register_observations(self, builder: Builder) -> None:
        pop_filter = f"{self.intervention}_available == True"
        if self.intervention in [
            INTERVENTIONS.CPAP,
            INTERVENTIONS.ANTIBIOTICS,
            INTERVENTIONS.PROBIOTICS,
        ]:
            pop_filter += (
                f" & {COLUMNS.PREGNANCY_OUTCOME} == '{PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME}'"
            )
        self.register_adding_observation(
            builder=builder,
            name=self.intervention,
            pop_filter=pop_filter,
            requires_attributes=[f"{self.intervention}_available"],
            additional_stratifications=self.configuration.include,
            excluded_stratifications=self.configuration.exclude,
            to_observe=self.to_observe,
        )

    def to_observe(self, event: Event) -> bool:
        # Last time step
        return self._sim_step_name() == SIMULATION_EVENT_NAMES.POSTPARTUM_DEPRESSION


class PostpartumDepressionObserver(PublicHealthObserver):
    @property
    def configuration_defaults(self) -> dict[str, Any]:
        return {
            "stratification": {
                self.get_configuration_name(): {
                    "exclude": [],
                    "include": [],
                    "data_sources": {
                        "disability_weight": POSTPARTUM_DEPRESSION.DISABILITY_WEIGHT
                    },
                },
            },
        }

    def __init__(self) -> None:
        super().__init__()
        self.maternal_disorder = COLUMNS.POSTPARTUM_DEPRESSION

    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()
        self.disability_weight = self.build_lookup_table(builder, "disability_weight")

    def register_observations(self, builder: Builder) -> None:
        pop_filter = f"{self.maternal_disorder} == True & {COLUMNS.MOTHER_ALIVE} == True"
        self.register_adding_observation(
            builder=builder,
            name=f"{self.maternal_disorder}_counts",
            pop_filter=pop_filter,
            requires_attributes=[COLUMNS.MOTHER_ALIVE, COLUMNS.POSTPARTUM_DEPRESSION],
            additional_stratifications=self.configuration.include,
            excluded_stratifications=self.configuration.exclude,
            to_observe=self.to_observe,
        )
        self.register_adding_observation(
            builder=builder,
            name=f"{self.maternal_disorder}_ylds",
            pop_filter=pop_filter,
            requires_attributes=[
                COLUMNS.POSTPARTUM_DEPRESSION,
                COLUMNS.POSTPARTUM_DEPRESSION_CASE_TYPE,
                COLUMNS.POSTPARTUM_DEPRESSION_CASE_DURATION,
                COLUMNS.MOTHER_ALIVE,
            ],
            additional_stratifications=self.configuration.include,
            excluded_stratifications=self.configuration.exclude,
            to_observe=self.to_observe,
            aggregator=self.calculate_ylds,
        )

    def calculate_ylds(self, data: pd.DataFrame) -> float:
        """Calculate the YLDs for postpartum depression."""
        case_duration = data[COLUMNS.POSTPARTUM_DEPRESSION_CASE_DURATION]
        disability_weight = self.disability_weight(data.index)
        ylds = case_duration * disability_weight

        return ylds.sum()

    def to_observe(self, event: Event) -> bool:
        return self._sim_step_name() == SIMULATION_EVENT_NAMES.POSTPARTUM_DEPRESSION


def register_observations_of_continuous_quantity(
    observer: PublicHealthObserver,
    builder: Builder,
    columns_required: list[str],
    values_required: list[str],
    quantity_name: str,
    get_values: Callable[[pd.DataFrame], pd.Series],
):
    """
    Register observations that compute summary statistics about a continuous quantity:
    the number of values, the number of nonzero values, the sum of the values,
    and the sum of the squares of the values.
    These are "moments" with respect to the count measure, which:
    (a) aggregate additively, and
    (b) allow calculation of the mean and variance, as well as the mean among nonzero values
        and the variance among nonzero values.

    The quantity in question is called `quantity_name` in the resulting observations,
    and `get_values` is a callable that returns the values of this quantity.
    `get_values` will be passed a dataframe containing the `columns_required` from the state table
    and the `values_required` from pipelines.

    We use composition (this function which is passed an observer) rather than inheritance
    (the observer inheriting from a base class containing this functionality)
    because for one of our observers below, we want to register these observations for *each*
    cause.
    This is much easier to do with composition.
    """

    def count_values(data: pd.DataFrame) -> float:
        return len(get_values(data))

    def count_nonzero_values(data: pd.DataFrame) -> float:
        return (get_values(data) != 0).sum()

    def sum_values(data: pd.DataFrame) -> float:
        return get_values(data).sum()

    def sum_squared_values(data: pd.DataFrame) -> float:
        return (get_values(data) ** 2).sum()

    columns_required = columns_required + [COLUMNS.CHILD_ALIVE, COLUMNS.CHILD_EXIT_STEP]

    observer.register_adding_observation(
        builder=builder,
        name=f"neonatal_{quantity_name}_count",
        requires_attributes=columns_required + values_required,
        additional_stratifications=observer.configuration.include,
        excluded_stratifications=observer.configuration.exclude,
        to_observe=observer.to_observe,
        aggregator=count_values,
    )
    observer.register_adding_observation(
        builder=builder,
        name=f"neonatal_{quantity_name}_nonzero_count",
        requires_attributes=columns_required + values_required,
        additional_stratifications=observer.configuration.include,
        excluded_stratifications=observer.configuration.exclude,
        to_observe=observer.to_observe,
        aggregator=count_nonzero_values,
    )
    observer.register_adding_observation(
        builder=builder,
        name=f"neonatal_{quantity_name}_sum",
        requires_attributes=columns_required + values_required,
        additional_stratifications=observer.configuration.include,
        excluded_stratifications=observer.configuration.exclude,
        to_observe=observer.to_observe,
        aggregator=sum_values,
    )
    observer.register_adding_observation(
        builder=builder,
        name=f"neonatal_{quantity_name}_sum_of_squares",
        requires_attributes=columns_required + values_required,
        additional_stratifications=observer.configuration.include,
        excluded_stratifications=observer.configuration.exclude,
        to_observe=observer.to_observe,
        aggregator=sum_squared_values,
    )


class NeonatalObserver(PublicHealthObserver, ABC):
    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()

    @abstractmethod
    def register_observations(self, builder: Builder) -> None:
        pass

    def to_observe(self, event: Event) -> bool:
        return self._sim_step_name() in (
            SIMULATION_EVENT_NAMES.EARLY_NEONATAL_MORTALITY,
            SIMULATION_EVENT_NAMES.LATE_NEONATAL_MORTALITY,
        )

    def alive_at_beginning_of_time_step(self, data: pd.DataFrame) -> pd.DataFrame:
        current_step_name = self._sim_step_name()
        return data[
            (data[COLUMNS.PREGNANCY_OUTCOME] == PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME)
            & (
                data[COLUMNS.CHILD_ALIVE]
                | (data[COLUMNS.CHILD_EXIT_STEP] == current_step_name)
            )
        ]


class NeonatalACMRiskObserver(NeonatalObserver):
    def register_observations(self, builder: Builder):
        register_observations_of_continuous_quantity(
            self,
            builder,
            columns_required=[COLUMNS.PREGNANCY_OUTCOME],
            values_required=[PIPELINES.DEATH_IN_AGE_GROUP_PROBABILITY],
            quantity_name="acmrisk",
            get_values=lambda data: self.alive_at_beginning_of_time_step(data)[
                PIPELINES.DEATH_IN_AGE_GROUP_PROBABILITY
            ],
        )


class NeonatalCSMRiskObserver(NeonatalObserver):
    def __init__(self) -> None:
        super().__init__()
        self.neonatal_causes = CAUSES_OF_NEONATAL_MORTALITY

    def register_observations(self, builder: Builder):
        for cause in self.neonatal_causes:
            register_observations_of_continuous_quantity(
                self,
                builder,
                columns_required=[COLUMNS.PREGNANCY_OUTCOME],
                values_required=[f"{cause}.csmr"],
                quantity_name=f"{cause}_csmrisk",
                get_values=lambda data, cause=cause: self.alive_at_beginning_of_time_step(
                    data
                )[f"{cause}.csmr"],
            )


class ImpossibleNeonatalCSMRiskObserver(NeonatalObserver):
    def register_observations(self, builder: Builder):
        register_observations_of_continuous_quantity(
            self,
            builder,
            columns_required=[COLUMNS.PREGNANCY_OUTCOME],
            values_required=[
                PIPELINES.DEATH_IN_AGE_GROUP_PROBABILITY,
                PIPELINES.PRETERM_WITH_RDS_FINAL_CSMR,
                PIPELINES.PRETERM_WITHOUT_RDS_FINAL_CSMR,
                PIPELINES.NEONATAL_SEPSIS_FINAL_CSMR,
                PIPELINES.NEONATAL_ENCEPHALOPATHY_FINAL_CSMR,
            ],
            quantity_name="impossible_csmrisk",
            get_values=self.get_values,
        )

    def get_values(self, data: pd.DataFrame) -> pd.Series:
        data = self.alive_at_beginning_of_time_step(data)
        total_csmrisk = data[
            [
                PIPELINES.PRETERM_WITH_RDS_FINAL_CSMR,
                PIPELINES.PRETERM_WITHOUT_RDS_FINAL_CSMR,
                PIPELINES.NEONATAL_SEPSIS_FINAL_CSMR,
                PIPELINES.NEONATAL_ENCEPHALOPATHY_FINAL_CSMR,
            ]
        ].sum(axis=1)
        return ((total_csmrisk / data[PIPELINES.DEATH_IN_AGE_GROUP_PROBABILITY]) - 1).clip(0)
