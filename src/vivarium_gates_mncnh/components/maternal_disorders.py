from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from vivarium.engine import Component
from vivarium.engine.framework.engine import Builder
from vivarium.engine.framework.event import Event
from vivarium.engine.framework.population import SimulantData
from vivarium.engine.framework.values import AttributePostProcessor, ValuesManager
from vivarium.public_health.causal_factor.calibration_constant import (
    register_risk_affected_attribute_producer,
)

from vivarium_gates_mncnh.constants import data_keys
from vivarium_gates_mncnh.constants.data_values import (
    COLUMNS,
    EARLY_POSTPARTUM_PERIOD,
    HDP_PROBABILITY_ECLAMPSIA_GIVEN_SEVERE_PRE_ECLAMPSIA,
    HDP_PROBABILITY_PRE_ECLAMPSIA_GIVEN_GESTATIONAL_HYPERTENSION,
    HDP_PROBABILITY_SEVERE_GIVEN_PRE_ECLAMPSIA,
    HDP_SEVERITY,
    HEMORRHAGE_SEVERITY,
    LATE_POSTPARTUM_PERIOD,
    PIPELINES,
    POSTPARTUM_DEPRESSION_CASE_TYPES,
    PREGNANCY_OUTCOMES,
    SIMULATION_EVENT_NAMES,
)
from vivarium_gates_mncnh.constants.metadata import ARTIFACT_INDEX_COLUMNS
from vivarium_gates_mncnh.utilities import get_location, load_per_birth_denominator


def _clip_to_probability(
    index: pd.Index, value: pd.Series, manager: ValuesManager
) -> pd.Series:
    """Attribute post-processor that clips a pipeline's values to [0, 1]."""
    return value.clip(lower=0.0, upper=1.0)


class MaternalDisorder(Component):
    @property
    def configuration_defaults(self) -> dict:
        return {
            self.name: {"data_sources": {"incidence_risk_data": self.load_incidence_risk}}
        }

    def __init__(self, maternal_disorder: str) -> None:
        super().__init__()
        self.maternal_disorder = maternal_disorder

    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()
        self.randomness = builder.randomness.get_stream(self.name)

        self.incidence_risk_table = self.build_lookup_table(builder, "incidence_risk_data")

        self.incidence_risk_pipeline_name = f"{self.maternal_disorder}.incidence_risk"
        # RiskAffectedPipeline: RiskEffects multiply their RR onto this pipeline and
        # contribute their PAF to the auto-created
        # ``{disorder}.incidence_risk.calibration_constant`` pipeline, which is applied
        # as ``incidence_risk * (1 - joint_paf)``.
        register_risk_affected_attribute_producer(
            builder,
            self.incidence_risk_pipeline_name,
            source=self.get_incidence_risk,
            additional_post_processors=self.incidence_risk_post_processors,
            description="The incidence risk of this maternal disorder",
        )

        builder.population.register_initializer(
            self.initialize_maternal_disorder,
            columns=[self.maternal_disorder],
            required_resources=[COLUMNS.PREGNANCY_OUTCOME],
        )

    @property
    def incidence_risk_post_processors(self) -> list[AttributePostProcessor]:
        """Post-processors applied after the PAF and risk effects on incidence risk."""
        return []

    def initialize_maternal_disorder(self, pop_data: SimulantData) -> None:
        self.population_view.initialize(
            pd.DataFrame(
                {self.maternal_disorder: False},
                index=pop_data.index,
            )
        )

    def on_time_step(self, event: Event) -> None:
        if self._sim_step_name() != self.maternal_disorder:
            return

        pop = self.population_view.get(event.index, [COLUMNS.PREGNANCY_OUTCOME])
        full_term = pop.loc[
            pop[COLUMNS.PREGNANCY_OUTCOME].isin(
                [PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME, PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME]
            )
        ]
        incidence_risk = self.population_view.get(
            full_term.index, self.incidence_risk_pipeline_name
        )
        got_disorder = self.randomness.filter_for_probability(
            full_term.index,
            incidence_risk,
            f"got_{self.maternal_disorder}_choice",
        )

        self.population_view.update(
            self.maternal_disorder,
            lambda col: col.where(~col.index.isin(got_disorder), True),
        )

    def load_incidence_risk(self, builder: Builder) -> pd.DataFrame:
        artifact_key = "cause." + self.maternal_disorder + ".incidence_rate"
        raw_incidence = builder.data.load(artifact_key).set_index(ARTIFACT_INDEX_COLUMNS)
        denominator = load_per_birth_denominator(builder)
        incidence_risk = (raw_incidence / denominator).fillna(0.0)
        return incidence_risk.reset_index()

    def get_incidence_risk(self, index: pd.Index) -> pd.Series:
        """Raw incidence risk. The RiskAffectedPipeline applies the joint-PAF
        calibration (1 - calibration_constant) and any RiskEffect relative risks."""
        return self.incidence_risk_table(index)


class PostpartumDepression(MaternalDisorder):
    @property
    def configuration_defaults(self) -> dict:
        return {
            self.name: {
                "data_sources": {
                    "incidence_risk_data": data_keys.POSTPARTUM_DEPRESSION.INCIDENCE_RISK,
                    "case_fatality_rate": data_keys.POSTPARTUM_DEPRESSION.CASE_FATALITY_RATE,
                    "case_duration": data_keys.POSTPARTUM_DEPRESSION.CASE_DURATION,
                    "disability_weight": data_keys.POSTPARTUM_DEPRESSION.DISABILITY_WEIGHT,
                }
            }
        }

    def __init__(self) -> None:
        super().__init__(COLUMNS.POSTPARTUM_DEPRESSION)

    #####################
    # Lifecycle methods #
    #####################

    def setup(self, builder: Builder) -> None:
        super().setup(builder)
        self.case_severity_probability = builder.data.load(
            data_keys.POSTPARTUM_DEPRESSION.CASE_SEVERITY
        )
        self.case_fatality_rate_table = self.build_lookup_table(builder, "case_fatality_rate")
        self.case_duration_table = self.build_lookup_table(builder, "case_duration")
        self.disability_weight_table = self.build_lookup_table(builder, "disability_weight")

        builder.population.register_initializer(
            self.initialize_ppd_columns,
            columns=[
                COLUMNS.POSTPARTUM_DEPRESSION_CASE_TYPE,
                COLUMNS.POSTPARTUM_DEPRESSION_CASE_DURATION,
            ],
            required_resources=[COLUMNS.MOTHER_ALIVE],
        )

    def initialize_ppd_columns(self, pop_data: SimulantData) -> None:
        self.population_view.initialize(
            pd.DataFrame(
                {
                    COLUMNS.POSTPARTUM_DEPRESSION_CASE_TYPE: POSTPARTUM_DEPRESSION_CASE_TYPES.NONE,
                    COLUMNS.POSTPARTUM_DEPRESSION_CASE_DURATION: np.nan,
                },
                index=pop_data.index,
            )
        )

    def on_time_step(self, event: Event) -> None:
        if self._sim_step_name() != self.maternal_disorder:
            return

        pop = self.population_view.get(
            event.index, [COLUMNS.PREGNANCY_OUTCOME, COLUMNS.MOTHER_ALIVE]
        )
        alive = pop.loc[
            (pop[COLUMNS.PREGNANCY_OUTCOME] != PREGNANCY_OUTCOMES.INVALID_OUTCOME)
            & pop[COLUMNS.MOTHER_ALIVE]
        ]
        # Choose who gets PPD
        incidence_risk = self.population_view.get(
            alive.index, self.incidence_risk_pipeline_name
        )
        got_disorder_idx = self.randomness.filter_for_probability(
            alive.index,
            incidence_risk,
            f"got_{self.maternal_disorder}_choice",
        )
        # PPD case type
        case_type = self.randomness.choice(
            got_disorder_idx,
            list(self.case_severity_probability.keys()),
            list(self.case_severity_probability.values()),
            f"{self.maternal_disorder}_case_type_choice",
        )
        # PPD case duration
        case_duration = self.case_duration_table(got_disorder_idx)

        # Update columns
        def _set_disorder(col: pd.Series) -> pd.Series:
            result = col.copy()
            result.loc[got_disorder_idx] = True
            return result

        def _set_case_type(col: pd.Series) -> pd.Series:
            result = col.copy()
            result.loc[got_disorder_idx] = case_type
            return result

        def _set_case_duration(col: pd.Series) -> pd.Series:
            result = col.copy()
            result.loc[got_disorder_idx] = case_duration
            return result

        self.population_view.update(self.maternal_disorder, _set_disorder)
        self.population_view.update(COLUMNS.POSTPARTUM_DEPRESSION_CASE_TYPE, _set_case_type)
        self.population_view.update(
            COLUMNS.POSTPARTUM_DEPRESSION_CASE_DURATION, _set_case_duration
        )


class AbortionMiscarriageEctopicPregnancy(MaternalDisorder):
    def __init__(self) -> None:
        super().__init__(COLUMNS.ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY)

    def on_time_step(self, event: Event) -> None:
        if self._sim_step_name() != self.maternal_disorder:
            return

        pop = self.population_view.get(event.index, [COLUMNS.PREGNANCY_OUTCOME])
        partial_term = pop.loc[
            pop[COLUMNS.PREGNANCY_OUTCOME] == PREGNANCY_OUTCOMES.PARTIAL_TERM_OUTCOME
        ].index

        self.population_view.update(
            self.maternal_disorder,
            lambda col: col.where(~col.index.isin(partial_term), True),
        )


class ResidualMaternalDisorders(MaternalDisorder):
    @property
    def configuration_defaults(self) -> dict:
        # Adding this to circumvent incidence rate pull
        return {self.name: {"data_sources": {"incidence_risk_data": 1.0}}}

    def __init__(self) -> None:
        super().__init__(COLUMNS.RESIDUAL_MATERNAL_DISORDERS)

    def on_time_step(self, event: Event) -> None:
        if self._sim_step_name() != self.maternal_disorder:
            return

        pop = self.population_view.get(event.index, [COLUMNS.PREGNANCY_OUTCOME])
        full_term = pop.loc[
            pop[COLUMNS.PREGNANCY_OUTCOME].isin(
                [PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME, PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME]
            )
        ].index

        self.population_view.update(
            self.maternal_disorder,
            lambda col: col.where(~col.index.isin(full_term), True),
        )


class SeverityStep(NamedTuple):
    """One step down a severity cascade, taken by cases that passed the step before.

    The first step is incidence: it draws among all eligible simulants.
    """

    pipeline: str
    """Name of the pipeline that gives the step's probability."""
    randomness_key: str
    """Key for the step's random draw."""
    severity: str
    """Severity a case gets when it passes this step."""
    data_source: str | None = None
    """Configuration data-source key for the probability. None when another
    class registers the pipeline, as the parent does for incidence."""
    description: str | None = None
    """Pipeline description, used when this class registers the pipeline."""


class MaternalDisorderWithSeverity(MaternalDisorder):
    """A full-term maternal disorder whose cases walk down a severity cascade.

    Each step in ``severity_steps`` draws among the simulants that passed the step
    before, and a simulant that passes takes that step's severity. The first step
    is incidence, so every simulant that passes it is a case. Each step
    probability is its own pipeline so interventions can target it. Incidence
    risk and step probabilities are clipped to [0, 1] so modifiers cannot push
    them out of range.

    Subclasses set the class attributes below, their data sources, and __init__.
    """

    severity_column: str
    """State-table column that holds the case severity."""
    no_severity: str
    """Severity for simulants without a case."""
    event_name: str
    """Simulation event on which cases are assigned."""
    severity_steps: tuple[SeverityStep, ...]
    """Cascade steps, from incidence to the most severe level."""

    @property
    def columns_created(self) -> list[str]:
        return [self.maternal_disorder, self.severity_column]

    @property
    def incidence_risk_post_processors(self) -> list[AttributePostProcessor]:
        return [_clip_to_probability]

    def setup(self, builder: Builder) -> None:
        super().setup(builder)

        if self.severity_steps[0].pipeline != self.incidence_risk_pipeline_name:
            raise ValueError(
                f"The first severity step of {self.name} must use its incidence pipeline."
            )
        for step in self.severity_steps:
            if step.data_source is None:
                continue
            builder.value.register_attribute_producer(
                step.pipeline,
                source=self.build_lookup_table(builder, step.data_source),
                preferred_post_processor=_clip_to_probability,
                description=step.description,
            )

        builder.population.register_initializer(
            self.initialize_severity_column,
            columns=[self.severity_column],
        )

    def initialize_severity_column(self, pop_data: SimulantData) -> None:
        self.population_view.initialize(
            pd.DataFrame(
                {self.severity_column: self.no_severity},
                index=pop_data.index,
            )
        )

    def on_time_step(self, event: Event) -> None:
        if self._sim_step_name() != self.event_name:
            return

        # Partial-term pregnancies never get these disorders.
        pop = self.population_view.get(event.index, [COLUMNS.PREGNANCY_OUTCOME])
        full_term = pop.loc[
            pop[COLUMNS.PREGNANCY_OUTCOME].isin(
                [PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME, PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME]
            )
        ].index

        self._assign_outcomes(full_term)

    def _assign_outcomes(self, eligible_idx: pd.Index) -> None:
        """Walk the eligible simulants down the cascade, from incidence on."""
        # Each step draws only among the simulants that passed the step before, and
        # a pass overwrites the severity with the more severe level.
        severity = pd.Series(np.nan, index=eligible_idx, dtype=object)
        reached_idx = eligible_idx
        for step in self.severity_steps:
            probability = self.population_view.get(reached_idx, step.pipeline)
            reached_idx = self.randomness.filter_for_probability(
                reached_idx, probability, step.randomness_key
            )
            severity.loc[reached_idx] = step.severity
        # Simulants who failed the incidence step have no severity.
        severity = severity.dropna()
        got_disorder_idx = severity.index

        def _set_disorder(col: pd.Series) -> pd.Series:
            result = col.copy()
            result.loc[got_disorder_idx] = True
            return result

        def _set_severity(col: pd.Series) -> pd.Series:
            result = col.copy()
            result.loc[got_disorder_idx] = severity
            return result

        self.population_view.update(self.maternal_disorder, _set_disorder)
        self.population_view.update(self.severity_column, _set_severity)


class PostpartumHemorrhage(MaternalDisorderWithSeverity):
    """Assigns postpartum hemorrhage, with a blood-loss severity, to full-term births.

    Cases are assigned through a cascade of blood-loss thresholds::

        birth --incidence_risk--> 300 mL+ --p(500|300)--> 500 mL+ --p(1L|500)--> 1 L+

    The ``postpartum_hemorrhage.incidence_risk`` pipeline is the risk of a
    300 mL+ hemorrhage; risk effects that target it (misoprostol, hemoglobin)
    therefore cascade to every severity. The two conditional probabilities are
    exposed as their own pipelines so later interventions can modify them.

    The 300 mL+ risk is high enough that the hemoglobin relative risk can push it
    above 1 for some simulants, so it is clipped to stay a probability.

    Every 300 mL+ case has ``postpartum_hemorrhage`` set True and a severity of
    300_to_500ml, 500ml_to_1l, or 1l_plus. Severity matters downstream: only
    1l_plus cases can die of hemorrhage, only 500 mL+ cases shift hemoglobin,
    and each severity accrues its own YLDs per case.
    """

    severity_column = COLUMNS.POSTPARTUM_HEMORRHAGE_SEVERITY
    no_severity = HEMORRHAGE_SEVERITY.NONE
    event_name = SIMULATION_EVENT_NAMES.POSTPARTUM_HEMORRHAGE
    severity_steps = (
        # 300 mL+ among full-term births: every case
        SeverityStep(
            pipeline=PIPELINES.POSTPARTUM_HEMORRHAGE_INCIDENCE_RISK,
            randomness_key="got_postpartum_hemorrhage_choice",
            severity=HEMORRHAGE_SEVERITY.MILD,
        ),
        # 500 mL+ among 300 mL+ cases
        SeverityStep(
            pipeline=PIPELINES.POSTPARTUM_HEMORRHAGE_PROBABILITY_500ML_GIVEN_300ML,
            randomness_key="postpartum_hemorrhage_500ml_choice",
            severity=HEMORRHAGE_SEVERITY.MODERATE,
            data_source="probability_500ml_given_300ml_data",
            description="The probability that a 300 mL+ postpartum hemorrhage reaches 500 mL+",
        ),
        # 1 L+ among 500 mL+ cases
        SeverityStep(
            pipeline=PIPELINES.POSTPARTUM_HEMORRHAGE_PROBABILITY_1L_GIVEN_500ML,
            randomness_key="postpartum_hemorrhage_1l_choice",
            severity=HEMORRHAGE_SEVERITY.SEVERE,
            data_source="probability_1l_given_500ml_data",
            description="The probability that a 500 mL+ postpartum hemorrhage reaches 1 L+",
        ),
    )

    @property
    def configuration_defaults(self) -> dict:
        return {
            self.name: {
                "data_sources": {
                    "incidence_risk_data": data_keys.MATERNAL_HEMORRHAGE.PPH_INCIDENCE_RISK_300ML,
                    "probability_500ml_given_300ml_data": (
                        data_keys.MATERNAL_HEMORRHAGE.PPH_PROBABILITY_500ML_GIVEN_300ML
                    ),
                    # p(1 L+ | 500 mL+) = s181 / (s180 + s181)
                    "probability_1l_given_500ml_data": data_keys.MATERNAL_HEMORRHAGE.SEVERE_FRACTION,
                }
            }
        }

    def __init__(self) -> None:
        super().__init__(COLUMNS.POSTPARTUM_HEMORRHAGE)


class MaternalHypertensiveDisorders(MaternalDisorderWithSeverity):
    """Assigns hypertensive disorders of pregnancy (HDP), with a severity, to full-term
    births.

    Cases walk down a severity cascade::

        birth --incidence_risk--> gestational hypertension --p--> pre-eclampsia
              --p--> severe pre-eclampsia --p--> eclampsia

    Incidence / birth rate can exceed 1 in some age groups, so incidence risk is
    clipped to stay a probability.

    Each case gets ``maternal_hypertensive_disorders`` set True and the most severe
    level reached as its severity. Incidence is decided in the pregnancy band, but
    this component never kills anyone: HDP deaths are resolved in the intrapartum
    mortality pass, with the same case fatality rate for every severity.
    """

    severity_column = COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS_SEVERITY
    no_severity = HDP_SEVERITY.NONE
    event_name = SIMULATION_EVENT_NAMES.MATERNAL_HYPERTENSIVE_DISORDERS
    severity_steps = (
        # HDP among full-term births: every case is at least gestational hypertension
        SeverityStep(
            pipeline=PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_INCIDENCE_RISK,
            randomness_key="got_maternal_hypertensive_disorders_choice",
            severity=HDP_SEVERITY.GESTATIONAL_HYPERTENSION,
        ),
        # Pre-eclampsia among HDP cases
        SeverityStep(
            pipeline=PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_PRE_ECLAMPSIA,
            randomness_key="maternal_hypertensive_disorders_pre_eclampsia_choice",
            severity=HDP_SEVERITY.PRE_ECLAMPSIA,
            data_source="probability_pre_eclampsia_data",
            description="The probability that an HDP case reaches pre-eclampsia",
        ),
        # Severe pre-eclampsia among pre-eclampsia cases
        SeverityStep(
            pipeline=PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_SEVERE_PRE_ECLAMPSIA,
            randomness_key="maternal_hypertensive_disorders_severe_pre_eclampsia_choice",
            severity=HDP_SEVERITY.SEVERE_PRE_ECLAMPSIA,
            data_source="probability_severe_pre_eclampsia_data",
            description="The probability that a pre-eclampsia case becomes severe",
        ),
        # Eclampsia among severe pre-eclampsia cases
        SeverityStep(
            pipeline=PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_ECLAMPSIA,
            randomness_key="maternal_hypertensive_disorders_eclampsia_choice",
            severity=HDP_SEVERITY.ECLAMPSIA,
            data_source="probability_eclampsia_data",
            description="The probability that a severe pre-eclampsia case reaches eclampsia",
        ),
    )

    @property
    def configuration_defaults(self) -> dict:
        return {
            self.name: {
                "data_sources": {
                    "incidence_risk_data": self.load_incidence_risk,
                    "probability_pre_eclampsia_data": (
                        HDP_PROBABILITY_PRE_ECLAMPSIA_GIVEN_GESTATIONAL_HYPERTENSION
                    ),
                    "probability_severe_pre_eclampsia_data": (
                        HDP_PROBABILITY_SEVERE_GIVEN_PRE_ECLAMPSIA
                    ),
                    "probability_eclampsia_data": (
                        HDP_PROBABILITY_ECLAMPSIA_GIVEN_SEVERE_PRE_ECLAMPSIA
                    ),
                }
            }
        }

    def __init__(self) -> None:
        super().__init__(COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS)


class SepsisEffectsOnHemoglobin(Component):
    """Maternal sepsis effects on postpartum hemoglobin.

    Applies a hemoglobin shift to simulants who experienced maternal sepsis,
    with different shift magnitudes for the early postpartum (0-6 weeks) and
    late postpartum (6-39 weeks) periods.
    """

    #################
    # Setup methods #
    #################

    def setup(self, builder: Builder) -> None:
        self._sim_step_name = builder.time.simulation_event_name()
        self.early_postpartum_shift, self.late_postpartum_shift = self._load_shift_values(
            builder
        )

        builder.value.register_attribute_modifier(
            PIPELINES.HEMOGLOBIN_EXPOSURE,
            self.apply_sepsis_hemoglobin_shift,
            required_resources=[COLUMNS.MATERNAL_SEPSIS],
            description="Apply the postpartum sepsis shift to hemoglobin exposure",
        )

    def _load_shift_values(self, builder: Builder) -> tuple[float, float]:
        """Load early and late postpartum hemoglobin shift values from the artifact."""
        shift_data = builder.data.load(data_keys.MATERNAL_SEPSIS.HEMOGLOBIN_SHIFT).set_index(
            "postpartum_period"
        )
        return (
            shift_data.loc[EARLY_POSTPARTUM_PERIOD, "value"],
            shift_data.loc[LATE_POSTPARTUM_PERIOD, "value"],
        )

    ##################################
    # Pipeline sources and modifiers #
    ##################################

    def apply_sepsis_hemoglobin_shift(
        self, index: pd.Index, exposure: pd.Series[float]
    ) -> pd.Series[float]:
        """Apply the sepsis hemoglobin shift to simulants who experienced sepsis.

        Parameters
        ----------
        index
            The index of the simulants to apply the shift to.
        exposure
            The current hemoglobin exposure values for the simulants.

        Returns
        -------
            The modified hemoglobin exposure values with the sepsis shift applied
            to simulants who experienced maternal sepsis, floored at zero.
        """
        shift = self._get_current_shift()
        if shift is None:
            return exposure

        has_sepsis = self.population_view.get(index, COLUMNS.MATERNAL_SEPSIS)
        exposure.loc[has_sepsis] += shift

        # This is the last modifier on the pipeline, and the hemorrhage shifts clip
        # earlier in the chain, so a simulant already floored at zero would otherwise
        # be carried negative by this shift.
        return exposure.clip(lower=0)

    ##################
    # Helper methods #
    ##################

    def _get_current_shift(self) -> float | None:
        """Return the hemoglobin shift for the current postpartum period, or None.

        The shift is applied during the mother's postpartum-period steps: the
        early-postpartum (0-6 week) value during EARLY_POSTPARTUM and the
        late-postpartum (6-39 week) value during LATE_POSTPARTUM.
        """
        current_event = self._sim_step_name()
        if current_event == SIMULATION_EVENT_NAMES.EARLY_POSTPARTUM:
            return self.early_postpartum_shift
        elif current_event == SIMULATION_EVENT_NAMES.LATE_POSTPARTUM:
            return self.late_postpartum_shift
        return None
