from __future__ import annotations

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


class PostpartumHemorrhage(MaternalDisorder):
    """Assigns postpartum hemorrhage, with a blood-loss severity, to full-term births.

    Cases are assigned through a cascade of blood-loss thresholds::

        birth --incidence_risk--> 300 mL+ --p(500|300)--> 500 mL+ --p(1L|500)--> 1 L+

    The ``postpartum_hemorrhage.incidence_risk`` pipeline is the risk of a
    300 mL+ hemorrhage; risk effects that target it (misoprostol, hemoglobin)
    therefore cascade to every severity. The two conditional probabilities are
    exposed as their own pipelines so later interventions can modify them.

    Every 300 mL+ case has ``postpartum_hemorrhage`` set True and a severity of
    300_to_500ml, 500ml_to_1l, or 1l_plus. Severity matters downstream: only
    1l_plus cases can die of hemorrhage, only 500 mL+ cases shift hemoglobin,
    and each severity accrues its own YLDs per case.
    """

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

    @property
    def severity_column(self) -> str:
        return COLUMNS.POSTPARTUM_HEMORRHAGE_SEVERITY

    @property
    def columns_created(self) -> list:
        return [self.maternal_disorder, self.severity_column]

    def __init__(self) -> None:
        super().__init__(COLUMNS.POSTPARTUM_HEMORRHAGE)

    @property
    def incidence_risk_post_processors(self) -> list[AttributePostProcessor]:
        # The 300 mL+ risk is high enough that the hemoglobin relative risk can
        # push it above 1 for some simulants; clip so it remains a probability.
        return [_clip_to_probability]

    def setup(self, builder: Builder) -> None:
        super().setup(builder)

        # Conditional probabilities along the blood-loss cascade. Registered as
        # pipelines (unmodified for now) so interventions can target them, and
        # clipped so that modifiers cannot push them outside [0, 1].
        self.probability_500ml_given_300ml_table = self.build_lookup_table(
            builder, "probability_500ml_given_300ml_data"
        )
        builder.value.register_attribute_producer(
            PIPELINES.POSTPARTUM_HEMORRHAGE_PROBABILITY_500ML_GIVEN_300ML,
            source=self.probability_500ml_given_300ml_table,
            preferred_post_processor=_clip_to_probability,
            description="The probability that a 300 mL+ postpartum hemorrhage reaches 500 mL+",
        )
        self.probability_1l_given_500ml_table = self.build_lookup_table(
            builder, "probability_1l_given_500ml_data"
        )
        builder.value.register_attribute_producer(
            PIPELINES.POSTPARTUM_HEMORRHAGE_PROBABILITY_1L_GIVEN_500ML,
            source=self.probability_1l_given_500ml_table,
            preferred_post_processor=_clip_to_probability,
            description="The probability that a 500 mL+ postpartum hemorrhage reaches 1 L+",
        )

        builder.population.register_initializer(
            self.initialize_severity_column,
            columns=[self.severity_column],
        )

    def initialize_severity_column(self, pop_data: SimulantData) -> None:
        self.population_view.initialize(
            pd.DataFrame(
                {self.severity_column: HEMORRHAGE_SEVERITY.NONE},
                index=pop_data.index,
            )
        )

    def on_time_step(self, event: Event) -> None:
        if self._sim_step_name() != SIMULATION_EVENT_NAMES.POSTPARTUM_HEMORRHAGE:
            return

        pop = self.population_view.get(event.index, [COLUMNS.PREGNANCY_OUTCOME])
        full_term = pop.loc[
            pop[COLUMNS.PREGNANCY_OUTCOME].isin(
                [PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME, PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME]
            )
        ].index

        self._assign_outcomes(full_term)

    def _assign_outcomes(self, eligible_idx: pd.Index) -> None:
        """Assign hemorrhage incidence (300 mL+) and walk the cases down the
        blood-loss cascade to a severity."""
        # 300 mL+ hemorrhage
        incidence_risk = self.population_view.get(
            eligible_idx, self.incidence_risk_pipeline_name
        )
        got_disorder_idx = self.randomness.filter_for_probability(
            eligible_idx,
            incidence_risk,
            f"got_{self.maternal_disorder}_choice",
        )

        # 500 mL+ among 300 mL+ cases
        probability_500ml = self.population_view.get(
            got_disorder_idx, PIPELINES.POSTPARTUM_HEMORRHAGE_PROBABILITY_500ML_GIVEN_300ML
        )
        at_least_500ml_idx = self.randomness.filter_for_probability(
            got_disorder_idx,
            probability_500ml,
            f"{self.maternal_disorder}_500ml_choice",
        )

        # 1 L+ among 500 mL+ cases
        probability_1l = self.population_view.get(
            at_least_500ml_idx, PIPELINES.POSTPARTUM_HEMORRHAGE_PROBABILITY_1L_GIVEN_500ML
        )
        at_least_1l_idx = self.randomness.filter_for_probability(
            at_least_500ml_idx,
            probability_1l,
            f"{self.maternal_disorder}_1l_choice",
        )

        severity = pd.Series(HEMORRHAGE_SEVERITY.MILD, index=got_disorder_idx)
        severity.loc[at_least_500ml_idx] = HEMORRHAGE_SEVERITY.MODERATE
        severity.loc[at_least_1l_idx] = HEMORRHAGE_SEVERITY.SEVERE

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


class MaternalHypertensiveDisorders(MaternalDisorder):
    """Assigns hypertensive disorders of pregnancy (HDP), with a severity, to full-term
    births.

    Cases walk down a severity cascade::

        birth --incidence_risk--> gestational hypertension --p--> pre-eclampsia
              --p--> severe pre-eclampsia --p--> eclampsia

    Each case gets ``maternal_hypertensive_disorders`` set True and the most severe
    level reached as its severity. Incidence is decided in the pregnancy band, but
    this component never kills anyone: HDP deaths are resolved in the intrapartum
    mortality pass, with the same case fatality rate for every severity.
    """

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

    @property
    def severity_column(self) -> str:
        return COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS_SEVERITY

    @property
    def columns_created(self) -> list:
        return [self.maternal_disorder, self.severity_column]

    def __init__(self) -> None:
        super().__init__(COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS)

    @property
    def incidence_risk_post_processors(self) -> list[AttributePostProcessor]:
        # incidence / birth rate can exceed 1 in some age groups; keep it a probability.
        return [_clip_to_probability]

    def setup(self, builder: Builder) -> None:
        super().setup(builder)

        # Conditional probabilities along the severity cascade. Registered as
        # pipelines so later interventions can target them, and clipped to [0, 1].
        self.probability_pre_eclampsia_table = self.build_lookup_table(
            builder, "probability_pre_eclampsia_data"
        )
        builder.value.register_attribute_producer(
            PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_PRE_ECLAMPSIA,
            source=self.probability_pre_eclampsia_table,
            preferred_post_processor=_clip_to_probability,
            description="The probability that an HDP case reaches pre-eclampsia",
        )
        self.probability_severe_pre_eclampsia_table = self.build_lookup_table(
            builder, "probability_severe_pre_eclampsia_data"
        )
        builder.value.register_attribute_producer(
            PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_SEVERE_PRE_ECLAMPSIA,
            source=self.probability_severe_pre_eclampsia_table,
            preferred_post_processor=_clip_to_probability,
            description="The probability that a pre-eclampsia case becomes severe",
        )
        self.probability_eclampsia_table = self.build_lookup_table(
            builder, "probability_eclampsia_data"
        )
        builder.value.register_attribute_producer(
            PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_ECLAMPSIA,
            source=self.probability_eclampsia_table,
            preferred_post_processor=_clip_to_probability,
            description="The probability that a severe pre-eclampsia case reaches eclampsia",
        )

        builder.population.register_initializer(
            self.initialize_severity_column,
            columns=[self.severity_column],
        )

    def initialize_severity_column(self, pop_data: SimulantData) -> None:
        self.population_view.initialize(
            pd.DataFrame(
                {self.severity_column: HDP_SEVERITY.NONE},
                index=pop_data.index,
            )
        )

    def on_time_step(self, event: Event) -> None:
        if self._sim_step_name() != SIMULATION_EVENT_NAMES.MATERNAL_HYPERTENSIVE_DISORDERS:
            return

        # Partial-term pregnancies never get HDP.
        pop = self.population_view.get(event.index, [COLUMNS.PREGNANCY_OUTCOME])
        full_term = pop.loc[
            pop[COLUMNS.PREGNANCY_OUTCOME].isin(
                [PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME, PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME]
            )
        ].index

        self._assign_outcomes(full_term)

    def _assign_outcomes(self, eligible_idx: pd.Index) -> None:
        """Assign HDP incidence and walk the cases down the severity cascade."""
        # Any HDP (gestational hypertension or worse)
        incidence_risk = self.population_view.get(
            eligible_idx, self.incidence_risk_pipeline_name
        )
        got_disorder_idx = self.randomness.filter_for_probability(
            eligible_idx,
            incidence_risk,
            f"got_{self.maternal_disorder}_choice",
        )

        # Pre-eclampsia among HDP cases
        probability_pre_eclampsia = self.population_view.get(
            got_disorder_idx,
            PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_PRE_ECLAMPSIA,
        )
        pre_eclampsia_idx = self.randomness.filter_for_probability(
            got_disorder_idx,
            probability_pre_eclampsia,
            f"{self.maternal_disorder}_pre_eclampsia_choice",
        )

        # Severe pre-eclampsia among pre-eclampsia cases
        probability_severe = self.population_view.get(
            pre_eclampsia_idx,
            PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_SEVERE_PRE_ECLAMPSIA,
        )
        severe_idx = self.randomness.filter_for_probability(
            pre_eclampsia_idx,
            probability_severe,
            f"{self.maternal_disorder}_severe_pre_eclampsia_choice",
        )

        # Eclampsia among severe pre-eclampsia cases
        probability_eclampsia = self.population_view.get(
            severe_idx,
            PIPELINES.MATERNAL_HYPERTENSIVE_DISORDERS_PROBABILITY_ECLAMPSIA,
        )
        eclampsia_idx = self.randomness.filter_for_probability(
            severe_idx,
            probability_eclampsia,
            f"{self.maternal_disorder}_eclampsia_choice",
        )

        severity = pd.Series(HDP_SEVERITY.GESTATIONAL_HYPERTENSION, index=got_disorder_idx)
        severity.loc[pre_eclampsia_idx] = HDP_SEVERITY.PRE_ECLAMPSIA
        severity.loc[severe_idx] = HDP_SEVERITY.SEVERE_PRE_ECLAMPSIA
        severity.loc[eclampsia_idx] = HDP_SEVERITY.ECLAMPSIA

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
