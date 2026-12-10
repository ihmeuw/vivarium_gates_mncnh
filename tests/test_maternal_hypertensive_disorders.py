"""Blind simulation checks for MIC-7928: hypertensive disorders of pregnancy (HDP).

This is the dummy-value version of the HDP cause model. These checks are written
only from the iteration plan (the contract names and quantitative expectations),
not from the implementation. They follow the interactive-simulation patterns in
``tests/test_mortality.py`` and ``tests/test_hemorrhage_temporal_ordering.py``.

Expectations verified (numbering matches the iteration plan):
  1. Among live births and stillbirths, P(any HDP) = incidence_c369 / birth_rate
     for each maternal age group.
  2. Given HDP, the shares by most severe category are gestational hypertension
     0.5, pre-eclampsia 0.25, severe pre-eclampsia 0.125, eclampsia 0.125. The
     inclusive levels halve: 1, 0.5, 0.25, 0.125.
  3. Every HDP case dies of HDP with probability csmr_c369 / incidence_c369,
     whatever its category. Inclusive-level deaths halve.
  4. No HDP death happens before the ``mortality`` step. HDP does not change
     ``is_alive`` at ``antepartum_maternal_disorders_mortality``. Each parent has
     at most one cause of death.
  5. The residual maternal disorders CSMR no longer contains the cause 369 term.
     This is an artifact check. The residual YLD rate cannot be checked from the
     artifact because the contract adds no cause 369 YLD key.
  6. The HDP severity values in the observer outputs are exactly
     gestational_hypertension, pre_eclampsia, severe_pre_eclampsia, eclampsia.
  7. Summed over severity, ``maternal_hypertensive_disorders_deaths`` (and
     ``_ylls``) equal the HDP row of the shared disorder deaths (and YLLs).
  Also: partial-term pregnancies never get HDP.

Every check that needs the artifact is skipped when the artifact path in the
model spec does not exist. The contract-name checks at the top run without it.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from vivarium.artifact import Artifact
from vivarium.config_tree import ConfigTree
from vivarium.fuzzy_checker import FuzzyChecker
from vivarium.interactive import Simulation

from vivarium_gates_mncnh.constants import data_keys, data_values, paths
from vivarium_gates_mncnh.constants.data_values import (
    COLUMNS,
    PREGNANCY_OUTCOMES,
    SIMULATION_EVENT_NAMES,
)

# --------------------------------------------------------------------------- #
# Contract names (from the iteration plan, written as literals on purpose so
# that the checks do not inherit a typo from the implementation)
# --------------------------------------------------------------------------- #
HDP = "maternal_hypertensive_disorders"
HDP_SEVERITY_COL = "maternal_hypertensive_disorders_severity"

SEVERITY_NONE = "none"
GESTATIONAL_HYPERTENSION = "gestational_hypertension"
PRE_ECLAMPSIA = "pre_eclampsia"
SEVERE_PRE_ECLAMPSIA = "severe_pre_eclampsia"
ECLAMPSIA = "eclampsia"
# Ordered from least to most severe.
CASE_SEVERITIES = [GESTATIONAL_HYPERTENSION, PRE_ECLAMPSIA, SEVERE_PRE_ECLAMPSIA, ECLAMPSIA]
ALL_SEVERITIES = [SEVERITY_NONE, *CASE_SEVERITIES]
FORBIDDEN_SEVERITY_WORDS = ("non_severe", "non-severe")

# Expectation 2: shares of HDP cases by most severe category, and the shares of
# the inclusive levels (the level plus every more severe level).
EXCLUSIVE_SHARES = {
    GESTATIONAL_HYPERTENSION: 0.5,
    PRE_ECLAMPSIA: 0.25,
    SEVERE_PRE_ECLAMPSIA: 0.125,
    ECLAMPSIA: 0.125,
}
INCLUSIVE_SHARES = {
    GESTATIONAL_HYPERTENSION: 1.0,
    PRE_ECLAMPSIA: 0.5,
    SEVERE_PRE_ECLAMPSIA: 0.25,
    ECLAMPSIA: 0.125,
}
DUMMY_CONDITIONAL_PROBABILITY = 0.5

INCIDENCE_RISK_PIPELINE = f"{HDP}.incidence_risk"
PROBABILITY_PIPELINES = [
    f"{HDP}.probability_pre_eclampsia",
    f"{HDP}.probability_severe_pre_eclampsia",
    f"{HDP}.probability_eclampsia",
]

HDP_INCIDENCE_KEY = f"cause.{HDP}.incidence_rate"
HDP_CSMR_KEY = f"cause.{HDP}.cause_specific_mortality_rate"

HDP_COUNTS = f"{HDP}_counts"
HDP_DEATHS = f"{HDP}_deaths"
HDP_YLLS = f"{HDP}_ylls"
HDP_YLDS = f"{HDP}_ylds"

FULL_TERM_OUTCOMES = [
    PREGNANCY_OUTCOMES.LIVE_BIRTH_OUTCOME,
    PREGNANCY_OUTCOMES.STILLBIRTH_OUTCOME,
]
NOT_DEAD = "not_dead"

STATE_COLUMNS = [
    COLUMNS.MOTHER_AGE,
    COLUMNS.PREGNANCY_OUTCOME,
    HDP,
    HDP_SEVERITY_COL,
    COLUMNS.MOTHER_ALIVE,
    COLUMNS.MOTHER_CAUSE_OF_DEATH,
    COLUMNS.MOTHER_YEARS_OF_LIFE_LOST,
]

# --------------------------------------------------------------------------- #
# Artifact gate
# --------------------------------------------------------------------------- #
MODEL_SPEC_PATH = paths.BASE_DIR / "model_specifications" / "model_spec.yaml"


def _spec_artifact_path() -> Path | None:
    try:
        return Path(
            str(ConfigTree(MODEL_SPEC_PATH).configuration.input_data.artifact_path)
        )
    except Exception:  # pragma: no cover - malformed spec
        return None


ARTIFACT_PATH = _spec_artifact_path()
ARTIFACT_AVAILABLE = ARTIFACT_PATH is not None and ARTIFACT_PATH.exists()

requires_artifact = pytest.mark.skipif(
    not ARTIFACT_AVAILABLE,
    reason=(
        f"Artifact {ARTIFACT_PATH} from the model spec does not exist here. "
        "The MIC-7928 artifact is rebuilt on the cluster."
    ),
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _constant_values(group: object) -> set[str]:
    """Return the string values of a constants namedtuple.

    This works for annotated NamedTuple fields and for plain class attributes.
    """
    return {
        getattr(group, name)
        for name in dir(group)
        if name.isupper() and isinstance(getattr(group, name), str)
    }


def _artifact_by_age(
    artifact: Artifact, key: str, draw: str, year: int, sex: str = "Female"
) -> pd.Series:
    """Load an artifact key as a Series indexed by (age_start, age_end).

    Keeps the female rows and the year bin that holds the simulation year. If no
    bin holds it, keeps the latest year, which is what extrapolation uses.
    """
    data = artifact.load(key)
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"Artifact key {key} is not a DataFrame ({type(data)}).")
    df = data.reset_index()
    value_col = draw if draw in df.columns else "value"
    if value_col not in df.columns:
        raise KeyError(f"Artifact key {key} has neither {draw} nor a value column.")
    if "sex" in df.columns:
        female = df[df["sex"] == sex]
        if not female.empty:
            df = female
    if {"year_start", "year_end"}.issubset(df.columns):
        in_year = df[(df["year_start"] <= year) & (year < df["year_end"])]
        df = in_year if not in_year.empty else df[df["year_start"] == df["year_start"].max()]
    return (
        df.groupby(["age_start", "age_end"])[value_col].mean().astype(float).sort_index()
    )


def _age_position(ages: pd.Series, by_age: pd.DataFrame | pd.Series) -> np.ndarray:
    """Return the row position of each age in a (age_start, age_end) table.

    Bins are left-closed. Ages outside the table use the nearest end bin, which
    matches order-0 interpolation with extrapolation.
    """
    starts = by_age.index.get_level_values("age_start").to_numpy(dtype=float)
    pos = np.searchsorted(starts, ages.to_numpy(dtype=float), side="right") - 1
    return np.clip(pos, 0, len(starts) - 1)


def _map_to_ages(ages: pd.Series, by_age: pd.Series) -> pd.Series:
    pos = _age_position(ages, by_age)
    return pd.Series(by_age.to_numpy()[pos], index=ages.index)


def _age_group_labels(ages: pd.Series, by_age: pd.DataFrame | pd.Series) -> pd.Series:
    pos = _age_position(ages, by_age)
    starts = by_age.index.get_level_values("age_start").to_numpy(dtype=float)
    ends = by_age.index.get_level_values("age_end").to_numpy(dtype=float)
    labels = np.array([f"{s:g}_to_{e:g}" for s, e in zip(starts, ends)])
    return pd.Series(labels[pos], index=ages.index)


def _value_by(frame: pd.DataFrame, column: str) -> pd.Series:
    assert "value" in frame.columns, f"Results frame has no value column: {frame.columns}"
    return frame.groupby(column)["value"].sum()


def _shared_burden_frame(
    results: dict[str, pd.DataFrame], suffix: str
) -> tuple[pd.DataFrame, str]:
    """Find the shared maternal disorder deaths or YLLs frame and its cause column."""
    names = [k for k in results if k.startswith("maternal_disorders") and k.endswith(suffix)]
    assert len(names) == 1, (
        f"Expected one shared maternal '*{suffix}' output, found {names}. "
        f"All outputs: {sorted(results)}"
    )
    frame = results[names[0]]
    cause_cols = [c for c in frame.columns if c.endswith("_cause_of_death")]
    assert len(cause_cols) == 1, f"No unique cause-of-death column in {names[0]}"
    return frame, cause_cols[0]


# --------------------------------------------------------------------------- #
# Simulation states (one sim, snapshotted after each relevant step)
# --------------------------------------------------------------------------- #
class _HDPStates:
    def __init__(self) -> None:
        self.before_hdp_step: pd.DataFrame | None = None
        self.after_hdp_step: pd.DataFrame | None = None
        self.pipelines: pd.DataFrame | None = None
        self.after_antepartum_mortality: pd.DataFrame | None = None
        self.after_mortality: pd.DataFrame | None = None
        self.results: dict[str, pd.DataFrame] = {}
        self.draw: str = ""
        self.year: int = 0
        self.burden_include: list[str] = []


@pytest.fixture(scope="module")
def hdp_states(model_spec_path: Path, sim_state_step_mapper: dict[str, int]) -> _HDPStates:
    for event in (
        SIMULATION_EVENT_NAMES.ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY,
        HDP,
        SIMULATION_EVENT_NAMES.ANTEPARTUM_MATERNAL_DISORDERS_MORTALITY,
        SIMULATION_EVENT_NAMES.MORTALITY,
    ):
        if event not in sim_state_step_mapper:
            pytest.fail(f"Event '{event}' is not in the model spec simulation_events.")

    sim = Simulation(model_spec_path)
    states = _HDPStates()
    config = sim.model_specification.configuration
    states.draw = f"draw_{config.input_data.input_draw_number}"
    states.year = int(config.time.start.year)
    try:
        states.burden_include = list(
            config.stratification.maternal_disorders_burden.include
        )
    except Exception:  # pragma: no cover - spec without the block
        states.burden_include = []

    steps_taken = 0

    def advance_through(event: str) -> None:
        nonlocal steps_taken
        n_steps = sim_state_step_mapper[event] - steps_taken
        assert n_steps >= 0, f"Cannot go back to '{event}'."
        if n_steps:
            sim.take_steps(n_steps)
        steps_taken += n_steps

    advance_through(SIMULATION_EVENT_NAMES.ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY)
    states.before_hdp_step = sim.get_population(STATE_COLUMNS)

    advance_through(HDP)
    states.after_hdp_step = sim.get_population(STATE_COLUMNS)
    states.pipelines = sim.get_population([INCIDENCE_RISK_PIPELINE, *PROBABILITY_PIPELINES])

    advance_through(SIMULATION_EVENT_NAMES.ANTEPARTUM_MATERNAL_DISORDERS_MORTALITY)
    states.after_antepartum_mortality = sim.get_population(STATE_COLUMNS)

    advance_through(SIMULATION_EVENT_NAMES.MORTALITY)
    states.after_mortality = sim.get_population(STATE_COLUMNS)
    states.results = sim.get_results()
    return states


@pytest.fixture(scope="module")
def hdp_targets(artifact: Artifact, hdp_states: _HDPStates) -> pd.DataFrame:
    """Per-age-group targets from the artifact for the configured draw."""
    draw, year = hdp_states.draw, hdp_states.year
    targets = pd.DataFrame(
        {
            "incidence": _artifact_by_age(artifact, HDP_INCIDENCE_KEY, draw, year),
            "csmr": _artifact_by_age(artifact, HDP_CSMR_KEY, draw, year),
            "birth_rate": _artifact_by_age(
                artifact, data_keys.POPULATION.BIRTH_RATE, draw, year
            ),
        }
    )
    targets = targets.dropna(subset=["birth_rate"]).fillna(0.0).sort_index()
    # Expectation 1: incidence risk per birth, clipped to [0, 1].
    targets["incidence_risk"] = (
        (targets["incidence"] / targets["birth_rate"]).fillna(0.0).clip(0.0, 1.0)
    )
    # Expectation 3: case fatality, the same for every category.
    targets["case_fatality"] = (targets["csmr"] / targets["incidence"]).fillna(0.0)
    return targets


def _eligible(pop: pd.DataFrame) -> pd.Series:
    return pop[COLUMNS.PREGNANCY_OUTCOME].isin(FULL_TERM_OUTCOMES)


# =========================================================================== #
# Contract names (no artifact needed)
# =========================================================================== #
def test_contract_column_and_event_constants() -> None:
    """The contract constants exist and carry the contract values."""
    assert getattr(COLUMNS, "MATERNAL_HYPERTENSIVE_DISORDERS", None) == HDP
    assert getattr(COLUMNS, "MATERNAL_HYPERTENSIVE_DISORDERS_SEVERITY", None) == (
        HDP_SEVERITY_COL
    )
    assert getattr(SIMULATION_EVENT_NAMES, "MATERNAL_HYPERTENSIVE_DISORDERS", None) == HDP


def test_contract_severity_values() -> None:
    """Expectation 6 (constants side): HDP_SEVERITY holds exactly the five
    contract values, and none of them says "non_severe"."""
    hdp_severity = getattr(data_values, "HDP_SEVERITY", None)
    assert hdp_severity is not None, "data_values.HDP_SEVERITY is missing."
    values = _constant_values(hdp_severity)
    assert values == set(ALL_SEVERITIES), f"HDP_SEVERITY values are {sorted(values)}."
    for value in values:
        for word in FORBIDDEN_SEVERITY_WORDS:
            assert word not in value, f"Severity value '{value}' contains '{word}'."


def test_contract_mortality_registration() -> None:
    """HDP is a maternal disorder resolved in the intrapartum pass, and it is no
    longer a residual maternal disorder cause."""
    assert HDP in data_values.MATERNAL_DISORDERS
    assert data_values.MATERNAL_DISORDER_PHASE.get(HDP) == "intrapartum"
    assert HDP not in data_values.RESIDUAL_MATERNAL_DISORDER_CAUSE_NAMES


def test_contract_artifact_key_group() -> None:
    """The new key group holds both HDP keys and is built into the artifact."""
    group = getattr(data_keys, "MATERNAL_HYPERTENSIVE_DISORDERS", None)
    assert group is not None, "data_keys.MATERNAL_HYPERTENSIVE_DISORDERS is missing."
    keys = _constant_values(group)
    assert {HDP_INCIDENCE_KEY, HDP_CSMR_KEY} <= keys, f"Key group holds {sorted(keys)}."
    assert any(g is group for g in data_keys.MAKE_ARTIFACT_KEY_GROUPS)


def test_contract_event_order(model_spec_path: Path) -> None:
    """The HDP event comes right after the abortion/miscarriage/ectopic event and
    before the antepartum mortality event, in the model spec and in
    SIMULATION_STEPS."""
    spec_events = list(ConfigTree(model_spec_path).configuration.time.simulation_events)
    for events, source in (
        (spec_events, "model_spec.yaml"),
        (list(data_values.SIMULATION_STEPS), "SIMULATION_STEPS"),
    ):
        assert HDP in events, f"'{HDP}' is not in {source}."
        ame = events.index(SIMULATION_EVENT_NAMES.ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY)
        antepartum = events.index(
            SIMULATION_EVENT_NAMES.ANTEPARTUM_MATERNAL_DISORDERS_MORTALITY
        )
        assert events.index(HDP) == ame + 1, f"'{HDP}' is not right after AME in {source}."
        assert events.index(HDP) < antepartum, f"'{HDP}' is after antepartum mortality in {source}."


# =========================================================================== #
# Expectation 1: incidence among live births and stillbirths
# =========================================================================== #
@requires_artifact
def test_incidence_risk_pipeline_matches_artifact(
    hdp_states: _HDPStates, hdp_targets: pd.DataFrame
) -> None:
    """Expectation 1 (pipeline): the incidence risk pipeline equals
    incidence_c369 / birth_rate, clipped to [0, 1], for every eligible simulant.
    This assumes no risk effect targets HDP in this iteration (none is in the plan)."""
    pop = hdp_states.after_hdp_step
    eligible = pop.index[_eligible(pop)]
    risk = hdp_states.pipelines.loc[eligible, INCIDENCE_RISK_PIPELINE].astype(float)
    expected = _map_to_ages(pop.loc[eligible, COLUMNS.MOTHER_AGE], hdp_targets["incidence_risk"])
    assert risk.between(0.0, 1.0).all(), "HDP incidence risk is outside [0, 1]."
    np.testing.assert_allclose(risk.to_numpy(), expected.to_numpy(), rtol=1e-6, atol=1e-12)


@requires_artifact
def test_incidence_among_full_term_births(
    hdp_states: _HDPStates, hdp_targets: pd.DataFrame, fuzzy_checker: FuzzyChecker
) -> None:
    """Expectation 1 (realized): per maternal age group, the share of live births
    and stillbirths with HDP matches incidence_c369 / birth_rate."""
    pop = hdp_states.after_hdp_step
    eligible = pop.loc[_eligible(pop)]
    groups = _age_group_labels(eligible[COLUMNS.MOTHER_AGE], hdp_targets)
    target = _map_to_ages(eligible[COLUMNS.MOTHER_AGE], hdp_targets["incidence_risk"])
    for label in sorted(groups.unique()):
        in_group = groups == label
        n_births = int(in_group.sum())
        n_cases = int(eligible.loc[in_group, HDP].astype(bool).sum())
        fuzzy_checker.assert_proportion(
            n_cases,
            n_births,
            float(target[in_group].iloc[0]),
            name=f"hdp_incidence_per_birth_age_{label}",
        )
    # All ages together, against the age-weighted target.
    fuzzy_checker.assert_proportion(
        int(eligible[HDP].astype(bool).sum()),
        len(eligible),
        float(target.mean()),
        name="hdp_incidence_per_birth_all_ages",
    )


# =========================================================================== #
# Partial-term pregnancies, severity column values, event timing
# =========================================================================== #
@requires_artifact
def test_partial_term_never_has_hdp(hdp_states: _HDPStates) -> None:
    """Partial-term (and invalid) pregnancies never get HDP, at any state."""
    for state_name in ("after_hdp_step", "after_mortality"):
        pop = getattr(hdp_states, state_name)
        not_eligible = pop.loc[~_eligible(pop)]
        n_bool = int(not_eligible[HDP].astype(bool).sum())
        n_severity = int((not_eligible[HDP_SEVERITY_COL] != SEVERITY_NONE).sum())
        assert n_bool == 0, f"{n_bool} non-birth pregnancies have HDP ({state_name})."
        assert n_severity == 0, (
            f"{n_severity} non-birth pregnancies have an HDP severity ({state_name})."
        )


@requires_artifact
def test_severity_values_and_consistency(hdp_states: _HDPStates) -> None:
    """Severity values come only from the contract set, and a simulant has HDP
    exactly when its severity is not "none"."""
    for state_name in ("after_hdp_step", "after_mortality"):
        pop = getattr(hdp_states, state_name)
        values = set(pop[HDP_SEVERITY_COL].astype(str).unique())
        assert values <= set(ALL_SEVERITIES), (
            f"Unexpected severity values {sorted(values - set(ALL_SEVERITIES))} ({state_name})."
        )
        has_hdp = pop[HDP].astype(bool)
        has_severity = pop[HDP_SEVERITY_COL] != SEVERITY_NONE
        n_bad = int((has_hdp != has_severity).sum())
        assert n_bad == 0, f"{n_bad} simulants have inconsistent HDP columns ({state_name})."


@requires_artifact
def test_hdp_assigned_at_hdp_step_only(hdp_states: _HDPStates) -> None:
    """HDP is decided at the HDP step: nobody has it before, and the HDP columns
    do not change afterwards."""
    before = hdp_states.before_hdp_step
    assert not before[HDP].astype(bool).any(), "HDP is set before the HDP step."
    assert (before[HDP_SEVERITY_COL] == SEVERITY_NONE).all(), (
        "HDP severity is set before the HDP step."
    )
    after_step = hdp_states.after_hdp_step
    assert after_step[HDP].astype(bool).any(), "Nobody has HDP after the HDP step."
    final = hdp_states.after_mortality
    pd.testing.assert_series_equal(
        after_step[HDP].astype(bool), final[HDP].astype(bool), check_names=False
    )
    pd.testing.assert_series_equal(
        after_step[HDP_SEVERITY_COL].astype(str),
        final[HDP_SEVERITY_COL].astype(str),
        check_names=False,
    )


# =========================================================================== #
# Expectation 2: severity shares
# =========================================================================== #
@requires_artifact
def test_severity_probability_pipelines_are_dummy_values(hdp_states: _HDPStates) -> None:
    """Expectation 2 (pipelines): each conditional severity probability is 0.5."""
    for pipeline in PROBABILITY_PIPELINES:
        values = hdp_states.pipelines[pipeline].astype(float)
        np.testing.assert_allclose(
            values.to_numpy(), DUMMY_CONDITIONAL_PROBABILITY, rtol=0, atol=1e-12,
            err_msg=f"{pipeline} is not {DUMMY_CONDITIONAL_PROBABILITY}.",
        )


@requires_artifact
def test_severity_shares(hdp_states: _HDPStates, fuzzy_checker: FuzzyChecker) -> None:
    """Expectation 2 (realized): shares of HDP cases by most severe category are
    0.5 / 0.25 / 0.125 / 0.125, the inclusive levels are 1 / 0.5 / 0.25 / 0.125,
    and each inclusive level is half of the level below it."""
    pop = hdp_states.after_hdp_step
    cases = pop.loc[_eligible(pop) & pop[HDP].astype(bool), HDP_SEVERITY_COL]
    n_cases = len(cases)
    assert n_cases > 0, "No HDP cases to check severity shares on."
    assert (cases != SEVERITY_NONE).all(), "Some HDP cases have severity 'none'."

    for severity, share in EXCLUSIVE_SHARES.items():
        fuzzy_checker.assert_proportion(
            int((cases == severity).sum()), n_cases, share,
            name=f"hdp_exclusive_share_{severity}",
        )

    inclusive_counts = {
        severity: int(cases.isin(CASE_SEVERITIES[i:]).sum())
        for i, severity in enumerate(CASE_SEVERITIES)
    }
    assert inclusive_counts[GESTATIONAL_HYPERTENSION] == n_cases
    for severity in CASE_SEVERITIES[1:]:
        fuzzy_checker.assert_proportion(
            inclusive_counts[severity], n_cases, INCLUSIVE_SHARES[severity],
            name=f"hdp_inclusive_share_{severity}",
        )
    for lower, higher in zip(CASE_SEVERITIES[:-1], CASE_SEVERITIES[1:]):
        fuzzy_checker.assert_proportion(
            inclusive_counts[higher], inclusive_counts[lower], DUMMY_CONDITIONAL_PROBABILITY,
            name=f"hdp_inclusive_halving_{higher}_given_{lower}",
        )


# =========================================================================== #
# Expectation 4: timing of HDP deaths and one cause of death per parent
# =========================================================================== #
@requires_artifact
def test_no_hdp_death_before_mortality_step(hdp_states: _HDPStates) -> None:
    """Expectation 4: after antepartum_maternal_disorders_mortality nobody has
    died of HDP, and every HDP case is still alive."""
    pop = hdp_states.after_antepartum_mortality
    n_hdp_deaths = int((pop[COLUMNS.MOTHER_CAUSE_OF_DEATH] == HDP).sum())
    assert n_hdp_deaths == 0, f"{n_hdp_deaths} HDP deaths before the mortality step."
    hdp_cases = pop[HDP].astype(bool)
    n_dead_cases = int((hdp_cases & ~pop[COLUMNS.MOTHER_ALIVE].astype(bool)).sum())
    assert n_dead_cases == 0, (
        f"{n_dead_cases} HDP cases died at antepartum_maternal_disorders_mortality."
    )
    # Between the HDP step and the antepartum pass, is_alive of HDP cases is unchanged.
    before = hdp_states.after_hdp_step
    cases_idx = before.index[before[HDP].astype(bool)]
    pd.testing.assert_series_equal(
        before.loc[cases_idx, COLUMNS.MOTHER_ALIVE].astype(bool),
        pop.loc[cases_idx, COLUMNS.MOTHER_ALIVE].astype(bool),
        check_names=False,
    )


@requires_artifact
def test_cause_of_death_values(hdp_states: _HDPStates) -> None:
    """Expectation 4: each parent has at most one cause of death, HDP deaths use
    the contract cause_of_death value, and only HDP cases die of HDP."""
    antepartum = hdp_states.after_antepartum_mortality
    final = hdp_states.after_mortality
    alive = final[COLUMNS.MOTHER_ALIVE].astype(bool)
    cause = final[COLUMNS.MOTHER_CAUSE_OF_DEATH].astype(str)

    assert (cause[alive] == NOT_DEAD).all(), "Living parents have a cause of death."
    assert (cause[~alive] != NOT_DEAD).all(), "Dead parents have no cause of death."
    allowed = set(data_values.MATERNAL_DISORDERS) | {NOT_DEAD}
    assert set(cause.unique()) <= allowed, (
        f"Unexpected causes of death {sorted(set(cause.unique()) - allowed)}."
    )

    # Parents who died in the antepartum pass keep that one cause of death.
    dead_early = antepartum.index[~antepartum[COLUMNS.MOTHER_ALIVE].astype(bool)]
    pd.testing.assert_series_equal(
        antepartum.loc[dead_early, COLUMNS.MOTHER_CAUSE_OF_DEATH].astype(str),
        cause.loc[dead_early],
        check_names=False,
    )

    hdp_dead = final.index[cause == HDP]
    assert final.loc[hdp_dead, HDP].astype(bool).all(), "Someone died of HDP without HDP."
    assert final.loc[hdp_dead, COLUMNS.PREGNANCY_OUTCOME].isin(FULL_TERM_OUTCOMES).all()


# =========================================================================== #
# Expectation 3: case fatality
# =========================================================================== #
@requires_artifact
def test_hdp_case_fatality_by_category(
    hdp_states: _HDPStates, hdp_targets: pd.DataFrame, fuzzy_checker: FuzzyChecker
) -> None:
    """Expectation 3: in every category, the share of HDP cases who die of HDP
    matches csmr_c369 / incidence_c369 for the cases' age mix. Inclusive-level
    deaths halve."""
    pop = hdp_states.after_mortality
    cases = pop.loc[pop[HDP].astype(bool)].copy()
    cases["cfr"] = _map_to_ages(cases[COLUMNS.MOTHER_AGE], hdp_targets["case_fatality"])
    cases["died_of_hdp"] = cases[COLUMNS.MOTHER_CAUSE_OF_DEATH] == HDP

    assert cases["cfr"].between(0.0, 1.0).all(), "HDP case fatality is outside [0, 1]."
    expected_deaths = float(cases["cfr"].sum())
    if expected_deaths >= 10:
        assert cases["died_of_hdp"].any(), (
            f"No HDP deaths, but {expected_deaths:.1f} were expected."
        )

    fuzzy_checker.assert_proportion(
        int(cases["died_of_hdp"].sum()), len(cases), float(cases["cfr"].mean()),
        name="hdp_case_fatality_all_categories",
    )
    for severity in CASE_SEVERITIES:
        in_category = cases[HDP_SEVERITY_COL] == severity
        if not in_category.any():
            continue
        fuzzy_checker.assert_proportion(
            int(cases.loc[in_category, "died_of_hdp"].sum()),
            int(in_category.sum()),
            float(cases.loc[in_category, "cfr"].mean()),
            name=f"hdp_case_fatality_{severity}",
        )

    deaths = cases.loc[cases["died_of_hdp"], HDP_SEVERITY_COL]
    if len(deaths) > 0:
        for i, severity in enumerate(CASE_SEVERITIES[1:], start=1):
            fuzzy_checker.assert_proportion(
                int(deaths.isin(CASE_SEVERITIES[i:]).sum()), len(deaths),
                INCLUSIVE_SHARES[severity],
                name=f"hdp_inclusive_death_share_{severity}",
            )


# =========================================================================== #
# Expectations 6 and 7: observer outputs
# =========================================================================== #
@requires_artifact
def test_observer_output_names(hdp_states: _HDPStates) -> None:
    """The three HDP outputs exist with a severity stratification. There is no
    HDP YLD output."""
    results = hdp_states.results
    for name in (HDP_COUNTS, HDP_DEATHS, HDP_YLLS):
        assert name in results, f"Missing output '{name}'. Outputs: {sorted(results)}"
        assert HDP_SEVERITY_COL in results[name].columns, (
            f"'{name}' is not stratified by '{HDP_SEVERITY_COL}'."
        )
    assert HDP_YLDS not in results, f"'{HDP_YLDS}' must not be an output."


@requires_artifact
def test_observer_severity_categories(hdp_states: _HDPStates) -> None:
    """Expectation 6: output category values are exactly the four case
    categories. "none" is excluded and "non_severe" never appears."""
    results = hdp_states.results
    for name in (HDP_COUNTS, HDP_DEATHS, HDP_YLLS):
        values = set(results[name][HDP_SEVERITY_COL].astype(str).unique())
        if name == HDP_COUNTS:
            assert values == set(CASE_SEVERITIES), f"'{name}' categories are {sorted(values)}."
        else:
            assert values <= set(CASE_SEVERITIES), f"'{name}' categories are {sorted(values)}."
        for value in values:
            for word in FORBIDDEN_SEVERITY_WORDS:
                assert word not in value, f"'{name}' has category '{value}'."


@requires_artifact
def test_observer_counts_match_state_table(hdp_states: _HDPStates) -> None:
    """HDP counts by severity equal the HDP cases in the state table."""
    pop = hdp_states.after_mortality
    expected = (
        pop.loc[pop[HDP].astype(bool), HDP_SEVERITY_COL].astype(str).value_counts()
        .reindex(CASE_SEVERITIES, fill_value=0).astype(float)
    )
    observed = _value_by(hdp_states.results[HDP_COUNTS], HDP_SEVERITY_COL)
    observed.index = observed.index.astype(str)
    observed = observed.reindex(CASE_SEVERITIES, fill_value=0.0).astype(float)
    pd.testing.assert_series_equal(observed, expected, check_names=False)


@requires_artifact
@pytest.mark.parametrize("measure", ["deaths", "ylls"])
def test_hdp_burden_matches_shared_burden(hdp_states: _HDPStates, measure: str) -> None:
    """Expectation 7: summed over severity, HDP deaths (YLLs) equal the HDP row
    of the shared disorder deaths (YLLs), overall and within each shared
    stratum. Both also equal the state table."""
    results = hdp_states.results
    hdp_frame = results[HDP_DEATHS if measure == "deaths" else HDP_YLLS]
    shared, cause_col = _shared_burden_frame(results, f"_disorder_{measure}")
    shared_hdp = shared.loc[shared[cause_col].astype(str) == HDP]

    pop = hdp_states.after_mortality
    died_of_hdp = pop[COLUMNS.MOTHER_CAUSE_OF_DEATH] == HDP
    state_total = (
        float(died_of_hdp.sum())
        if measure == "deaths"
        else float(pop.loc[died_of_hdp, COLUMNS.MOTHER_YEARS_OF_LIFE_LOST].sum())
    )

    hdp_total = float(hdp_frame["value"].sum())
    shared_total = float(shared_hdp["value"].sum())
    assert np.isclose(hdp_total, shared_total, rtol=1e-9, atol=1e-9), (
        f"HDP {measure} {hdp_total} != shared HDP row {shared_total}."
    )
    assert np.isclose(hdp_total, state_total, rtol=1e-9, atol=1e-9), (
        f"HDP {measure} {hdp_total} != state table {state_total}."
    )

    strata = [
        c for c in hdp_states.burden_include
        if c in hdp_frame.columns and c in shared_hdp.columns
    ]
    if strata:
        by_hdp = hdp_frame.groupby(strata)["value"].sum()
        by_shared = shared_hdp.groupby(strata)["value"].sum()
        by_hdp, by_shared = by_hdp.align(by_shared, fill_value=0.0)
        np.testing.assert_allclose(by_hdp.to_numpy(), by_shared.to_numpy(), atol=1e-9)

    # By severity, HDP deaths (YLLs) equal the state table.
    dead = pop.loc[died_of_hdp]
    by_severity = dead.groupby(dead[HDP_SEVERITY_COL].astype(str))
    if measure == "deaths":
        expected = by_severity.size()
    else:
        expected = by_severity[COLUMNS.MOTHER_YEARS_OF_LIFE_LOST].sum()
    expected = expected.reindex(CASE_SEVERITIES, fill_value=0).astype(float)
    observed = _value_by(hdp_frame, HDP_SEVERITY_COL)
    observed.index = observed.index.astype(str)
    observed = observed.reindex(CASE_SEVERITIES, fill_value=0.0).astype(float)
    np.testing.assert_allclose(observed.to_numpy(), expected.to_numpy(), rtol=1e-9, atol=1e-9)


# =========================================================================== #
# Expectation 5: residual maternal disorders CSMR (artifact check)
# =========================================================================== #
@requires_artifact
def test_residual_csmr_excludes_hdp(artifact: Artifact, model_spec_path: Path) -> None:
    """Expectation 5: the residual CSMR no longer holds the cause 369 term.

    The artifact does not hold the residual components one by one, so this checks
    the parent identity instead. If the residual excludes c369:
        residual + c369 + c368 + c370 + c367 + AME = c366  (gap about 0)
    If the residual still holds c369, the gap is about c369. The check fails when
    the gap is half of c369 or more. It assumes the modeled causes plus the
    residual list cover GBD maternal disorders (c366) once each.
    """
    config = ConfigTree(model_spec_path).configuration
    draw = f"draw_{config.input_data.input_draw_number}"
    year = int(config.time.start.year)
    keys = {
        "maternal_disorders": data_keys.MATERNAL_DISORDERS.CSMR,
        "residual": data_keys.RESIDUAL_MATERNAL_DISORDERS.CSMR,
        "hdp": HDP_CSMR_KEY,
        "sepsis": data_keys.MATERNAL_SEPSIS.CSMR,
        "obstructed_labor": data_keys.OBSTRUCTED_LABOR.CSMR,
        "hemorrhage": data_keys.MATERNAL_HEMORRHAGE.CSMR,
        "ame": data_keys.ABORTION_MISCARRIAGE_ECTOPIC_PREGNANCY.CSMR,
    }
    available = {str(k) for k in artifact.keys}
    missing = [key for key in keys.values() if key not in available]
    assert not missing, f"Artifact is missing keys {missing}."

    csmr = pd.DataFrame(
        {name: _artifact_by_age(artifact, key, draw, year) for name, key in keys.items()}
    ).fillna(0.0)
    components = [c for c in csmr.columns if c != "maternal_disorders"]
    gap = csmr[components].sum(axis=1) - csmr["maternal_disorders"]
    has_hdp = csmr["hdp"] > 0
    assert has_hdp.any(), "Cause 369 CSMR is zero at every age."
    bad = gap[has_hdp].abs() >= 0.5 * csmr.loc[has_hdp, "hdp"]
    assert not bad.any(), (
        "Residual CSMR does not look like it excludes cause 369 at ages "
        f"{list(gap[has_hdp][bad].index)}:\n"
        f"{pd.DataFrame({'gap': gap, 'hdp_csmr': csmr['hdp']})[has_hdp][bad]}"
    )


@requires_artifact
def test_hdp_artifact_values_are_valid(artifact: Artifact, model_spec_path: Path) -> None:
    """The two HDP keys are non-negative, and csmr / incidence is a probability
    where incidence is positive. Case fatality must be a probability."""
    config = ConfigTree(model_spec_path).configuration
    draw = f"draw_{config.input_data.input_draw_number}"
    year = int(config.time.start.year)
    incidence = _artifact_by_age(artifact, HDP_INCIDENCE_KEY, draw, year)
    csmr = _artifact_by_age(artifact, HDP_CSMR_KEY, draw, year)
    assert (incidence >= 0).all() and (csmr >= 0).all()
    incidence, csmr = incidence.align(csmr, fill_value=0.0)
    positive = incidence > 0
    assert ((csmr[positive] / incidence[positive]) <= 1.0).all(), "csmr / incidence > 1."
