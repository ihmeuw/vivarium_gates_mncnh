# Iteration plan (contract): MIC-7928 — HDP cause model, dummy values

Repo / worktree: /home/hjafari/repos/vivarium_gates_mncnh-mic-7928
Branch: hjafari/mic-7928/hdp-dummy-model (base origin/main d9691b7)
Env: /home/hjafari/repos/vivarium_gates_mncnh-mic-7928/.venv (uv; `. .venv/bin/activate`)
Research source: vivarium_research PR #1989 at b89cdf1,
  docs/source/models/causes/maternal_disorders/gbd_2021_mncnh/hypertensive_disorders_of_pregnancy.rst
Agreed deviation from the research docs: HDP death is resolved in the shared intrapartum `mortality`
step (not in the pregnancy component). Incidence/severity are decided in the pregnancy band.

## Names (the contract)
- Disorder name / bool column / simulation event / cause_of_death value: `maternal_hypertensive_disorders`
  (GBD cause 369 name). Constant: `COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS`,
  `SIMULATION_EVENT_NAMES.MATERNAL_HYPERTENSIVE_DISORDERS`.
- Severity column: `maternal_hypertensive_disorders_severity` (`COLUMNS.MATERNAL_HYPERTENSIVE_DISORDERS_SEVERITY`)
  values (constants namedtuple `HDP_SEVERITY`): `none`, `gestational_hypertension`, `pre_eclampsia`,
  `severe_pre_eclampsia`, `eclampsia`. "pre_eclampsia" = pre-eclampsia that never became severe.
  The words "non_severe"/"non-severe" must not appear in any output value.
- Pipelines:
  - `maternal_hypertensive_disorders.incidence_risk` (RiskAffected via MaternalDisorder base; = incidence_c369 / birth_rate; clip to [0,1])
  - `maternal_hypertensive_disorders.probability_pre_eclampsia` (0.5, clip [0,1])
  - `maternal_hypertensive_disorders.probability_severe_pre_eclampsia` (0.5, clip [0,1])
  - `maternal_hypertensive_disorders.probability_eclampsia` (0.5, clip [0,1])
- Artifact keys (new key group `MATERNAL_HYPERTENSIVE_DISORDERS` in data_keys, in MAKE_ARTIFACT_KEY_GROUPS):
  - `cause.maternal_hypertensive_disorders.incidence_rate` (load_standard_data)
  - `cause.maternal_hypertensive_disorders.cause_specific_mortality_rate` (load_standard_data)
- Changed artifact keys: remove `"maternal_hypertensive_disorders"` from
  `RESIDUAL_MATERNAL_DISORDER_CAUSE_NAMES` -> changes `cause.residual_maternal_disorders.cause_specific_mortality_rate`
  and `cause.residual_maternal_disorders.yld_rate`.
- Dummy probabilities: constants in constants/data_values.py (not artifact keys), all 0.5.
- Event order: `maternal_hypertensive_disorders` immediately after `abortion_miscarriage_ectopic_pregnancy`,
  before `antepartum_maternal_disorders_mortality` (SIMULATION_STEPS, model_spec.yaml simulation_events,
  tests/conftest.py if it lists events).
- Mortality: add to `MATERNAL_DISORDERS`; `MATERNAL_DISORDER_PHASE["maternal_hypertensive_disorders"] = "intrapartum"`
  (phase = which mortality pass, not when incidence happens; add comment). CFR via existing generic loader
  csmr/incidence -> same CFR for every category.
- Eligibility: live births and stillbirths only.
- Observers (MaternalDisordersBurdenObserver):
  - register stratification `maternal_hypertensive_disorders_severity` (categories: 4 case values + none; exclude none)
  - `maternal_hypertensive_disorders_counts` stratified by severity (plus usual include/exclude)
  - NEW `maternal_hypertensive_disorders_deaths` and `maternal_hypertensive_disorders_ylls`: pop_filter
    cause_of_death == "maternal_hypertensive_disorders", same include/exclude + severity, observed at `mortality` step
  - NO `maternal_hypertensive_disorders_ylds`
  - HDP deaths/YLLs also still appear in the shared `..._disorder_deaths` / `..._disorder_ylls` under cause_of_death.

## Quantitative expectations
Per age group and draw, among live births + stillbirths:
1. P(any HDP) = incidence_c369 / birth_rate (per pregnancy: = GBD incidence / pregnancy incidence rate).
2. Given HDP, shares by most severe category: GH 0.5, PE 0.25, severe 0.125, eclampsia 0.125.
   Inclusive levels (level + all more severe) halve: 1, 0.5, 0.25, 0.125.
3. Every HDP case dies of HDP with probability csmr_c369 / incidence_c369 regardless of category
   (deaths per pregnancy = GBD CSMR / pregnancy incidence rate; inclusive-level deaths halve).
4. No HDP death before the `mortality` step; is_alive unchanged by HDP at antepartum_maternal_disorders_mortality;
   each parent at most one cause of death.
5. Residual CSMR and YLD rate = previous values minus cause 369 terms.
6. Output category values exactly gestational_hypertension, pre_eclampsia, severe_pre_eclampsia, eclampsia.
7. Sum over severity of maternal_hypertensive_disorders_deaths (and _ylls) = HDP row of shared disorder_deaths (_ylls).
Partial-term pregnancies never get HDP.

## Non-goals
HDP YLDs; category-specific CFRs or real severity splits; onset timing (research #2001); interventions on HDP;
research doc updates; results notebooks.

## Prerequisites
Artifact rebuild on the cluster (user gate). No framework change.
