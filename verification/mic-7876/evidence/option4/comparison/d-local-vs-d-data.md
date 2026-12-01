# Generated data comparison: d-local against d

Mode: strict. Result: FAIL (exit status 1).

## 1. Generated files

- DIFFERENT `caps`: 17922 of 58928 values differ; largest absolute difference 1.39, largest relative difference 0.00219
- DIFFERENT `paf`: 7 of 240 values differ; largest absolute difference 1.4e-11, largest relative difference 1.68e-11
- DIFFERENT `paf_preterm`: 6 of 240 values differ; largest absolute difference 5.96e-12, largest relative difference 6.21e-12
- PASS `preterm_prevalence`: equal (40 rows, 5 columns)
- DIFFERENT `stillbirth_rrs`: 43766 of 756000 values differ; largest absolute difference 8.88e-16, largest relative difference 8.6e-16

## 2. Artifact

- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.relative_risk`: 500 of 725000 values differ; largest absolute difference 3.55e-05, largest relative difference 6.15e-08
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.relative_risk_interpolator`: DataFrame.iloc[:, 1] (column name="draw_1") are different DataFrame.iloc[:, 1] (column name="draw_1") values are different (2.0 %) [index]: [(Female, 0.0, 0.01917808, 2023, 2024), (Female, 0.01917808, 0.07671233, 2023, 2024), (Female, 0.07671233, 0.5, 2023, 2024), (Female, 0.5, 1.0, 2023, 2024), ...
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.population_attributable_fraction`: 7 of 160 values differ; largest absolute difference 1.4e-11, largest relative difference 1.68e-11
- DIFFERENT `cause.neonatal_preterm_birth.population_attributable_fraction`: 6 of 160 values differ; largest absolute difference 5.96e-12, largest relative difference 6.21e-12
- DIFFERENT `intervention.iv_iron.stillbirth_relative_risk`: 14777 of 250000 values differ; largest absolute difference 8.88e-16, largest relative difference 6.35e-16
- DIFFERENT `total`: 141 keys in both artifacts, 5 differ

## 3. Reference: d-local against /mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/artifacts/emotive_with_live_hemoglobin_sd/ethiopia.hdf

- DIFFERENT `population.scaling_factor`: 275 of 12500 values differ; largest absolute difference 1.11e-16, largest relative difference 3.66e-16
- DIFFERENT `population.birth_rate`: 488 of 12500 values differ; largest absolute difference 5.55e-17, largest relative difference 4.16e-16
- DIFFERENT `covariate.age_specific_fertility_rate.estimate`: 506 of 12500 values differ; largest absolute difference 5.55e-17, largest relative difference 3.82e-16
- DIFFERENT `covariate.stillbirth_24_weeks_to_live_birth_ratio.estimate`: 5 of 250 values differ; largest absolute difference 6.94e-18, largest relative difference 2.15e-16
- DIFFERENT `covariate.pregnancy_incidence_rate.estimate`: 227 of 12500 values differ; largest absolute difference 1.11e-16, largest relative difference 3.35e-16
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.birth_exposure`: 17429 of 29000 values differ; largest absolute difference 5.55e-17, largest relative difference 7.68e-16
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.exposure`: 8669 of 725000 values differ; largest absolute difference 8.33e-17, largest relative difference 5.89e-16
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.relative_risk_interpolator`: DataFrame.iloc[:, 0] (column name="draw_0") are different DataFrame.iloc[:, 0] (column name="draw_0") values are different (100.0 %) [index]: [(Female, 0.0, 0.01917808, 2023, 2024), (Female, 0.01917808, 0.07671233, 2023, 2024), (Female, 0.07671233, 0.5, 2023, 2024), (Female, 0.5, 1.0, 2023, 2024)...
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.population_attributable_fraction`: 42 of 160 values differ; largest absolute difference 3.39e-10, largest relative difference 4.03e-10
- DIFFERENT `covariate.antenatal_care_1_visit_coverage_proportion.estimate`: 3 of 250 values differ; largest absolute difference 1.11e-16, largest relative difference 1.66e-16
- DIFFERENT `covariate.antenatal_care_4_visits_coverage_proportion.estimate`: 13 of 250 values differ; largest absolute difference 1.11e-16, largest relative difference 2.19e-16
- DIFFERENT `cause.maternal_hemorrhage.postpartum_fraction`: 458 of 2250 values differ; largest absolute difference 1.11e-16, largest relative difference 2.21e-16
- DIFFERENT `cause.postpartum_hemorrhage.incidence_risk`: 719 of 12500 values differ; largest absolute difference 1.67e-16, largest relative difference 5.93e-16
- DIFFERENT `cause.postpartum_hemorrhage.incidence_risk_300ml`: 688 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 6.83e-16
- DIFFERENT `cause.residual_maternal_disorders.cause_specific_mortality_rate`: 113 of 12500 values differ; largest absolute difference 5.42e-20, largest relative difference 2.92e-16
- DIFFERENT `cause.residual_maternal_disorders.yld_rate`: 63 of 12500 values differ; largest absolute difference 2.17e-19, largest relative difference 2.62e-16
- DIFFERENT `cause.neonatal_preterm_birth.population_attributable_fraction`: 30 of 160 values differ; largest absolute difference 1.57e-10, largest relative difference 1.64e-10
- DIFFERENT `cause.neonatal_preterm_birth.prevalence`: 213 of 1000 values differ; largest absolute difference 5.55e-17, largest relative difference 3.09e-16
- DIFFERENT `intervention.no_cpap_risk.relative_risk`: 188 of 12500 values differ; largest absolute difference 6.66e-16, largest relative difference 3.9e-16
- DIFFERENT `intervention.no_cpap_risk.population_attributable_fraction`: 136 of 12500 values differ; largest absolute difference 2.22e-16, largest relative difference 1.03e-15
- DIFFERENT `intervention.no_acs_risk.relative_risk`: 204 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 4.13e-16
- DIFFERENT `intervention.no_acs_risk.population_attributable_fraction`: 228 of 12500 values differ; largest absolute difference 3.33e-16, largest relative difference 1.39e-15
- DIFFERENT `intervention.no_antibiotics_risk.relative_risk`: 184 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 3.84e-16
- DIFFERENT `intervention.no_antibiotics_risk.population_attributable_fraction`: 100 of 12500 values differ; largest absolute difference 3.89e-16, largest relative difference 6.4e-15
- DIFFERENT `intervention.no_probiotics_risk.relative_risk`: 260 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 3.82e-16
- DIFFERENT `intervention.no_probiotics_risk.population_attributable_fraction`: 207 of 12500 values differ; largest absolute difference 5.55e-16, largest relative difference 6.52e-15
- DIFFERENT `intervention.no_azithromycin_risk.relative_risk`: 3000 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 2.87e-16
- DIFFERENT `intervention.no_azithromycin_risk.population_attributable_fraction`: 368 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 1.21e-15
- DIFFERENT `intervention.no_misoprostol_risk.relative_risk`: 2600 of 12500 values differ; largest absolute difference 6.66e-16, largest relative difference 4.27e-16
- DIFFERENT `intervention.no_misoprostol_risk.population_attributable_fraction`: 2600 of 12500 values differ; largest absolute difference 2.78e-16, largest relative difference 1.16e-15
- DIFFERENT `intervention.emotive.relative_risk_500ml_given_300ml`: 3650 of 12500 values differ; largest absolute difference 2.22e-16, largest relative difference 2.59e-16
- DIFFERENT `intervention.emotive.relative_risk_1l_given_500ml`: 3500 of 12500 values differ; largest absolute difference 2.22e-16, largest relative difference 2.96e-16
- DIFFERENT `risk_factor.multiple_micronutrient_supplementation.stillbirth_rr`: 74 of 250 values differ; largest absolute difference 2.22e-16, largest relative difference 2.43e-16
- DIFFERENT `cause.postpartum_depression.incidence_risk`: 550 of 12500 values differ; largest absolute difference 2.78e-17, largest relative difference 3.32e-16
- DIFFERENT `cause.postpartum_depression.case_duration`: 50 of 12500 values differ; largest absolute difference 1.11e-16, largest relative difference 1.73e-16
- DIFFERENT `cause.postpartum_depression.disability_weight`: 1650 of 50000 values differ; largest absolute difference 1.11e-16, largest relative difference 2.71e-16
- DIFFERENT `risk_factor.hemoglobin.exposure`: 3162 of 6250 values differ; largest absolute difference 8.53e-14, largest relative difference 7.24e-16
- DIFFERENT `risk_factor.hemoglobin.exposure_standard_deviation`: 3068 of 6250 values differ; largest absolute difference 1.78e-14, largest relative difference 8.86e-16
- DIFFERENT `risk_factor.non_pregnant_hemoglobin.exposure`: 3088 of 6250 values differ; largest absolute difference 8.53e-14, largest relative difference 7.47e-16
- DIFFERENT `intervention.iv_iron.stillbirth_relative_risk`: 64853 of 250000 values differ; largest absolute difference 1.33e-15, largest relative difference 6.91e-16
- DIFFERENT `total`: 141 keys in both artifacts, 40 differ

## 3. Reference: d against /mnt/team/simulation_science/pub/models/vivarium_gates_mncnh/artifacts/emotive_with_live_hemoglobin_sd/ethiopia.hdf

- DIFFERENT `population.scaling_factor`: 275 of 12500 values differ; largest absolute difference 1.11e-16, largest relative difference 3.66e-16
- DIFFERENT `population.birth_rate`: 488 of 12500 values differ; largest absolute difference 5.55e-17, largest relative difference 4.16e-16
- DIFFERENT `covariate.age_specific_fertility_rate.estimate`: 506 of 12500 values differ; largest absolute difference 5.55e-17, largest relative difference 3.82e-16
- DIFFERENT `covariate.stillbirth_24_weeks_to_live_birth_ratio.estimate`: 5 of 250 values differ; largest absolute difference 6.94e-18, largest relative difference 2.15e-16
- DIFFERENT `covariate.pregnancy_incidence_rate.estimate`: 227 of 12500 values differ; largest absolute difference 1.11e-16, largest relative difference 3.35e-16
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.birth_exposure`: 17429 of 29000 values differ; largest absolute difference 5.55e-17, largest relative difference 7.68e-16
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.exposure`: 8669 of 725000 values differ; largest absolute difference 8.33e-17, largest relative difference 5.89e-16
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.relative_risk`: 500 of 725000 values differ; largest absolute difference 3.55e-05, largest relative difference 6.15e-08
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.relative_risk_interpolator`: DataFrame.iloc[:, 0] (column name="draw_0") are different DataFrame.iloc[:, 0] (column name="draw_0") values are different (100.0 %) [index]: [(Female, 0.0, 0.01917808, 2023, 2024), (Female, 0.01917808, 0.07671233, 2023, 2024), (Female, 0.07671233, 0.5, 2023, 2024), (Female, 0.5, 1.0, 2023, 2024)...
- DIFFERENT `risk_factor.low_birth_weight_and_short_gestation.population_attributable_fraction`: 42 of 160 values differ; largest absolute difference 3.39e-10, largest relative difference 4.03e-10
- DIFFERENT `covariate.antenatal_care_1_visit_coverage_proportion.estimate`: 3 of 250 values differ; largest absolute difference 1.11e-16, largest relative difference 1.66e-16
- DIFFERENT `covariate.antenatal_care_4_visits_coverage_proportion.estimate`: 13 of 250 values differ; largest absolute difference 1.11e-16, largest relative difference 2.19e-16
- DIFFERENT `cause.maternal_hemorrhage.postpartum_fraction`: 458 of 2250 values differ; largest absolute difference 1.11e-16, largest relative difference 2.21e-16
- DIFFERENT `cause.postpartum_hemorrhage.incidence_risk`: 719 of 12500 values differ; largest absolute difference 1.67e-16, largest relative difference 5.93e-16
- DIFFERENT `cause.postpartum_hemorrhage.incidence_risk_300ml`: 688 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 6.83e-16
- DIFFERENT `cause.residual_maternal_disorders.cause_specific_mortality_rate`: 113 of 12500 values differ; largest absolute difference 5.42e-20, largest relative difference 2.92e-16
- DIFFERENT `cause.residual_maternal_disorders.yld_rate`: 63 of 12500 values differ; largest absolute difference 2.17e-19, largest relative difference 2.62e-16
- DIFFERENT `cause.neonatal_preterm_birth.population_attributable_fraction`: 31 of 160 values differ; largest absolute difference 1.57e-10, largest relative difference 1.64e-10
- DIFFERENT `cause.neonatal_preterm_birth.prevalence`: 213 of 1000 values differ; largest absolute difference 5.55e-17, largest relative difference 3.09e-16
- DIFFERENT `intervention.no_cpap_risk.relative_risk`: 188 of 12500 values differ; largest absolute difference 6.66e-16, largest relative difference 3.9e-16
- DIFFERENT `intervention.no_cpap_risk.population_attributable_fraction`: 136 of 12500 values differ; largest absolute difference 2.22e-16, largest relative difference 1.03e-15
- DIFFERENT `intervention.no_acs_risk.relative_risk`: 204 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 4.13e-16
- DIFFERENT `intervention.no_acs_risk.population_attributable_fraction`: 228 of 12500 values differ; largest absolute difference 3.33e-16, largest relative difference 1.39e-15
- DIFFERENT `intervention.no_antibiotics_risk.relative_risk`: 184 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 3.84e-16
- DIFFERENT `intervention.no_antibiotics_risk.population_attributable_fraction`: 100 of 12500 values differ; largest absolute difference 3.89e-16, largest relative difference 6.4e-15
- DIFFERENT `intervention.no_probiotics_risk.relative_risk`: 260 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 3.82e-16
- DIFFERENT `intervention.no_probiotics_risk.population_attributable_fraction`: 207 of 12500 values differ; largest absolute difference 5.55e-16, largest relative difference 6.52e-15
- DIFFERENT `intervention.no_azithromycin_risk.relative_risk`: 3000 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 2.87e-16
- DIFFERENT `intervention.no_azithromycin_risk.population_attributable_fraction`: 368 of 12500 values differ; largest absolute difference 4.44e-16, largest relative difference 1.21e-15
- DIFFERENT `intervention.no_misoprostol_risk.relative_risk`: 2600 of 12500 values differ; largest absolute difference 6.66e-16, largest relative difference 4.27e-16
- DIFFERENT `intervention.no_misoprostol_risk.population_attributable_fraction`: 2600 of 12500 values differ; largest absolute difference 2.78e-16, largest relative difference 1.16e-15
- DIFFERENT `intervention.emotive.relative_risk_500ml_given_300ml`: 3650 of 12500 values differ; largest absolute difference 2.22e-16, largest relative difference 2.59e-16
- DIFFERENT `intervention.emotive.relative_risk_1l_given_500ml`: 3500 of 12500 values differ; largest absolute difference 2.22e-16, largest relative difference 2.96e-16
- DIFFERENT `risk_factor.multiple_micronutrient_supplementation.stillbirth_rr`: 74 of 250 values differ; largest absolute difference 2.22e-16, largest relative difference 2.43e-16
- DIFFERENT `cause.postpartum_depression.incidence_risk`: 550 of 12500 values differ; largest absolute difference 2.78e-17, largest relative difference 3.32e-16
- DIFFERENT `cause.postpartum_depression.case_duration`: 50 of 12500 values differ; largest absolute difference 1.11e-16, largest relative difference 1.73e-16
- DIFFERENT `cause.postpartum_depression.disability_weight`: 1650 of 50000 values differ; largest absolute difference 1.11e-16, largest relative difference 2.71e-16
- DIFFERENT `risk_factor.hemoglobin.exposure`: 3162 of 6250 values differ; largest absolute difference 8.53e-14, largest relative difference 7.24e-16
- DIFFERENT `risk_factor.hemoglobin.exposure_standard_deviation`: 3068 of 6250 values differ; largest absolute difference 1.78e-14, largest relative difference 8.86e-16
- DIFFERENT `risk_factor.non_pregnant_hemoglobin.exposure`: 3088 of 6250 values differ; largest absolute difference 8.53e-14, largest relative difference 7.47e-16
- DIFFERENT `intervention.iv_iron.stillbirth_relative_risk`: 67869 of 250000 values differ; largest absolute difference 1.33e-15, largest relative difference 6.91e-16
- DIFFERENT `total`: 141 keys in both artifacts, 41 differ
