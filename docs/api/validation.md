# Validation

The entry points, the report object they return, and the exceptions they raise.

## Entry points

::: mismap_qc.validation.qc

::: mismap_qc.validation.assert_qc

## Threshold rules

`qc()`, `assert_qc()` and `MismapReport.check()` take thresholds as a dict of rule name to value, for example `{"min_sample_completeness": 0.6}`. Thresholds are inclusive: a value exactly at the threshold passes. "Completeness" is the share of features detected in a sample.

| Rule | Default severity | Fails when | Needs |
|---|---|---|---|
| `min_sample_completeness` | error | the least complete sample is below the threshold | `completeness` |
| `min_features_detected` | error | fewer features than the threshold are detected in at least one sample | `completeness` |
| `max_feature_missing_rate` | warning | some feature is missing in a larger share of samples than the threshold | `completeness` |
| `min_group_completeness` | error | some group's mean sample completeness is below the threshold | `completeness`, `group_level` |
| `max_sample_outliers` | error | more samples than the threshold are flagged as outliers: robust z-score of the missing rate within the sample's group above `outlier_z_threshold`, and at least `outlier_min_delta` above the group median | `outliers` |
| `max_sample_outlier_zscore` | error | the highest robust z-score of a sample's missing rate, within its group, is above the threshold | `outliers` |
| `max_mnar_fraction` | warning | the share of MNAR features among the classifiable ones (not INSUFFICIENT) is above the threshold | `mechanism` |
| `max_unclassified_fraction` | info | the share of INSUFFICIENT features is above the threshold | `mechanism` |
| `max_batch_effect_features` | warning | more features than the threshold differ in missingness between the two groups (Fisher's exact test, Benjamini-Hochberg q < 0.05) | `batch`, `group_level` with exactly two groups |
| `max_runorder_slope` | warning | the absolute slope of a straight-line fit of sample missing rate on run order is above the threshold (change in missing rate per run-order unit) | `runorder`, `run_order` |
| `min_sample_completeness_per_group` | error | deprecated; gives the same value as `min_sample_completeness` | `outliers`, `group_level` |

"Needs" names the check (see `checks=` in `qc()`) and any input the rule depends on. Without `checks=`, `qc()` runs the checks the thresholds need. An explicit `checks=` that leaves one out, or a missing input, raises `ValueError` with the fix. A rule the data cannot answer, such as outliers when every group has fewer than three samples, is skipped with a `MismapQCWarning` that says why. Change a rule's severity per call with `severity_overrides`.

## Results

::: mismap_qc.validation.MismapReport

::: mismap_qc.validation.RuleResult

## Exceptions and warnings

::: mismap_qc.validation.MismapQCFailure

::: mismap_qc.validation.MismapQCWarning
