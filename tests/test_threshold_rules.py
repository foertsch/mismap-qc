"""Behaviour of the 11 threshold rules, on hand-built data.

Every expected value in this file is derived from the data by reading it, not by
running the code. That is the point: a test whose expected value came from the
code under test passes even when the code is wrong.

Each rule is checked four ways:

- its computed value (``actual``) matches the hand-derived answer
- it passes on one side of the threshold and fails on the other
- a value exactly at the threshold passes, because thresholds are inclusive
- it is evaluated or refused, never silently skipped (#40)

``test_validation_api.py`` covers the machinery around rules: severity
overrides, unknown rule names, ``assert_qc`` raising. This file covers what each
rule computes.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest

from mismap_qc import qc
from mismap_qc.validation import _RULE_DEFAULT_SEVERITY

nan = np.nan
ALL_CHECKS = ("completeness", "outliers", "mechanism", "codropouts", "batch", "runorder")


@pytest.fixture(autouse=True)
def _quiet_warning_rules():
    # Failing warning-severity rules emit MismapQCWarning. Expected here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _cols(samples, groups):
    return pd.MultiIndex.from_tuples(list(zip(groups, samples)), names=["group", "sample"])


# --- hand-built data ------------------------------------------------------


def completeness_data() -> pd.DataFrame:
    """Two groups of two samples. B_0 is missing 2 of its 4 values.

    sample completeness   A_0 1.0, A_1 1.0, B_0 0.5, B_1 1.0      min 0.5
    feature missing rate  f1 and f2 each miss 1 of 4 samples      max 0.25
    group completeness    A mean(1.0, 1.0) = 1.0
                          B mean(0.5, 1.0) = 0.75                 min 0.75
    """
    return pd.DataFrame(
        [[10, 11, 12, 9],
         [20, 21, nan, 19],
         [30, 31, nan, 29],
         [40, 41, 42, 39]],
        index=["f0", "f1", "f2", "f3"],
        columns=_cols(["A_0", "A_1", "B_0", "B_1"], ["A", "A", "B", "B"]),
        dtype=float,
    )


def detected_data() -> pd.DataFrame:
    """Three features, one of which is never measured in any sample.

    A feature counts as detected if it is present in at least one sample,
    so 2 of the 3 are detected. The all-missing row is what makes this test
    distinguish "count detected features" from "count all features".
    """
    return pd.DataFrame(
        [[1, 2, 3],
         [nan, nan, nan],
         [4, nan, 6]],
        index=["f0", "never", "f2"],
        columns=["s0", "s1", "s2"],
        dtype=float,
    )


def outlier_data(n: int = 9) -> pd.DataFrame:
    """n samples. The last is missing 2 of 4 values, the rest are complete.

    Eight of nine missing rates are identical, so the median absolute deviation
    is zero and the robust z-score falls back to the mean absolute deviation.
    For one value among n - 1 identical ones that gives z = n / sqrt(pi / 2),
    whatever the value itself: 9 / 1.2533 = 7.181 for n = 9.

    The last sample is 0.5 above the median of 0, well past the 0.10 gap, and its
    z-score is past 3.5, so it is flagged.
    """
    df = pd.DataFrame(np.ones((4, n)), columns=[f"s{j}" for j in range(n)])
    df.iloc[:2, n - 1] = nan
    return df


def mechanism_data() -> pd.DataFrame:
    """Eight samples. Every value in column j is 10 + 10j.

    Constant columns make each sample's mean abundance exactly 10 + 10j however
    many values are missing, so the Mann-Whitney comparison is fully determined.

    mnar     missing in s0-s3, the four lowest-abundance samples. Every present
             sample outranks every absent one: exact one-sided p = 1/70 = 0.014,
             below 0.05, so MNAR.
    mar      missing in s1, s3, s5, s7, interleaved with the present ones: MAR.
    c1-c3    complete, so no absent samples to compare: INSUFFICIENT.

    MNAR fraction          1 MNAR of 2 testable (INSUFFICIENT excluded)   0.5
    unclassified fraction  3 INSUFFICIENT of 5 features                   0.6
    """
    values = np.array([10 + 10 * j for j in range(8)], dtype=float)
    df = pd.DataFrame(
        np.tile(values, (5, 1)),
        index=["mnar", "mar", "c1", "c2", "c3"],
        columns=[f"s{j}" for j in range(8)],
    )
    df.loc["mnar", ["s0", "s1", "s2", "s3"]] = nan
    df.loc["mar", ["s1", "s3", "s5", "s7"]] = nan
    return df


def batch_data() -> pd.DataFrame:
    """Two groups of five samples.

    lost     missing in all five B samples, present in all five A.
             Fisher's exact on [[0, 5], [5, 0]]: p = 2/252 = 0.0079.
    noise    missing once in each group. [[1, 4], [1, 4]]: p = 1.0.
    c1, c2   complete. Fewer than two missing values, so not tested at all.

    Two features tested. q = p * m / rank gives lost 0.016, noise 1.0,
    so exactly one feature is significant.
    """
    samples = [f"A_{i}" for i in range(5)] + [f"B_{i}" for i in range(5)]
    df = pd.DataFrame(
        np.ones((4, 10)),
        index=["lost", "noise", "c1", "c2"],
        columns=_cols(samples, ["A"] * 5 + ["B"] * 5),
    )
    df.iloc[0, 5:] = nan
    df.iloc[1, [0, 5]] = nan
    return df


def runorder_data() -> pd.DataFrame:
    """Five samples, where sample j is missing j of 4 features.

    Missing rates 0, 0.25, 0.5, 0.75, 1.0 against run order 1-5: an exact
    straight line with slope 0.25.
    """
    df = pd.DataFrame(np.ones((4, 5)), columns=[f"s{j}" for j in range(5)])
    for j in range(5):
        df.iloc[:j, j] = nan
    return df


# --- reports ---------------------------------------------------------------


def completeness_report():
    return qc(completeness_data(), group_level="group")


def detected_report():
    return qc(detected_data())


def outlier_report():
    return qc(outlier_data())


def mechanism_report():
    return qc(mechanism_data())


def batch_report():
    return qc(batch_data(), group_level="group", checks=ALL_CHECKS)


def runorder_report():
    return qc(runorder_data(), run_order=[1, 2, 3, 4, 5], checks=ALL_CHECKS)


def _result(report, rule, threshold):
    """The RuleResult for `rule`, or None if the rule was skipped."""
    matches = [r for r in report.check({rule: threshold}) if r.rule == rule]
    return matches[0] if matches else None


# --- the table ---------------------------------------------------------------
#
# min_ rules pass when actual >= threshold:  pass < actual < fail
# max_ rules pass when actual <= threshold:  fail < actual < pass

RULES = [
    # builder              rule                                  actual  pass  fail
    (completeness_report, "min_sample_completeness",             0.50,  0.40, 0.60),
    (completeness_report, "min_sample_completeness_per_group",   0.50,  0.40, 0.60),
    (detected_report,     "min_features_detected",               2,     1,    3),
    (completeness_report, "max_feature_missing_rate",            0.25,  0.30, 0.20),
    (outlier_report,      "max_sample_outliers",                 1,     2,    0),
    (outlier_report,      "max_sample_outlier_zscore",  9 / math.sqrt(math.pi / 2), 8.0,  5.0),
    (mechanism_report,    "max_mnar_fraction",                   0.50,  0.60, 0.40),
    (mechanism_report,    "max_unclassified_fraction",           0.60,  0.70, 0.50),
    (completeness_report, "min_group_completeness",              0.75,  0.70, 0.80),
    (batch_report,        "max_batch_effect_features",           1,     2,    0),
    (runorder_report,     "max_runorder_slope",                  0.25,  0.30, 0.20),
]
RULE_IDS = [row[1] for row in RULES]


@pytest.mark.parametrize("build, rule, actual, pass_at, fail_at", RULES, ids=RULE_IDS)
def test_actual_matches_hand_derived_value(build, rule, actual, pass_at, fail_at):
    result = _result(build(), rule, pass_at)
    assert result is not None, f"{rule} was skipped"
    assert result.actual == pytest.approx(actual)


@pytest.mark.parametrize("build, rule, actual, pass_at, fail_at", RULES, ids=RULE_IDS)
def test_passes_on_the_right_side_of_the_threshold(build, rule, actual, pass_at, fail_at):
    assert _result(build(), rule, pass_at).passed is True


@pytest.mark.parametrize("build, rule, actual, pass_at, fail_at", RULES, ids=RULE_IDS)
def test_fails_on_the_wrong_side_of_the_threshold(build, rule, actual, pass_at, fail_at):
    assert _result(build(), rule, fail_at).passed is False


@pytest.mark.parametrize("build, rule, actual, pass_at, fail_at", RULES, ids=RULE_IDS)
def test_threshold_is_inclusive(build, rule, actual, pass_at, fail_at):
    # Use the rule's own computed value as the threshold. That tests the
    # comparison (>= or <=) without depending on the value being exactly
    # representable as a float, which is test_actual_matches_hand_derived_value's job.
    report = build()
    at = _result(report, rule, pass_at).actual
    assert _result(report, rule, at).passed is True


# --- failure messages ------------------------------------------------------

OFFENDERS = [
    # builder              rule                                  fail  names  not
    (completeness_report, "min_sample_completeness",             0.60, "B_0", "A_0"),
    (completeness_report, "min_sample_completeness_per_group",   0.60, "B",   "A"),
    (completeness_report, "max_feature_missing_rate",            0.20, "f1",  "f0"),
    (outlier_report,      "max_sample_outliers",                 0,    "s8",  "s0"),
    (outlier_report,      "max_sample_outlier_zscore",           2.0,  "s8",  "s0"),
    (completeness_report, "min_group_completeness",              0.80, "B",   "A"),
]


@pytest.mark.parametrize(
    "build, rule, fail_at, named, not_named", OFFENDERS, ids=[r[1] for r in OFFENDERS]
)
def test_failure_names_the_offender(build, rule, fail_at, named, not_named):
    detail = _result(build(), rule, fail_at).detail
    assert named in detail
    if not_named is not None:
        assert not_named not in detail


# --- skipping --------------------------------------------------------------
#
# A rule whose prerequisite check did not run must be absent from the results,
# not reported as a pass. A silent pass would tell a pipeline its data is fine
# when nothing was measured.

# --- every threshold is evaluated, or the call says why not (#40) ----------
#
# A rule used to be skipped without a word whenever its check had not run, so
# assert_qc() could pass a pipeline on a rule it never looked at. Now:
#   A. check left out of an explicit checks=  -> ValueError naming the fix
#      check not in the default checks        -> qc() runs it
#   B. input missing (run_order, group_level, two groups) -> ValueError
#   C. the data cannot answer the rule        -> skipped with a MismapQCWarning

EXPLICIT_CHECKS_LEAVE_OUT = [
    pytest.param(("mechanism",), "min_sample_completeness", "completeness",
                 id="completeness"),
    pytest.param(("mechanism",), "min_features_detected", "completeness",
                 id="detected"),
    pytest.param(("mechanism",), "max_feature_missing_rate", "completeness",
                 id="missing-rate"),
    pytest.param(("completeness",), "max_sample_outliers", "outliers", id="outliers"),
    pytest.param(("completeness",), "max_sample_outlier_zscore", "outliers",
                 id="zscore"),
    pytest.param(("completeness",), "max_unclassified_fraction", "mechanism",
                 id="mechanism"),
]


@pytest.mark.parametrize("checks, rule, check", EXPLICIT_CHECKS_LEAVE_OUT)
def test_explicit_checks_that_leave_out_a_thresholds_check_raise(checks, rule, check):
    """The message names the rule, the check, and the corrected checks= tuple."""
    with pytest.raises(ValueError) as err:
        qc(completeness_data(), checks=checks, thresholds={rule: 0.5})
    msg = str(err.value)
    assert f"{rule} needs the {check!r} check" in msg
    fixed = tuple(c for c in ALL_CHECKS if c in set(checks) | {check})
    assert f"checks={fixed!r}" in msg
    assert "leave checks= out" in msg


def test_default_checks_run_what_the_thresholds_need():
    """Without checks=, a threshold brings its check: 'batch' and 'runorder' are
    not defaults, and both rules are evaluated."""
    batch = qc(batch_data(), group_level="group",
               thresholds={"max_batch_effect_features": 0})
    assert "batch" in batch.checks_run
    assert [r.rule for r in batch.results] == ["max_batch_effect_features"]
    drift = qc(runorder_data(), run_order=[1, 2, 3, 4, 5],
               thresholds={"max_runorder_slope": 0.1})
    (r,) = drift.results
    assert r.actual == pytest.approx(0.25) and not r.passed


def test_reviewer_example_drift_now_fails_the_gate():
    """From the review: strong run-order drift used to pass assert_qc because
    'runorder' was not a default check. The rule's severity is warning, so it
    warns; as an error it fails the gate."""
    from mismap_qc import MismapQCFailure, assert_qc

    with pytest.raises(MismapQCFailure):
        assert_qc(runorder_data(), run_order=[1, 2, 3, 4, 5],
                  thresholds={"max_runorder_slope": 0.001},
                  severity_overrides={"max_runorder_slope": "error"})


MISSING_INPUTS = [
    pytest.param(lambda t: qc(outlier_data(), thresholds=t),
                 "min_sample_completeness_per_group", "needs group_level=",
                 id="per-group-without-groups"),
    pytest.param(lambda t: qc(detected_data(), thresholds=t),
                 "min_group_completeness", "needs group_level=",
                 id="group-completeness-without-groups"),
    pytest.param(lambda t: qc(runorder_data(), thresholds=t),
                 "max_runorder_slope", "run_order=range(5)",
                 id="runorder-without-run-order"),
    pytest.param(lambda t: qc(batch_data(), thresholds=t),
                 "max_batch_effect_features", "needs group_level=",
                 id="batch-without-groups"),
]


@pytest.mark.parametrize("build, rule, fix", MISSING_INPUTS)
def test_threshold_with_missing_input_raises_with_fix(build, rule, fix):
    with pytest.raises(ValueError) as err:
        build({rule: 0.5})
    assert rule in str(err.value) and fix in str(err.value)


def test_batch_threshold_on_three_groups_raises_with_fix():
    df = batch_data()
    groups = ["A"] * 4 + ["B"] * 3 + ["C"] * 3
    df.columns = _cols(list(df.columns.get_level_values("sample")), groups)
    with pytest.raises(ValueError) as err:
        qc(df, group_level="group", thresholds={"max_batch_effect_features": 0})
    msg = str(err.value)
    assert "compares exactly two groups" in msg and "has 3" in msg
    assert ".isin(['A', 'B'])" in msg


DATA_CANNOT_ANSWER = [
    pytest.param(completeness_report, "max_sample_outliers", "fewer than 3 samples",
                 id="outliers-groups-too-small"),
    pytest.param(completeness_report, "max_sample_outlier_zscore",
                 "fewer than 3 samples", id="zscore-groups-too-small"),
    pytest.param(completeness_report, "max_mnar_fraction",
                 "no feature could be classified", id="mnar-nothing-testable"),
    pytest.param(lambda: qc(runorder_data().iloc[:, :2], run_order=[1, 2],
                            checks=("runorder",)),
                 "max_runorder_slope", "at least 3 samples",
                 id="runorder-two-samples"),
]


@pytest.mark.parametrize("build, rule, why", DATA_CANNOT_ANSWER)
def test_rule_the_data_cannot_answer_is_skipped_with_a_warning(build, rule, why):
    from mismap_qc import MismapQCWarning

    report = build()
    with pytest.warns(MismapQCWarning, match=why):
        assert _result(report, rule, 0.5) is None


def test_report_check_raises_for_a_check_it_never_ran():
    """passes() is a gate too: it must not answer True for a rule it could not
    evaluate. The message shows the qc() call that would."""
    report = qc(runorder_data())
    with pytest.raises(ValueError) as err:
        report.passes({"max_runorder_slope": 0.001})
    msg = str(err.value)
    assert "needs the 'runorder' check, which this report did not run" in msg
    assert "qc(df, run_order=..., thresholds={'max_runorder_slope': 0.001})" in msg


def test_report_check_raises_without_group_level():
    with pytest.raises(ValueError, match="built without it"):
        detected_report().check({"min_group_completeness": 0.5})


def test_hand_built_report_infers_which_checks_ran():
    """A MismapReport built by hand has no checks_run; the fields decide."""
    from mismap_qc import MismapReport

    report = MismapReport(n_features=4, n_samples=4,
                          sample_missing_rate=pd.Series([0.0, 0.5, 0.0, 0.0]))
    assert _result(report, "min_sample_completeness", 0.6).actual == 0.5
    with pytest.raises(ValueError, match="'mechanism' check"):
        report.check({"max_mnar_fraction": 0.5})


@pytest.mark.parametrize("rule", sorted(_RULE_DEFAULT_SEVERITY))
def test_report_that_claims_a_check_but_lacks_its_result_skips_with_a_warning(rule):
    """A hand-built report can say a check ran yet hold no result for it. The
    rule is skipped and says why, rather than passing."""
    from mismap_qc import MismapQCWarning, MismapReport

    outliers = pd.DataFrame({"sample": ["s1"], "flagged": [False], "evaluable": [True],
                             "robust_z": [0.0]})
    report = MismapReport(n_features=4, n_samples=4, group_level="group",
                          checks_run=ALL_CHECKS,
                          sample_outliers=outliers if rule.endswith("per_group") else None)
    with pytest.warns(MismapQCWarning, match=f"{rule} was not evaluated: "):
        assert report.check({rule: 0.5}) == ()


def test_check_with_no_thresholds_returns_nothing():
    assert completeness_report().check({}) == ()


def test_verbose_reports_the_batch_check(capsys):
    qc(batch_data(), group_level="group", checks=("batch",), verbose=True)
    assert "batch..." in capsys.readouterr().out


@pytest.mark.parametrize("checks, hint", [
    (("completenes",), "did you mean 'completeness'"),
    (("mechanism", "batchh"), "did you mean 'batch'"),
])
def test_unknown_check_names_raise(checks, hint):
    with pytest.raises(ValueError, match=hint):
        qc(completeness_data(), checks=checks)


def test_checks_as_a_bare_string_is_a_type_error():
    with pytest.raises(TypeError, match=r"checks=\('mechanism',\)"):
        qc(completeness_data(), checks="mechanism")


@pytest.mark.parametrize("kwargs, why", [
    ({"checks": ("batch",)}, "group_level was not given"),
    ({"checks": ("runorder",)}, "run_order was not given"),
])
def test_requested_check_without_its_input_warns(kwargs, why):
    """A check asked for without a threshold still says when it could not run."""
    from mismap_qc import MismapQCWarning

    with pytest.warns(MismapQCWarning, match=why):
        report = qc(batch_data(), **kwargs)
    assert report.checks_run == ()


# --- properties of the statistics ------------------------------------------


def test_runorder_slope_is_absolute():
    """A falling trend is as much drift as a rising one."""
    report = qc(runorder_data(), run_order=[5, 4, 3, 2, 1], checks=ALL_CHECKS)
    assert _result(report, "max_runorder_slope", 0.3).actual == pytest.approx(0.25)


def _mechanism_of(sample_means, missing):
    """Classify one feature. Constant columns make each sample's mean exact."""
    df = pd.DataFrame(np.tile(np.array(sample_means, dtype=float), (2, 1)),
                      index=["f", "other"],
                      columns=[f"s{j}" for j in range(len(sample_means))])
    df.loc["f", missing] = nan
    return qc(df).feature_mechanism.set_index("feature").loc["f"]


def test_mnar_that_cannot_reach_significance_is_insufficient():
    """Three detected against three missing cannot be called either way.

    Even perfectly separated, the smallest one-sided Mann-Whitney p-value is
    1 / C(6, 3) = 1/20 = 0.05, which fails p < 0.05. Calling that MAR would state
    a conclusion the data cannot support, so it is INSUFFICIENT.
    """
    row = _mechanism_of([10, 20, 30, 40, 50, 60], ["s0", "s1", "s2"])
    assert row["mechanism"] == "INSUFFICIENT"
    assert np.isnan(row["p_value"])


def test_a_tie_cannot_sneak_past_the_exact_bound():
    """One tied sample mean makes scipy switch to a normal approximation, which
    reports p = 0.038 for three against three. The exact test cannot go below
    0.05, so this was a false MNAR call. It is now INSUFFICIENT."""
    row = _mechanism_of([10, 20, 30, 50, 50, 60], ["s0", "s1", "s2"])
    assert row["mechanism"] == "INSUFFICIENT"


def test_mnar_is_detected_once_significance_is_reachable():
    """The guard must not block designs that can reach alpha. Four detected
    against three missing: smallest p = 1 / C(7, 3) = 1/35 = 0.029."""
    row = _mechanism_of([10, 20, 30, 40, 50, 60, 70], ["s0", "s1", "s2"])
    assert row["mechanism"] == "MNAR"
    assert row["p_value"] == pytest.approx(1 / 35)


def test_one_sample_with_no_detections_does_not_blank_the_mechanism_test():
    """A sample with nothing detected has no mean abundance. It used to put a NaN
    into every feature's Mann-Whitney test and turn every call INSUFFICIENT. It is
    now left out of the test, with a warning, so the four-against-three design
    above still reaches MNAR at p = 1/35. missing_rate still counts it."""
    sample_means = [10, 20, 30, 40, 50, 60, 70]
    df = pd.DataFrame(np.tile(np.array(sample_means + [0], dtype=float), (2, 1)),
                      index=["f", "other"],
                      columns=[f"s{j}" for j in range(8)])
    df.loc["f", ["s0", "s1", "s2"]] = nan
    df["s7"] = nan  # the failed sample
    with pytest.warns(UserWarning, match="1 sample"):
        row = qc(df).feature_mechanism.set_index("feature").loc["f"]
    assert row["mechanism"] == "MNAR"
    assert row["p_value"] == pytest.approx(1 / 35)
    assert row["missing_rate"] == pytest.approx(4 / 8)


@pytest.mark.parametrize("entry", ["qc", "missing_mechanism"])
def test_empty_sample_warning_points_at_the_caller(entry):
    """qc() and missing_mechanism() reach the warning through different numbers
    of internal frames; a fixed stacklevel=2 pointed inside the package."""
    import matplotlib.pyplot as plt

    from mismap_qc import missing_mechanism

    df = mechanism_data()
    df["empty"] = nan
    call = {"qc": lambda: qc(df), "missing_mechanism": lambda: missing_mechanism(df)}[entry]
    with pytest.warns(UserWarning, match="no detected values") as record:
        call()
    plt.close("all")
    (w,) = [r for r in record if "no detected values" in str(r.message)]
    assert w.filename == __file__


def test_stricter_alpha_marks_more_designs_insufficient():
    """Four against four reaches 1/70 = 0.014: significant at alpha 0.05, but
    unreachable at alpha 0.01, where it becomes INSUFFICIENT."""
    import matplotlib.pyplot as plt

    from mismap_qc import missing_mechanism

    df = mechanism_data()  # 'mnar' is missing in 4 of 8, perfectly separated
    _, at_05 = missing_mechanism(df, alpha=0.05)
    _, at_01 = missing_mechanism(df, alpha=0.01)
    plt.close("all")
    assert at_05.set_index("feature").loc["mnar", "mechanism"] == "MNAR"
    assert at_01.set_index("feature").loc["mnar", "mechanism"] == "INSUFFICIENT"


def _rates_frame(rates, n_features=200):
    """One column per missing rate, over n_features rows."""
    df = pd.DataFrame(np.ones((n_features, len(rates))),
                      columns=[f"s{j}" for j in range(len(rates))])
    for j, rate in enumerate(rates):
        df.iloc[: round(n_features * rate), j] = nan
    return df


def test_failed_sample_is_flagged_in_a_small_group():
    """Five replicates, one missing 90% of features. The classic z-score could
    not flag this: with five samples its ceiling is (5 - 1) / sqrt(5) = 1.79."""
    so = qc(_rates_frame([0.04, 0.05, 0.06, 0.05, 0.90])).sample_outliers
    assert so.loc[so["flagged"], "sample"].tolist() == ["s4"]


def test_robust_z_is_measured_against_the_median_absolute_deviation():
    """Six samples missing 1, 1, 1, 2, 2 and 8 of 8 features.

    median of 1/8, 1/8, 1/8, 2/8, 2/8, 8/8 = (0.125 + 0.25) / 2 = 0.1875
    absolute deviations 0.0625 (five times) and 0.8125, so MAD = 0.0625
    last sample: 0.8125 / 0.0625 = 13 MADs out, z = 0.6745 * 13 = 8.7685
    """
    df = pd.DataFrame(np.ones((8, 6)), columns=[f"s{j}" for j in range(6)])
    for j, k in enumerate([1, 1, 1, 2, 2, 8]):
        df.iloc[:k, j] = nan
    so = qc(df).sample_outliers
    assert so["z_score"].max() == pytest.approx(0.6745 * 13)
    assert so.loc[so["flagged"], "sample"].tolist() == ["s5"]


def test_trivially_worse_sample_is_not_flagged():
    """In a group that agrees closely, a sample at 11% missing against peers at
    5% is many MADs out, but only 6 points worse. The 0.10 gap stops it."""
    so = qc(_rates_frame([0.049, 0.050, 0.051, 0.050, 0.110], n_features=1000)).sample_outliers
    assert so["z_score"].max() > 3.5
    assert not so["flagged"].any()


def test_sample_better_than_its_peers_is_not_flagged():
    """Unusually low missingness is not a quality problem, so flagging is
    one-sided, and so is the z-score rule."""
    report = qc(_rates_frame([0.50, 0.50, 0.52, 0.48, 0.00]))
    assert not report.sample_outliers["flagged"].any()
    assert _result(report, "max_sample_outlier_zscore", 3.5).passed is True


def test_groups_too_small_to_score_say_so():
    """Groups of two cannot estimate spread. The report must say so rather than
    claim zero outliers, which would read as a clean result."""
    report = completeness_report()
    assert not report.sample_outliers["evaluable"].any()
    assert report.sample_outliers["z_score"].isna().all()
    assert "outliers not evaluable" in repr(report)
    assert "not evaluable" in report.summary()


def test_outlier_cutoffs_are_configurable():
    """A stricter z-score cutoff can switch a flag off, and a larger gap can too."""
    df = _rates_frame([0.04, 0.05, 0.06, 0.05, 0.90])
    assert qc(df).sample_outliers["flagged"].sum() == 1
    assert qc(df, outlier_z_threshold=100).sample_outliers["flagged"].sum() == 0
    assert qc(df, outlier_min_delta=0.95).sample_outliers["flagged"].sum() == 0
