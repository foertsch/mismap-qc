"""Tests for the validation API: qc(), assert_qc(), MismapReport, RuleResult."""

import dataclasses
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from mismap_qc import (
    MismapQCFailure,
    MismapQCWarning,
    MismapReport,
    RuleResult,
    assert_qc,
    qc,
)

# ── Fixtures ──────────────────────────────────────────────────────────────────


def _make_df(n_features=120, n_samples=20, missing_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.normal(10, 2, size=(n_features, n_samples))
    mask = rng.random((n_features, n_samples)) < missing_frac
    data[mask] = np.nan
    return pd.DataFrame(
        data,
        index=[f"F{i}" for i in range(n_features)],
        columns=[f"S{i}" for i in range(n_samples)],
    )


def _make_multiindex_df(n_features=120, n_per_group=10, missing_frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    conditions = ["A", "B"]
    tuples = [(c, f"S{c}{i}") for c in conditions for i in range(n_per_group)]
    cols = pd.MultiIndex.from_tuples(tuples, names=["condition", "sample"])
    data = rng.normal(10, 2, size=(n_features, len(tuples)))
    mask = rng.random((n_features, len(tuples))) < missing_frac
    data[mask] = np.nan
    return pd.DataFrame(data, index=[f"F{i}" for i in range(n_features)], columns=cols)


# ── MismapReport basics ───────────────────────────────────────────────────────


def test_qc_returns_report():
    report = qc(_make_df())
    assert isinstance(report, MismapReport)
    assert report.n_features == 120
    assert report.n_samples == 20


def test_report_frozen():
    report = qc(_make_df())
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.n_features = 999


def test_report_no_thresholds_passes():
    report = qc(_make_df())
    assert report.passed is True
    assert report.errors == ()
    assert report.warnings == ()
    assert report.results == ()


def test_repr_one_line():
    report = qc(_make_df())
    r = repr(report)
    assert r.startswith("MismapReport(")
    assert "\n" not in r
    assert "passed=" in r


def test_summary_multiline():
    report = qc(_make_df())
    s = report.summary()
    assert "MismapReport" in s
    assert "Shape:" in s
    assert "Verdict:" in s
    assert "\n" in s


def test_str_is_summary():
    report = qc(_make_df())
    assert str(report) == report.summary()


# ── qc() checks populate expected fields ─────────────────────────────────────


def test_qc_completeness_check():
    report = qc(_make_df(), checks=("completeness",))
    assert report.sample_missing_rate is not None
    assert report.feature_detection_rate is not None
    assert len(report.sample_missing_rate) == 20
    assert len(report.feature_detection_rate) == 120
    # Other fields untouched
    assert report.sample_outliers is None
    assert report.feature_mechanism is None


def test_qc_outliers_check():
    report = qc(_make_df(), checks=("outliers",))
    assert report.sample_outliers is not None
    assert set(report.sample_outliers.columns) >= {
        "sample", "group", "missing_rate", "z_score", "flagged",
    }
    assert len(report.sample_outliers) == 20


def test_qc_mechanism_check():
    report = qc(_make_df(), checks=("mechanism",))
    assert report.feature_mechanism is not None
    assert set(report.feature_mechanism.columns) >= {
        "feature", "mechanism", "missing_rate", "mean_abundance", "p_value",
    }
    assert set(report.feature_mechanism["mechanism"].unique()) <= {
        "MNAR", "MAR", "INSUFFICIENT",
    }


def test_qc_codropouts_check():
    report = qc(_make_df(), checks=("codropouts",))
    assert report.feature_codropouts is not None
    assert list(report.feature_codropouts.columns) == [
        "feature_a", "feature_b", "comissingness",
    ]


def test_qc_multiindex_group_level():
    df = _make_multiindex_df()
    report = qc(df, group_level="condition")
    assert report.group_completeness is not None
    assert len(report.group_completeness) == 2
    assert set(report.group_completeness.index) == {"A", "B"}


def test_qc_batch_check_requires_group_level():
    df = _make_multiindex_df()
    report = qc(df, group_level="condition", checks=("batch",))
    assert report.batch_test is not None
    assert {"feature", "log2_OR", "p_value", "q_value", "significant", "enriched_in"} <= set(
        report.batch_test.columns
    )


def test_qc_runorder_check():
    df = _make_df()
    run_order = list(range(20))
    report = qc(df, run_order=run_order, checks=("runorder",))
    assert report.runorder_trend is not None
    assert "slope" in report.runorder_trend
    assert "p" in report.runorder_trend


def test_qc_group_level_without_multiindex_raises():
    with pytest.raises(ValueError, match="MultiIndex"):
        qc(_make_df(), group_level="condition")


# ── Threshold evaluation ─────────────────────────────────────────────────────


def test_thresholds_pass_when_lenient():
    report = qc(_make_df(), thresholds={"min_sample_completeness": 0.1})
    assert report.passed is True
    assert len(report.results) == 1
    assert report.results[0].passed is True
    assert report.results[0].rule == "min_sample_completeness"


def test_thresholds_fail_when_strict():
    report = qc(_make_df(), thresholds={"min_sample_completeness": 0.99})
    assert report.passed is False
    assert len(report.errors) == 1
    assert report.errors[0].rule == "min_sample_completeness"
    assert report.errors[0].severity == "error"
    assert "offenders" in report.errors[0].detail


def test_warning_rule_does_not_block_passed():
    # max_feature_missing_rate defaults to warning severity
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        report = qc(_make_df(), thresholds={"max_feature_missing_rate": 0.01})
    assert report.passed is True  # warnings do not flip passed
    assert len(report.warnings) >= 1
    # MismapQCWarning emitted
    assert any(issubclass(ww.category, MismapQCWarning) for ww in w)


def test_unknown_rule_raises_valueerror():
    with pytest.raises(ValueError, match="Unknown threshold rule"):
        qc(_make_df(), thresholds={"nonexistent_rule": 0.5})


def test_unknown_severity_override_raises():
    with pytest.raises(ValueError, match="Unknown rule in severity_overrides"):
        qc(
            _make_df(),
            thresholds={"min_sample_completeness": 0.5},
            severity_overrides={"nonexistent_rule": "warning"},
        )


def test_invalid_severity_value_raises():
    with pytest.raises(ValueError, match="Severity must be"):
        qc(
            _make_df(),
            thresholds={"min_sample_completeness": 0.5},
            severity_overrides={"min_sample_completeness": "critical"},
        )


def test_severity_override_downgrades_error_to_warning():
    df = _make_df()
    # Without override: error rule fails => raises
    with pytest.raises(MismapQCFailure):
        assert_qc(df, thresholds={"min_sample_completeness": 0.99})
    # With override: downgraded => does not raise
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MismapQCWarning)
        report = assert_qc(
            df,
            thresholds={"min_sample_completeness": 0.99},
            severity_overrides={"min_sample_completeness": "warning"},
        )
    assert report.passed is True
    assert len(report.warnings) == 1


def test_assert_qc_raises_on_error():
    df = _make_df()
    with pytest.raises(MismapQCFailure) as exc_info:
        assert_qc(df, thresholds={"min_sample_completeness": 0.99})
    msg = str(exc_info.value)
    assert "MismapQCFailure" in msg
    assert "[ERROR]" in msg
    assert "min_sample_completeness" in msg
    # Report attached to exception
    assert isinstance(exc_info.value.report, MismapReport)


def test_assert_qc_returns_report_on_success():
    df = _make_df()
    report = assert_qc(df, thresholds={"min_sample_completeness": 0.1})
    assert isinstance(report, MismapReport)
    assert report.passed is True


def test_report_check_no_raise():
    report = qc(_make_df())
    # Even a failing threshold does not raise via check()
    results = report.check({"min_sample_completeness": 0.99})
    assert len(results) == 1
    assert results[0].passed is False
    # Original report results untouched
    assert report.results == ()


def test_report_passes_method():
    report = qc(_make_df())
    assert report.passes({"min_sample_completeness": 0.1}) is True
    assert report.passes({"min_sample_completeness": 0.99}) is False


# ── Edge cases ────────────────────────────────────────────────────────────────


def test_qc_all_missing():
    df = pd.DataFrame(
        np.full((10, 5), np.nan),
        index=[f"F{i}" for i in range(10)],
        columns=[f"S{i}" for i in range(5)],
    )
    with pytest.warns(UserWarning, match="5 sample"):
        report = qc(df)
    assert isinstance(report, MismapReport)
    # All samples have 100% missing
    assert (report.sample_missing_rate == 1.0).all()


def test_qc_all_present():
    df = pd.DataFrame(
        np.ones((10, 5)),
        index=[f"F{i}" for i in range(10)],
        columns=[f"S{i}" for i in range(5)],
    )
    report = qc(df)
    assert isinstance(report, MismapReport)
    assert (report.sample_missing_rate == 0.0).all()
    # mechanism: all features have 0 missing => all INSUFFICIENT
    assert (report.feature_mechanism["mechanism"] == "INSUFFICIENT").all()


# ── Serialization ────────────────────────────────────────────────────────────


def test_to_dict_keys():
    report = qc(_make_df())
    d = report.to_dict()
    expected = {
        "n_features", "n_samples", "group_level", "feature_type",
        "sample_missing_rate", "sample_outliers",
        "feature_detection_rate", "feature_mechanism", "feature_codropouts",
        "group_completeness", "batch_test", "runorder_trend",
        "checks_run", "results", "passed",
    }
    assert set(d.keys()) == expected


def test_to_json_parses_back(tmp_path):
    report = qc(_make_df())
    s = report.to_json()
    parsed = json.loads(s)
    assert parsed["n_features"] == 120

    # With path
    out = tmp_path / "report.json"
    report.to_json(path=str(out))
    assert out.exists()
    assert json.loads(out.read_text())["n_samples"] == 20


def test_to_html_contains_verdict(tmp_path):
    report = qc(_make_df(), thresholds={"min_sample_completeness": 0.1})
    html = report.to_html()
    assert "MismapReport" in html
    assert ("PASSED" in html) or ("FAILED" in html)
    assert "min_sample_completeness" in html

    out = tmp_path / "r.html"
    report.to_html(path=str(out))
    assert out.exists()


def _strict_loads(text):
    """json.loads that rejects NaN and Infinity, as strict parsers do."""
    def _reject(token):
        raise ValueError(f"non-standard JSON constant {token}")
    return json.loads(text, parse_constant=_reject)


def test_to_json_with_multiindex_columns_is_strict_json():
    """Tuple keys from MultiIndex columns become 'group/sample' strings (#40)."""
    report = qc(_make_multiindex_df(), group_level="condition")
    parsed = _strict_loads(report.to_json())
    assert "A/SA0" in parsed["sample_missing_rate"]
    assert len(parsed["sample_missing_rate"]) == 20


def test_to_json_writes_null_for_nan_and_native_numbers():
    report = MismapReport(
        n_features=3, n_samples=3,
        sample_missing_rate=pd.Series([np.nan, 0.5, np.inf], index=["s1", "s2", "s3"]),
        runorder_trend={"slope": np.float64(0.25), "n": np.int64(5), "ok": np.bool_(True)},
    )
    parsed = _strict_loads(report.to_json())
    assert parsed["sample_missing_rate"] == {"s1": None, "s2": 0.5, "s3": None}
    # default=str used to turn numpy integers and booleans into strings.
    assert parsed["runorder_trend"] == {"slope": 0.25, "n": 5, "ok": True}


def test_to_json_writes_null_for_missing_markers_and_text_for_other_objects():
    report = MismapReport(
        n_features=1, n_samples=1,
        runorder_trend={"na": pd.NA, "nat": pd.NaT, "when": pd.Timestamp("2026-12-09")},
    )
    parsed = _strict_loads(report.to_json())
    assert parsed["runorder_trend"] == {"na": None, "nat": None,
                                        "when": "2026-12-09 00:00:00"}


def test_to_json_file_is_utf8(tmp_path):
    df = _make_df(n_samples=4)
    df.columns = ["Größe_1", "s2", "s3", "s4"]
    out = tmp_path / "r.json"
    report = qc(df)
    report.to_json(path=str(out))
    assert "Größe_1" in out.read_bytes().decode("utf-8")
    assert _strict_loads(out.read_text(encoding="utf-8")) == _strict_loads(report.to_json())


def _report_naming(sample):
    """A failing min_sample_completeness rule whose detail names `sample`."""
    df = _make_df(n_samples=4)
    df.iloc[:60, 0] = np.nan
    df.columns = [sample, "s2", "s3", "s4"]
    report = qc(df, thresholds={"min_sample_completeness": 0.9})
    assert sample in report.results[0].detail
    return report


def test_to_html_escapes_names():
    html = _report_naming("<script>alert('x')</script>&co").to_html()
    assert "<script>" not in html
    assert "&lt;script&gt;" in html and "&amp;co" in html


def test_to_html_file_is_utf8_and_declares_it(tmp_path):
    out = tmp_path / "r.html"
    _report_naming("Größe_1").to_html(path=str(out))
    text = out.read_bytes().decode("utf-8")
    assert '<meta charset="utf-8">' in text
    assert "Größe_1" in text


# ── feature_type labels the report (#40) ─────────────────────────────────────


def test_feature_type_is_stored_and_serialised():
    report = qc(_make_df(), feature_type="GENE")
    assert report.feature_type == "GENE"
    assert report.to_dict()["feature_type"] == "GENE"
    assert _strict_loads(report.to_json())["feature_type"] == "GENE"


@pytest.mark.parametrize("feature_type, plural", [
    ("GENE", "genes"), ("PEPTIDE", "peptides"), ("PROT", "proteins"),
])
def test_feature_type_labels_summary_repr_and_html(feature_type, plural):
    report = qc(_make_df(), feature_type=feature_type,
                thresholds={"min_sample_completeness": 0.1})
    assert f"120 {plural} x 20 samples" in report.summary()
    assert f"MNAR {plural}" in repr(report)
    assert f"120 {plural} &times; 20 samples" in report.to_html()
    assert "features" not in report.summary() + repr(report) + report.to_html()


def test_feature_type_labels_rule_details():
    df = _make_df()
    df.iloc[:5, :15] = np.nan
    with pytest.warns(MismapQCWarning, match="worst genes: "):
        report = qc(df, feature_type="GENE", thresholds={"max_feature_missing_rate": 0.5})
    (r,) = report.results
    assert r.detail.startswith("worst genes: ")


def test_default_feature_type_is_prot():
    assert qc(_make_df()).feature_type == "PROT"
    assert MismapReport(n_features=1, n_samples=1).feature_type == "PROT"


# ── RuleResult dataclass ─────────────────────────────────────────────────────


def test_rule_result_frozen():
    r = RuleResult("rule_x", "error", True, 0.5, 0.6, "")
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.rule = "other"


# ── Skipped rules ─────────────────────────────────────────────────────────────


def test_threshold_without_its_input_raises():
    # min_group_completeness needs group_level. It used to be skipped without a
    # word, so the report passed on a rule it never evaluated (#40).
    with pytest.raises(ValueError, match="min_group_completeness needs group_level="):
        qc(_make_df(), thresholds={"min_group_completeness": 0.5})


# --- deprecation of min_sample_completeness_per_group ----------------------


def _grouped_df():
    cols = pd.MultiIndex.from_tuples(
        [(g, f"{g}{i}") for g in "AB" for i in range(3)], names=["group", "sample"]
    )
    df = pd.DataFrame(np.ones((5, 6)), columns=cols)
    df.iloc[:2, 4] = np.nan  # B1 loses 2 of 5
    return df


_DEPRECATED = {"min_sample_completeness_per_group": 0.1}

_ENTRY_POINTS = {
    "qc": lambda df: qc(df, group_level="group", thresholds=_DEPRECATED),
    "assert_qc": lambda df: assert_qc(df, group_level="group", thresholds=_DEPRECATED),
    "check": lambda df: qc(df, group_level="group").check(_DEPRECATED),
    "passes": lambda df: qc(df, group_level="group").passes(_DEPRECATED),
}


@pytest.mark.parametrize("entry", list(_ENTRY_POINTS))
def test_deprecated_rule_warns_from_every_entry_point(entry):
    """The warning must be attributed to the caller's code, not mismap_qc's.

    Python hides DeprecationWarning unless it is attributed to __main__. The
    four entry points reach the evaluator through different numbers of
    internal frames, and a fixed stacklevel attributed assert_qc() and
    report.passes() to mismap_qc itself, which hid the warning from them.
    """
    with pytest.warns(DeprecationWarning, match="min_sample_completeness instead") as record:
        _ENTRY_POINTS[entry](_grouped_df())
    deprecations = [w for w in record if issubclass(w.category, DeprecationWarning)]
    assert deprecations[0].filename == __file__


def test_deprecated_rule_still_returns_the_same_value():
    """Deprecated, not changed: thresholds set against it keep their meaning."""
    report = qc(_grouped_df(), group_level="group")
    with pytest.warns(DeprecationWarning):
        (old,) = report.check({"min_sample_completeness_per_group": 0.5})
    (new,) = report.check({"min_sample_completeness": 0.5})
    assert old.actual == new.actual == pytest.approx(3 / 5)


def test_rules_that_are_not_deprecated_do_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        qc(_grouped_df(), group_level="group").check({"min_sample_completeness": 0.5})


# ── scipy fallbacks in stats ─────────────────────────────────────────────────


def test_batch_test_skips_a_feature_fisher_rejects(monkeypatch):
    """If fisher_exact raises ValueError, that feature is skipped, not fatal."""
    import scipy.stats

    from mismap_qc.stats import _batch_missing_test

    def reject(*args, **kwargs):
        raise ValueError("rejected")

    monkeypatch.setattr(scipy.stats, "fisher_exact", reject)
    df = pd.DataFrame([[np.nan, np.nan, 1.0, 1.0], [np.nan, 1.0, np.nan, 1.0]],
                      index=["F0", "F1"], columns=list("abcd"))
    groups = np.array(["A", "A", "B", "B"])
    out = _batch_missing_test(df, groups, "A", "B")
    assert out.empty


# ── Benjamini-Hochberg q-values in the batch test ────────────────────────────


@pytest.mark.parametrize(
    "p, expected",
    [
        # p * m / rank alone gives (0.08, 0.045); the running minimum fixes it.
        ([0.04, 0.045], [0.045, 0.045]),
        # Input order is kept.
        ([0.01, 0.04, 0.03, 0.005], [0.02, 0.04, 0.04, 0.02]),
        # Tied p-values share one q-value.
        ([0.02, 0.02, 0.5], [0.03, 0.03, 0.5]),
        ([0.7], [0.7]),
    ],
)
def test_bh_qvalues_known_values(p, expected):
    from mismap_qc.stats import _bh_qvalues

    assert _bh_qvalues(np.array(p)) == pytest.approx(expected)


def test_bh_qvalues_empty_input():
    from mismap_qc.stats import _bh_qvalues

    assert _bh_qvalues(np.array([])).size == 0


def test_batch_test_qvalues_follow_benjamini_hochberg():
    """q never decreases as p increases, q >= p, and `significant` is the BH step-up rule."""
    from mismap_qc.stats import _batch_missing_test

    rng = np.random.default_rng(1)
    n_feat, n_per = 400, 10
    df = pd.DataFrame(
        rng.normal(size=(n_feat, 2 * n_per)), index=[f"f{i}" for i in range(n_feat)]
    )
    miss = rng.random(df.shape) < 0.15
    miss[:40, n_per:] |= rng.random((40, n_per)) < 0.6
    df = df.mask(miss)
    groups = np.array(["A"] * n_per + ["B"] * n_per)

    out = _batch_missing_test(df, groups, "A", "B", alpha=0.05)
    by_p = out.sort_values("p_value", kind="stable")
    assert by_p["q_value"].is_monotonic_increasing
    assert (by_p["q_value"] >= by_p["p_value"]).all()

    # Step-up rule: reject every p up to the largest rank k with p_(k) <= k * alpha / m.
    p_sorted = by_p["p_value"].to_numpy()
    m = len(p_sorted)
    passing = np.nonzero(p_sorted <= np.arange(1, m + 1) * 0.05 / m)[0]
    expected_rejections = int(passing.max()) + 1 if passing.size else 0
    assert int(out["significant"].sum()) == expected_rejections


def test_runorder_trend_falls_back_when_pearsonr_rejects(monkeypatch):
    """If pearsonr raises ValueError, the trend reports r = 0 and p = 1."""
    import scipy.stats

    from mismap_qc.stats import _runorder_trend

    def reject(*args, **kwargs):
        raise ValueError("rejected")

    monkeypatch.setattr(scipy.stats, "pearsonr", reject)
    trend = _runorder_trend(pd.Series([0.1, 0.2, 0.3, 0.4]), [1, 2, 3, 4])
    assert trend["r"] == 0.0 and trend["p"] == 1.0
    assert trend["slope"] == pytest.approx(0.1)


# ── stats edge cases from the pyOpenSci review (#39) ─────────────────────────


@pytest.mark.parametrize("n_samples, n_co", [(150, 130), (128, 128), (300, 256)])
def test_comissingness_correct_past_127_samples(n_samples, n_co):
    """The co-missing count is a matrix product of the missingness mask. As int8
    it wrapped at 128: 130 of 150 came out as -0.84, 256 of 300 as 0."""
    from mismap_qc import comissing_heatmap
    from mismap_qc.stats import _comissing_matrix, _top_codropouts

    df = pd.DataFrame(np.ones((2, n_samples)), index=["A", "B"])
    df.iloc[:, :n_co] = np.nan
    expected = n_co / n_samples
    assert _comissing_matrix(df, top_n=2).loc["A", "B"] == pytest.approx(expected)
    assert _top_codropouts(df).loc[0, "comissingness"] == pytest.approx(expected)
    _, table = comissing_heatmap(df, return_data=True)
    pair = table[(table.feature_a == "A") & (table.feature_b == "B")]
    assert pair["comissingness"].iloc[0] == pytest.approx(expected)
    import matplotlib.pyplot as plt
    plt.close("all")


@pytest.mark.parametrize("shape", [(5, 0), (0, 5), (0, 0)])
def test_qc_rejects_empty_input(shape):
    """An empty frame is a clear error, not a ZeroDivisionError deep in a check."""
    with pytest.raises(ValueError, match="at least one feature and one sample"):
        qc(pd.DataFrame(np.empty(shape)))


def test_runorder_trend_constant_missingness_is_no_trend():
    """Equal missingness in every sample: no trend (r = 0, p = 1), and no SciPy
    ConstantInputWarning passed on to the caller."""
    from mismap_qc.stats import _runorder_trend

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        trend = _runorder_trend(pd.Series([0.2] * 5), [1, 2, 3, 4, 5])
    assert trend["r"] == 0.0 and trend["p"] == 1.0
    assert trend["slope"] == pytest.approx(0.0, abs=1e-12)
