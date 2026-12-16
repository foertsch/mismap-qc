"""Validation API: MismapReport, qc(), assert_qc(), and the 11-rule registry."""
from __future__ import annotations

import difflib as _difflib
import html as _html
import json as _json
import math as _math
import warnings as _warnings
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from ._core import _get_feature_labels, _stacklevel_outside_package
from .stats import (
    _batch_missing_test,
    _classify_mechanism,
    _compute_sample_outliers,
    _resolve_group_labels,
    _runorder_trend,
    _top_codropouts,
)


class MismapQCWarning(UserWarning):
    """Emitted when a warning-severity QC rule is violated."""

@dataclass(frozen=True)
class RuleResult:
    """A single threshold-rule evaluation."""
    rule: str
    severity: str  # "error" | "warning" | "info"
    passed: bool
    threshold: float
    actual: float
    detail: str = ""

_RULE_DEFAULT_SEVERITY = {
    "min_sample_completeness": "error",
    "min_sample_completeness_per_group": "error",
    "min_features_detected": "error",
    "max_feature_missing_rate": "warning",
    "max_sample_outliers": "error",
    "max_sample_outlier_zscore": "error",
    "max_mnar_fraction": "warning",
    "max_unclassified_fraction": "info",
    "min_group_completeness": "error",
    "max_batch_effect_features": "warning",
    "max_runorder_slope": "warning",
}

def _json_key(key) -> str:
    """A JSON object key: MultiIndex tuples become 'group/sample'."""
    if isinstance(key, tuple):
        return "/".join(str(part) for part in key)
    return key if isinstance(key, str) else str(key)


def _jsonable(x):
    """Turn to_dict() output into values strict JSON accepts."""
    if isinstance(x, dict):
        return {_json_key(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return x if _math.isfinite(x) else None
    if x is None or isinstance(x, (str, int, bool)):
        return x
    if x is pd.NA or x is pd.NaT:
        return None
    return str(x)


@dataclass(frozen=True)
class MismapReport:
    """Immutable snapshot of a QC analysis. Built by qc()."""

    # Inputs (for reproducibility)
    n_features: int
    n_samples: int
    group_level: object = None  # int | str | None; object to keep dataclass simple
    feature_type: str = "PROT"  # "PROT" | "GENE" | "PEPTIDE"; labels the report's text

    # Per-sample
    sample_missing_rate: pd.Series | None = None
    sample_outliers: pd.DataFrame | None = None

    # Per-feature
    feature_detection_rate: pd.Series | None = None
    feature_mechanism: pd.DataFrame | None = None
    feature_codropouts: pd.DataFrame | None = None

    # Per-group
    group_completeness: pd.Series | None = None

    # Batch / temporal (optional)
    batch_test: pd.DataFrame | None = None
    runorder_trend: dict | None = None

    # Threshold evaluation results
    results: tuple = ()  # tuple[RuleResult, ...]

    # Checks that produced a result. None (a report built by hand) means "infer
    # from which fields are set". report.check() uses it to tell a check that
    # never ran (an error) from one whose data could not answer (a warning).
    checks_run: tuple | None = None

    # --- computed properties -------------------------------------------------
    @property
    def _labels(self) -> dict:
        return _get_feature_labels(self.feature_type)

    @property
    def errors(self):
        """Failed rules with error severity, as a tuple of RuleResult."""
        return tuple(r for r in self.results if r.severity == "error" and not r.passed)

    @property
    def warnings(self):
        """Failed rules with warning severity, as a tuple of RuleResult."""
        return tuple(r for r in self.results if r.severity == "warning" and not r.passed)

    @property
    def info(self):
        """Failed rules with info severity, as a tuple of RuleResult."""
        return tuple(r for r in self.results if r.severity == "info" and not r.passed)

    @property
    def passed(self) -> bool:
        """True if no error-severity rule failed. Warnings and info do not count."""
        return not self.errors

    # --- no-raise threshold evaluation --------------------------------------
    def check(self, thresholds: dict, severity_overrides: dict | None = None):
        """Re-evaluate thresholds against this report and return the RuleResults.

        Failing rules do not raise. A threshold for a check this report never ran
        raises ValueError, because the rule cannot be evaluated from it; pass the
        threshold to qc() instead.
        """
        return _evaluate_thresholds(self, thresholds, severity_overrides, emit_warnings=False)

    def passes(self, thresholds: dict, severity_overrides: dict | None = None) -> bool:
        """True iff no error-severity rule would fail at these thresholds."""
        results = self.check(thresholds, severity_overrides)
        return not any(r.severity == "error" and not r.passed for r in results)

    # --- serialization ------------------------------------------------------
    def to_dict(self) -> dict:
        """The report as a dict of plain Python objects.

        DataFrames become lists of row dicts and Series become dicts keyed by
        their index (tuples for MultiIndex columns). ``results`` is a list of
        dicts with the RuleResult fields. Use ``to_json()`` for a string that
        strict JSON parsers accept.
        """
        def _serialize(x):
            if x is None:
                return None
            if isinstance(x, pd.DataFrame):
                return x.to_dict(orient="records")
            if isinstance(x, pd.Series):
                return x.to_dict()
            return x

        return {
            "n_features": self.n_features,
            "n_samples": self.n_samples,
            "group_level": self.group_level,
            "feature_type": self.feature_type,
            "sample_missing_rate": _serialize(self.sample_missing_rate),
            "sample_outliers": _serialize(self.sample_outliers),
            "feature_detection_rate": _serialize(self.feature_detection_rate),
            "feature_mechanism": _serialize(self.feature_mechanism),
            "feature_codropouts": _serialize(self.feature_codropouts),
            "group_completeness": _serialize(self.group_completeness),
            "batch_test": _serialize(self.batch_test),
            "runorder_trend": self.runorder_trend,
            "results": [asdict(r) for r in self.results],
            "passed": self.passed,
            "checks_run": list(self.checks_run) if self.checks_run is not None else None,
        }

    def to_json(self, path: str | None = None, indent: int = 2) -> str:
        """The report as strict JSON, optionally written to ``path`` as UTF-8.

        MultiIndex keys become ``"group/sample"`` strings, NaN and infinity
        become ``null``, and numpy numbers become plain JSON numbers.
        """
        text = _json.dumps(
            _jsonable(self.to_dict()), indent=indent, allow_nan=False, ensure_ascii=False
        )
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
        return text

    def to_html(self, path: str | None = None) -> str:
        """The verdict and rule table as an HTML fragment.

        Names in the rule details are escaped. With ``path``, the fragment is
        written as a UTF-8 page that declares its charset.
        """
        esc = _html.escape
        verdict = "PASSED" if self.passed else "FAILED"
        rows = [
            (
                f"<h3>MismapReport ({self.n_features} {esc(self._labels['plural'])} "
                f"&times; {self.n_samples} samples)</h3>"
            ),
            f"<p><b>Verdict:</b> {verdict}</p>",
        ]
        if self.results:
            rows.append("<h4>Rule results</h4>")
            rows.append("<table border='1' cellpadding='4'>")
            rows.append(
                "<tr><th>Rule</th><th>Severity</th><th>Passed</th>"
                "<th>Threshold</th><th>Actual</th><th>Detail</th></tr>"
            )
            for r in self.results:
                rows.append(
                    f"<tr><td>{esc(str(r.rule))}</td><td>{esc(str(r.severity))}</td>"
                    f"<td>{'&check;' if r.passed else '&cross;'}</td>"
                    f"<td>{esc(str(r.threshold))}</td><td>{r.actual:.4g}</td>"
                    f"<td>{esc(str(r.detail))}</td></tr>"
                )
            rows.append("</table>")
        html = "\n".join(rows)
        if path is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write('<!DOCTYPE html>\n<meta charset="utf-8">\n' + html + "\n")
        return html

    # --- string repr --------------------------------------------------------
    def __repr__(self) -> str:
        out_str = "outliers not run"
        so = self.sample_outliers
        if so is not None and "flagged" in so.columns:
            if "evaluable" in so.columns and not so["evaluable"].any():
                out_str = "outliers not evaluable"
            else:
                out_str = f"{int(so['flagged'].sum())} outliers"
        n_mnar = 0
        mnar_str = "?"
        if self.feature_mechanism is not None and "mechanism" in self.feature_mechanism.columns:
            n_mnar = int((self.feature_mechanism["mechanism"] == "MNAR").sum())
            mnar_str = f"{n_mnar} MNAR {self._labels['plural']}"
        else:
            mnar_str = "mechanism not run"
        return (
            f"MismapReport(n={self.n_features}x{self.n_samples}, "
            f"{out_str}, {mnar_str}, passed={self.passed})"
        )

    def __str__(self) -> str:
        return self.summary()

    def summary(self) -> str:
        """A multi-line text summary: shape, sample completeness, outliers,
        feature detection, mechanism counts, and the verdict with the number
        of failed errors and warnings.

        ``print(report)`` prints the same text; ``repr(report)`` is one line.
        """
        lines = ["MismapReport", "============"]
        lines.append(
            f"  Shape: {self.n_features} {self._labels['plural']} x {self.n_samples} samples"
        )
        if self.group_level is not None:
            lines.append(f"  Group level: {self.group_level}")

        if self.sample_missing_rate is not None:
            comp = 1 - self.sample_missing_rate
            lines.append("")
            lines.append("  Sample completeness")
            lines.append(f"    median: {comp.median():.3f}")
            lines.append(f"    range:  {comp.min():.3f} - {comp.max():.3f}")

        if self.sample_outliers is not None and "flagged" in self.sample_outliers.columns:
            so = self.sample_outliers
            flagged = so[so["flagged"]]
            n_scored = int(so["evaluable"].sum()) if "evaluable" in so.columns else len(so)
            if n_scored == 0:
                lines.append("    outliers: not evaluable (groups under 3 samples)")
            elif n_scored < len(so):
                lines.append(
                    f"    outliers flagged: {len(flagged)} "
                    f"({n_scored} of {len(so)} samples evaluable)"
                )
            else:
                lines.append(f"    outliers flagged: {len(flagged)}")
            if len(flagged):
                names = list(flagged["sample"].astype(str).head(5))
                suffix = ", ..." if len(flagged) > 5 else ""
                lines.append(f"      ({', '.join(names)}{suffix})")

        if self.feature_detection_rate is not None:
            d = self.feature_detection_rate
            lines.append("")
            lines.append(f"  {self._labels['cap_singular']} detection")
            n_full = int((d >= 0.9999).sum())
            pct_full = (d >= 0.9999).mean() * 100
            lines.append(f"    detected in all samples: {n_full} ({pct_full:.0f}%)")
            lines.append(f"    detected in <50%:        {int((d < 0.5).sum())}")

        if self.feature_mechanism is not None and "mechanism" in self.feature_mechanism.columns:
            lines.append("")
            lines.append("  Mechanism classification")
            counts = self.feature_mechanism["mechanism"].value_counts()
            for k, v in counts.items():
                lines.append(f"    {k}: {v}")

        lines.append("")
        verdict = "PASSED" if self.passed else "FAILED"
        if not self.results:
            lines.append(f"  Verdict: {verdict} (no thresholds specified)")
        else:
            lines.append(f"  Verdict: {verdict}")
            if self.errors:
                lines.append(f"    errors:   {len(self.errors)}")
            if self.warnings:
                lines.append(f"    warnings: {len(self.warnings)}")
        return "\n".join(lines)

class MismapQCFailure(AssertionError):
    """Raised by assert_qc when one or more error-severity QC rules fail."""

    def __init__(self, report: MismapReport):
        self.report = report
        super().__init__(self._format())

    def _format(self) -> str:
        errors = self.report.errors
        warns = self.report.warnings
        n_e = len(errors)
        n_w = len(warns)
        header = f"MismapQCFailure: {n_e} rule{'s' if n_e != 1 else ''} failed"
        if n_w:
            header += f" ({n_w} warning{'s' if n_w != 1 else ''} suppressed)"
        lines = [header, ""]
        for r in errors:
            lines.append(f"  [ERROR] {r.rule}")
            lines.append(f"    threshold: {r.threshold}")
            lines.append(f"    actual:    {r.actual:.4g}")
            if r.detail:
                lines.append(f"    {r.detail}")
            lines.append("")
        for r in warns:
            lines.append(f"  [WARNING] {r.rule}  (suppressed, did not raise)")
            lines.append(f"    threshold: {r.threshold}")
            lines.append(f"    actual:    {r.actual:.4g}")
            if r.detail:
                lines.append(f"    {r.detail}")
            lines.append("")
        return "\n".join(lines)

# Rules kept working for compatibility but slated for removal.
_DEPRECATED_RULES = {
    "min_sample_completeness_per_group": (
        "min_sample_completeness_per_group is deprecated and will be removed in a "
        "future release. It always returns the same value as "
        "min_sample_completeness: the lowest completeness among each group's "
        "lowest is the lowest overall. Use min_sample_completeness instead."
    ),
}

_ALL_CHECKS = ("completeness", "outliers", "mechanism", "codropouts", "batch", "runorder")
_DEFAULT_CHECKS = ("completeness", "outliers", "mechanism", "codropouts")

# rule -> (the check whose result it reads, the qc() inputs it needs)
_RULE_REQUIRES = {
    "min_sample_completeness": ("completeness", ()),
    "min_sample_completeness_per_group": ("outliers", ("group_level",)),
    "min_features_detected": ("completeness", ()),
    "max_feature_missing_rate": ("completeness", ()),
    "max_sample_outliers": ("outliers", ()),
    "max_sample_outlier_zscore": ("outliers", ()),
    "max_mnar_fraction": ("mechanism", ()),
    "max_unclassified_fraction": ("mechanism", ()),
    "min_group_completeness": ("completeness", ("group_level",)),
    "max_batch_effect_features": ("batch", ("group_level",)),
    "max_runorder_slope": ("runorder", ("run_order",)),
}

# report field each check fills, to infer checks_run on a hand-built report
_CHECK_FIELD = {
    "completeness": "sample_missing_rate",
    "outliers": "sample_outliers",
    "mechanism": "feature_mechanism",
    "codropouts": "feature_codropouts",
    "batch": "batch_test",
    "runorder": "runorder_trend",
}


class _SkipRule(Exception):
    """Internal: the check ran, but the data cannot answer the rule. Carries why."""


def _did_run(report, check):
    if report.checks_run is not None:
        return check in report.checks_run
    return getattr(report, _CHECK_FIELD[check]) is not None


def _validate_rule_names(thresholds, overrides):
    unknown = set(thresholds) - set(_RULE_DEFAULT_SEVERITY)
    if unknown:
        raise ValueError(
            f"Unknown threshold rule(s): {sorted(unknown)}. "
            f"Known: {sorted(_RULE_DEFAULT_SEVERITY)}"
        )
    unknown_sev = set(overrides) - set(_RULE_DEFAULT_SEVERITY)
    if unknown_sev:
        raise ValueError(f"Unknown rule in severity_overrides: {sorted(unknown_sev)}")
    for sev in overrides.values():
        if sev not in ("error", "warning", "info"):
            raise ValueError(
                f"Severity must be 'error', 'warning', or 'info'; got {sev!r}"
            )


def _resolve_checks(checks, thresholds) -> tuple:
    """The checks qc() runs: the defaults plus what the thresholds need, or
    exactly the explicit list, which must then cover every threshold."""
    needed: dict[str, list[str]] = {_RULE_REQUIRES[rule][0]: [] for rule in thresholds}
    for rule in thresholds:
        needed[_RULE_REQUIRES[rule][0]].append(rule)
    if checks is None:
        chosen = set(_DEFAULT_CHECKS) | set(needed)
        return tuple(c for c in _ALL_CHECKS if c in chosen)

    if isinstance(checks, str):
        raise TypeError(
            f"checks= must be a tuple of check names, not the string {checks!r}. "
            f"Fix: checks=({checks!r},)"
        )
    unknown = [c for c in checks if c not in _ALL_CHECKS]
    if unknown:
        hints = []
        for c in unknown:
            close = _difflib.get_close_matches(str(c), _ALL_CHECKS, n=1)
            hints.append(f"{c!r} (did you mean {close[0]!r}?)" if close else repr(c))
        raise ValueError(
            f"Unknown check(s) in checks=: {', '.join(hints)}. "
            f"Available: {', '.join(_ALL_CHECKS)}."
        )

    missing = {check: rules for check, rules in needed.items() if check not in checks}
    if missing:
        fixed = tuple(c for c in _ALL_CHECKS if c in set(checks) | set(missing))
        rules = [r for rs in missing.values() for r in rs]
        lines = ["Some thresholds need checks that checks= leaves out:"]
        for check, check_rules in missing.items():
            for rule in check_rules:
                lines.append(f"  - {rule} needs the {check!r} check")
        lines += [
            "",
            (f"checks= was given as {tuple(checks)!r}, so these rules cannot be "
             "evaluated. Fix it in one of three ways:"),
            f"  - add the missing check(s): checks={fixed!r}",
            ("  - leave checks= out; qc() then runs the default checks plus every "
             "check your thresholds need"),
            f"  - remove the threshold(s): {', '.join(rules)}",
        ]
        raise ValueError("\n".join(lines))
    return tuple(checks)


def _input_problems(thresholds, df, group_level, groups, run_order) -> list:
    """One message per threshold whose qc() inputs are missing or unusable."""
    n = df.shape[1]
    problems = []
    for rule in thresholds:
        check, inputs = _RULE_REQUIRES[rule]
        if "run_order" in inputs and run_order is None:
            problems.append(
                f"{rule} needs run_order=, one numeric value per sample in "
                f"acquisition order ({n} values here). If the columns are already "
                f"in acquisition order: run_order=range({n})"
            )
        if "group_level" in inputs and group_level is None:
            if isinstance(df.columns, pd.MultiIndex):
                names = [nm for nm in df.columns.names if nm is not None]
                example = (f"group_level={names[0]!r}" if names
                           else "group_level=0 (the level's position)")
                problems.append(
                    f"{rule} needs group_level=, the column level that says which "
                    f"group each sample belongs to. Your column levels: "
                    f"{list(df.columns.names)}. For example: {example}"
                )
            else:
                problems.append(
                    f"{rule} needs group_level=, which needs MultiIndex columns, and "
                    "df has flat columns. Add a level naming each sample's group, "
                    "for example: df.columns = pd.MultiIndex.from_arrays("
                    "[groups, df.columns], names=['condition', 'sample']), then "
                    "group_level='condition'"
                )
        if check == "batch" and groups is not None:
            labels = pd.unique(np.asarray(groups)).tolist()
            if len(labels) != 2:
                shown = ", ".join(repr(g) for g in labels[:6])
                pair = ", ".join(repr(g) for g in labels[:2])
                problems.append(
                    f"{rule} compares exactly two groups, but group_level="
                    f"{group_level!r} has {len(labels)}: {shown}. Test two at a time, "
                    f"for example: keep = df.columns.get_level_values({group_level!r})"
                    f".isin([{pair}]); then pass df.loc[:, keep]"
                )
    return problems

def _evaluate_thresholds(
    report: MismapReport,
    thresholds: dict | None,
    severity_overrides: dict | None = None,
    *,
    emit_warnings: bool = True,
) -> tuple:
    """Evaluate a dict of {rule_name: threshold} against a report.

    Returns a tuple of RuleResult. Emits MismapQCWarning for failed warning-severity
    rules when emit_warnings=True. Raises ValueError on unknown rule names.
    """
    if not thresholds:
        return ()
    overrides = severity_overrides or {}
    _validate_rule_names(thresholds, overrides)

    # A rule whose check never ran cannot be evaluated from this report. Say so
    # instead of skipping it: a skipped rule would let passes() answer True.
    not_run = []
    for rule, threshold in thresholds.items():
        check, inputs = _RULE_REQUIRES[rule]
        if not _did_run(report, check):
            not_run.append((rule, threshold, check, inputs))
        elif "group_level" in inputs and report.group_level is None:
            not_run.append((rule, threshold, "group_level", inputs))
    if not_run:
        lines = ["This report cannot evaluate these thresholds:"]
        for rule, threshold, what, inputs in not_run:
            if what == "group_level":
                lines.append(f"  - {rule} needs group_level=, and this report "
                             "was built without it")
            else:
                lines.append(f"  - {rule} needs the {what!r} check, which this "
                             "report did not run")
        extra = "".join(f", {i}=..." for i in
                        dict.fromkeys(i for *_, ins in not_run for i in ins))
        wanted = ", ".join(f"{r!r}: {t}" for r, t, *_ in not_run)
        lines += [
            "",
            "Fix: pass the thresholds to qc(), which then runs what they need:",
            f"    report = qc(df{extra}, thresholds={{{wanted}}})",
        ]
        raise ValueError("\n".join(lines))

    for rule in thresholds:
        if rule in _DEPRECATED_RULES:
            _warnings.warn(
                _DEPRECATED_RULES[rule],
                DeprecationWarning,
                stacklevel=_stacklevel_outside_package(),
            )

    results = []
    for rule, threshold in thresholds.items():
        severity = overrides.get(rule, _RULE_DEFAULT_SEVERITY[rule])
        evaluator = _RULE_EVALUATORS[rule]
        try:
            results.append(evaluator(report, float(threshold), severity))
        except _SkipRule as why:
            _warnings.warn(
                f"{rule} was not evaluated: {why}",
                MismapQCWarning,
                stacklevel=_stacklevel_outside_package(),
            )

    out = tuple(results)
    if emit_warnings:
        for r in out:
            if r.severity == "warning" and not r.passed:
                _warnings.warn(
                    f"{r.rule}: threshold {r.threshold}, actual {r.actual:.4g}. {r.detail}",
                    MismapQCWarning,
                    stacklevel=_stacklevel_outside_package(),
                )
    return out

def _rule_min_sample_completeness(report, threshold, severity):
    if report.sample_missing_rate is None:
        raise _SkipRule("the report has no result for it")
    completeness = 1 - report.sample_missing_rate
    min_comp = float(completeness.min())
    passed = min_comp >= threshold
    detail = ""
    if not passed:
        bad = completeness[completeness < threshold].sort_values().head(5)
        detail = "offenders: " + ", ".join(f"{s} ({v:.2f})" for s, v in bad.items())
    return RuleResult("min_sample_completeness", severity, passed, threshold, min_comp, detail)

def _rule_min_sample_completeness_per_group(report, threshold, severity):
    # Deprecated: see _DEPRECATED_RULES. Kept returning its existing value so
    # nobody's thresholds change meaning before the rule is removed.
    if (
        report.sample_outliers is None
        or "group" not in report.sample_outliers.columns
        or report.sample_outliers["group"].isna().all()
    ):
        raise _SkipRule("the outlier table has no group labels")
    df = report.sample_outliers.copy()
    df["completeness"] = 1 - df["missing_rate"]
    by_group = df.groupby("group")["completeness"].min()
    worst = float(by_group.min())
    passed = worst >= threshold
    detail = ""
    if not passed:
        bad = by_group[by_group < threshold].sort_values().head(3)
        detail = "worst groups: " + ", ".join(f"{g} ({v:.2f})" for g, v in bad.items())
    return RuleResult(
        "min_sample_completeness_per_group", severity, passed, threshold, worst, detail
    )

def _rule_min_features_detected(report, threshold, severity):
    if report.feature_detection_rate is None:
        raise _SkipRule("the report has no result for it")
    n_detected = int((report.feature_detection_rate > 0).sum())
    passed = n_detected >= threshold
    return RuleResult(
        "min_features_detected", severity, passed, threshold, float(n_detected), ""
    )

def _rule_max_feature_missing_rate(report, threshold, severity):
    if report.feature_detection_rate is None:
        raise _SkipRule("the report has no result for it")
    miss = 1 - report.feature_detection_rate
    worst = float(miss.max())
    passed = worst <= threshold
    detail = ""
    if not passed:
        bad = miss[miss > threshold].sort_values(ascending=False).head(5)
        detail = f"worst {report._labels['plural']}: " + ", ".join(
            f"{f} ({v:.2f})" for f, v in bad.items()
        )
    return RuleResult(
        "max_feature_missing_rate", severity, passed, threshold, worst, detail
    )

def _evaluable_outliers(report):
    """Outlier rows that could be scored, or skip the rule if there are none.

    A group too small to estimate spread is not evaluable. Reporting it as
    "no outliers" would tell a pipeline the samples were checked when they were
    not, so the rule is skipped instead.
    """
    so = report.sample_outliers
    if so is None or "z_score" not in so.columns:
        raise _SkipRule("the report has no result for it")
    scored = so[so["evaluable"]] if "evaluable" in so.columns else so
    if scored.empty:
        raise _SkipRule(
            "every group has fewer than 3 samples, too few to estimate the spread "
            "of missingness, so no sample could be scored"
        )
    return scored


def _rule_max_sample_outliers(report, threshold, severity):
    scored = _evaluable_outliers(report)
    flagged = scored[scored["flagged"]]
    n = len(flagged)
    passed = n <= threshold
    detail = ""
    if not passed:
        names = list(flagged["sample"].astype(str).head(5))
        suffix = ", ..." if n > 5 else ""
        detail = f"flagged: {', '.join(names)}{suffix}"
    return RuleResult(
        "max_sample_outliers", severity, passed, threshold, float(n), detail
    )


def _rule_max_sample_outlier_zscore(report, threshold, severity):
    # One-sided, like the flagging: only missingness above a sample's peers
    # counts. A sample that lost less than its peers is not a quality problem.
    scored = _evaluable_outliers(report)
    max_z = float(scored["z_score"].max())
    passed = max_z <= threshold
    detail = ""
    if not passed:
        worst = scored[scored["z_score"] > threshold].sort_values(
            "z_score", ascending=False
        ).head(3)
        detail = "highest: " + ", ".join(
            f"{r['sample']} (z={r['z_score']:.2f})" for _, r in worst.iterrows()
        )
    return RuleResult(
        "max_sample_outlier_zscore", severity, passed, threshold, max_z, detail
    )

def _rule_max_mnar_fraction(report, threshold, severity):
    if report.feature_mechanism is None or "mechanism" not in report.feature_mechanism.columns:
        raise _SkipRule("the report has no result for it")
    mech = report.feature_mechanism["mechanism"]
    testable = mech[mech != "INSUFFICIENT"]
    if len(testable) == 0:
        raise _SkipRule(
            "no feature could be classified (all are INSUFFICIENT), so the MNAR "
            "fraction has no denominator"
        )
    n_mnar = int((testable == "MNAR").sum())
    frac = float(n_mnar / len(testable))
    passed = frac <= threshold
    detail = f"{n_mnar} / {len(testable)} testable {report._labels['plural']}"
    return RuleResult(
        "max_mnar_fraction", severity, passed, threshold, frac, detail
    )

def _rule_max_unclassified_fraction(report, threshold, severity):
    if report.feature_mechanism is None or "mechanism" not in report.feature_mechanism.columns:
        raise _SkipRule("the report has no result for it")
    mech = report.feature_mechanism["mechanism"]
    frac = float((mech == "INSUFFICIENT").mean()) if len(mech) else 0.0
    passed = frac <= threshold
    return RuleResult(
        "max_unclassified_fraction", severity, passed, threshold, frac, ""
    )

def _rule_min_group_completeness(report, threshold, severity):
    if report.group_completeness is None:
        raise _SkipRule("the report has no result for it")
    worst = float(report.group_completeness.min())
    passed = worst >= threshold
    detail = ""
    if not passed:
        bad = report.group_completeness[report.group_completeness < threshold]
        bad = bad.sort_values().head(3)
        detail = "worst groups: " + ", ".join(f"{g} ({v:.2f})" for g, v in bad.items())
    return RuleResult(
        "min_group_completeness", severity, passed, threshold, worst, detail
    )

def _rule_max_batch_effect_features(report, threshold, severity):
    if report.batch_test is None or "significant" not in report.batch_test.columns:
        raise _SkipRule("the report has no batch-test table")
    n_sig = int(report.batch_test["significant"].sum())
    passed = n_sig <= threshold
    return RuleResult(
        "max_batch_effect_features", severity, passed, threshold, float(n_sig), ""
    )

def _rule_max_runorder_slope(report, threshold, severity):
    if report.runorder_trend is None or "slope" not in report.runorder_trend:
        raise _SkipRule(
            "a run-order trend needs at least 3 samples with different run-order "
            "values"
        )
    slope = float(abs(report.runorder_trend["slope"]))
    passed = slope <= threshold
    return RuleResult(
        "max_runorder_slope", severity, passed, threshold, slope, ""
    )

_RULE_EVALUATORS = {
    "min_sample_completeness": _rule_min_sample_completeness,
    "min_sample_completeness_per_group": _rule_min_sample_completeness_per_group,
    "min_features_detected": _rule_min_features_detected,
    "max_feature_missing_rate": _rule_max_feature_missing_rate,
    "max_sample_outliers": _rule_max_sample_outliers,
    "max_sample_outlier_zscore": _rule_max_sample_outlier_zscore,
    "max_mnar_fraction": _rule_max_mnar_fraction,
    "max_unclassified_fraction": _rule_max_unclassified_fraction,
    "min_group_completeness": _rule_min_group_completeness,
    "max_batch_effect_features": _rule_max_batch_effect_features,
    "max_runorder_slope": _rule_max_runorder_slope,
}

def qc(
    df: pd.DataFrame,
    *,
    group_level: int | str | None = None,
    run_order=None,
    checks: tuple[str, ...] | None = None,
    thresholds: dict | None = None,
    severity_overrides: dict | None = None,
    outlier_z_threshold: float = 3.5,
    outlier_min_delta: float = 0.10,
    feature_type: str = "PROT",
    verbose: bool = False,
) -> MismapReport:
    """Run a missing-data QC battery and return a MismapReport.

    Parameters
    ----------
    df : DataFrame
        features (rows) x samples (columns). NaN = missing.
    group_level : int or str, optional
        MultiIndex column level for per-group analyses. Required for the
        "batch" check and for per-group outlier z-scoring.
    run_order : array-like, optional
        Per-sample run order (numeric). Required for the "runorder" check.
    checks : tuple of str, optional
        Which checks to run. Available: "completeness", "outliers", "mechanism",
        "codropouts", "batch", "runorder". Left out, qc() runs the first four
        plus any check a threshold needs. Given explicitly, it must include the
        check every threshold needs; otherwise qc() raises ValueError naming
        what is missing.
    thresholds : dict, optional
        Rule name -> threshold value. Triggers rule evaluation. Every rule given
        here is evaluated or raises: a rule whose inputs are missing (no
        ``run_order`` for ``max_runorder_slope``, no ``group_level`` for a
        per-group rule, a batch test on anything but two groups) raises
        ValueError. A rule the data cannot answer, such as outlier rules when
        every group has fewer than 3 samples, is skipped with a
        MismapQCWarning.
    severity_overrides : dict, optional
        Rule name -> "error" | "warning" | "info". Overrides defaults.
    outlier_z_threshold : float
        Robust z-score a sample's missing rate must exceed, against its group, to
        be flagged as an outlier. Used together with ``outlier_min_delta``.
    outlier_min_delta : float
        How far above its group's median missing rate a sample must also be to be
        flagged, as a fraction (0.10 means 10 percentage points). Stops a sample
        that is only trivially worse being flagged in a group that agrees closely.
    feature_type : str
        "PROT" | "GENE" | "PEPTIDE". Stored on the report as ``feature_type`` and
        used to name features in ``summary()``, ``repr()``, ``to_html()`` and
        rule details ("proteins", "genes", "peptides"). Unknown values fall
        back to "PROT", as in the plots.
    verbose : bool
        Print progress per check.

    Returns
    -------
    MismapReport

    Raises
    ------
    ValueError
        An unknown check or rule name, a threshold whose check ``checks=``
        leaves out, or a threshold whose inputs are missing. The message names
        the fix.

    Examples
    --------
    >>> report = qc(df)
    >>> report.passed
    >>> report = qc(df, group_level="Condition")
    >>> report.sample_outliers.query("flagged")
    >>> report = qc(df, thresholds={"min_sample_completeness": 0.6})
"""
    n_features, n_samples = df.shape
    if n_features == 0 or n_samples == 0:
        raise ValueError(
            f"qc() needs at least one feature and one sample; got a "
            f"{n_features} x {n_samples} DataFrame."
        )
    _, groups = _resolve_group_labels(df, group_level)

    thresholds = thresholds or {}
    _validate_rule_names(thresholds, severity_overrides or {})
    checks = _resolve_checks(checks, thresholds)
    problems = _input_problems(thresholds, df, group_level, groups, run_order)
    if problems:
        raise ValueError(
            "These thresholds need inputs that were not given:\n"
            + "\n".join(f"  - {p}" for p in problems)
            + "\n\nOr remove the threshold."
        )
    checks_run = []

    sample_missing_rate = None
    feature_detection_rate = None
    group_completeness = None
    sample_outliers = None
    feature_mechanism = None
    feature_codropouts = None
    batch_test = None
    runorder_trend = None

    if "completeness" in checks:
        checks_run.append("completeness")
        if verbose:
            print("  completeness...")
        sample_missing_rate = df.isna().mean(axis=0)
        feature_detection_rate = df.notna().mean(axis=1)
        if groups is not None:
            completeness_per_sample = 1 - sample_missing_rate.values
            unique = pd.unique(groups)
            group_completeness = pd.Series(
                {
                    g: float(completeness_per_sample[groups == g].mean())
                    for g in unique
                },
                name="group_completeness",
            )

    if "outliers" in checks:
        checks_run.append("outliers")
        if verbose:
            print("  outliers...")
        if sample_missing_rate is None:
            sample_missing_rate = df.isna().mean(axis=0)
        sample_outliers = _compute_sample_outliers(
            df,
            sample_missing_rate,
            groups,
            z_threshold=outlier_z_threshold,
            min_delta=outlier_min_delta,
        )

    if "mechanism" in checks:
        checks_run.append("mechanism")
        if verbose:
            print("  mechanism...")
        feature_mechanism = _classify_mechanism(df)

    if "codropouts" in checks:
        checks_run.append("codropouts")
        if verbose:
            print("  codropouts...")
        feature_codropouts = _top_codropouts(df)

    if "batch" in checks:
        unique = sorted(pd.unique(groups).tolist()) if groups is not None else []
        if len(unique) == 2:
            if verbose:
                print("  batch...")
            batch_test = _batch_missing_test(df, groups, unique[0], unique[1])
            checks_run.append("batch")
        else:
            why = ("group_level was not given" if groups is None
                   else f"group_level={group_level!r} has {len(unique)} groups")
            _warnings.warn(
                f"The 'batch' check was skipped: it compares exactly two groups, "
                f"and {why}.",
                MismapQCWarning,
                stacklevel=_stacklevel_outside_package(),
            )

    if "runorder" in checks and run_order is None:
        _warnings.warn(
            "The 'runorder' check was skipped: run_order was not given.",
            MismapQCWarning,
            stacklevel=_stacklevel_outside_package(),
        )
    if "runorder" in checks and run_order is not None:
        checks_run.append("runorder")
        if verbose:
            print("  runorder...")
        if sample_missing_rate is None:
            sample_missing_rate = df.isna().mean(axis=0)
        runorder_trend = _runorder_trend(sample_missing_rate, run_order)

    report = MismapReport(
        n_features=n_features,
        n_samples=n_samples,
        group_level=group_level,
        feature_type=feature_type,
        sample_missing_rate=sample_missing_rate,
        sample_outliers=sample_outliers,
        feature_detection_rate=feature_detection_rate,
        feature_mechanism=feature_mechanism,
        feature_codropouts=feature_codropouts,
        group_completeness=group_completeness,
        batch_test=batch_test,
        runorder_trend=runorder_trend,
        results=(),
        checks_run=tuple(checks_run),
    )
    if thresholds:
        results = _evaluate_thresholds(
            report, thresholds, severity_overrides, emit_warnings=True
        )
        report = replace(report, results=results)
    return report

def assert_qc(
    df: pd.DataFrame,
    *,
    thresholds: dict,
    severity_overrides: dict | None = None,
    **qc_kwargs,
) -> MismapReport:
    """Run qc() and raise MismapQCFailure on any error-severity failure.

    Meant for pipelines: one call that either returns the report or stops the
    run. Warning-severity failures emit ``MismapQCWarning`` through the
    ``warnings`` module but do not raise.

    Parameters
    ----------
    df : pandas.DataFrame
        Features (rows) x samples (columns). NaN marks a missing value.
    thresholds : dict
        Rule name to threshold, for example ``{"min_sample_completeness": 0.6}``.
        See the threshold-rules table for every rule, its default severity and
        what it needs.
    severity_overrides : dict, optional
        Rule name to "error", "warning" or "info", replacing the default
        severity for this call.
    **qc_kwargs
        Passed on to ``qc()``: ``group_level``, ``run_order``, ``checks`` and
        the rest.

    Returns
    -------
    MismapReport
        The report, when no error-severity rule failed.

    Raises
    ------
    MismapQCFailure
        If any error-severity rule failed. Its ``report`` attribute holds the
        full report.
    ValueError
        As ``qc()`` raises it: an unknown rule or check name, a threshold whose
        check ``checks=`` leaves out, or a missing input such as ``run_order``.

    Examples
    --------
    >>> assert_qc(df, thresholds={"min_sample_completeness": 0.1})
    >>> assert_qc(df, thresholds={"max_mnar_fraction": 0.9}, group_level="Condition")
"""
    report = qc(
        df,
        thresholds=thresholds,
        severity_overrides=severity_overrides,
        **qc_kwargs,
    )
    if not report.passed:
        raise MismapQCFailure(report)
    return report
