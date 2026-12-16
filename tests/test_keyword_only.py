"""Arguments after df are keyword-only, with a deprecation cycle (#53).

detection_waterfall() and missing_runorder() took all eleven arguments after
``df`` by position. Their signatures are keyword-only now; positional calls keep
working for one cycle with a DeprecationWarning. completeness_bars() and
completeness_violin() keep the required ``group_level`` positional.
"""
from __future__ import annotations

import inspect
import warnings

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mismap_qc import (
    completeness_bars,
    completeness_violin,
    detection_waterfall,
    missing_runorder,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _df():
    values = np.ones((6, 4))
    values[0, :2] = np.nan
    values[1, 2] = np.nan
    cols = pd.MultiIndex.from_tuples(
        [("A", "S0"), ("A", "S1"), ("B", "S2"), ("B", "S3")], names=["group", "sample"]
    )
    return pd.DataFrame(values, index=[f"F{i}" for i in range(6)], columns=cols)


@pytest.mark.parametrize("func", [detection_waterfall, missing_runorder])
def test_signature_is_keyword_only_after_df(func):
    params = list(inspect.signature(func).parameters.values())
    assert params[0].name == "df"
    assert all(p.kind is p.KEYWORD_ONLY for p in params[1:])


@pytest.mark.parametrize("func", [detection_waterfall, missing_runorder])
def test_keyword_calls_do_not_warn(func):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        func(_df(), group_level="group", return_data=True)


def test_positional_waterfall_warns_and_still_works():
    df = _df()
    with pytest.warns(DeprecationWarning, match=r"thresholds, group_level .* by keyword"):
        _, old = detection_waterfall(df, [0.5], "group", return_data=True)
    _, new = detection_waterfall(df, thresholds=[0.5], group_level="group", return_data=True)
    pd.testing.assert_frame_equal(old, new)


def test_positional_runorder_warns_and_still_works():
    df = _df()
    with pytest.warns(DeprecationWarning, match=r"run_order to missing_runorder\(\)"):
        _, old = missing_runorder(df, [4, 3, 2, 1], return_data=True)
    _, new = missing_runorder(df, run_order=[4, 3, 2, 1], return_data=True)
    pd.testing.assert_frame_equal(old, new)


def test_deprecation_points_at_the_caller():
    with pytest.warns(DeprecationWarning) as record:
        detection_waterfall(_df(), None)
    assert record[0].filename == __file__


def test_too_many_positional_arguments_is_a_type_error():
    with pytest.raises(TypeError, match="at most 12 positional arguments"):
        detection_waterfall(_df(), *([None] * 12))


def test_positional_and_keyword_for_one_argument_is_a_type_error():
    with pytest.raises(TypeError, match="multiple values for argument 'thresholds'"):
        detection_waterfall(_df(), [0.5], thresholds=[0.5])


@pytest.mark.parametrize("func", [completeness_bars, completeness_violin])
def test_required_group_level_stays_positional(func):
    """A required second argument may stay positional (CONTRIBUTING)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        func(_df(), "group")
