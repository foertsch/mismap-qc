"""Type-level check that the return_data overloads narrow the return type.

Not a pytest module: mypy checks it (see ``[tool.mypy] files``). A typed caller
should get a Figure without return_data and a (Figure, DataFrame) tuple with
return_data=True, without narrowing ``Figure | tuple[Figure, DataFrame]`` by hand.
"""
from __future__ import annotations

from typing import assert_type

import matplotlib.pyplot as plt
import pandas as pd

from mismap_qc import (
    comissing_heatmap,
    completeness_bars,
    completeness_violin,
    detection_waterfall,
    missing_matrix,
    missing_runorder,
    missing_upset,
)


def check(df: pd.DataFrame, flag: bool) -> None:
    assert_type(missing_matrix(df), plt.Figure)
    assert_type(missing_matrix(df, return_data=True), tuple[plt.Figure, pd.DataFrame])
    assert_type(missing_matrix(df, return_data=flag), plt.Figure | tuple[plt.Figure, pd.DataFrame])

    assert_type(completeness_bars(df, "group"), plt.Figure)
    assert_type(completeness_bars(df, "group", return_data=True), tuple[plt.Figure, pd.DataFrame])

    assert_type(completeness_violin(df, "group"), plt.Figure)
    assert_type(completeness_violin(df, "group", return_data=True), tuple[plt.Figure, pd.DataFrame])

    assert_type(detection_waterfall(df), plt.Figure)
    assert_type(detection_waterfall(df, return_data=True), tuple[plt.Figure, pd.DataFrame])

    assert_type(missing_runorder(df), plt.Figure)
    assert_type(missing_runorder(df, return_data=True), tuple[plt.Figure, pd.DataFrame])

    assert_type(comissing_heatmap(df), plt.Figure)
    assert_type(comissing_heatmap(df, return_data=True), tuple[plt.Figure, pd.DataFrame])

    assert_type(missing_upset(df), plt.Figure)
    assert_type(missing_upset(df, return_data=True), tuple[plt.Figure, pd.DataFrame])
