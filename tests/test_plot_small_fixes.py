"""Smaller plot fixes from the pyOpenSci review (#42, part 3)."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from mismap_qc import (
    comissing_heatmap,
    completeness_bars,
    completeness_violin,
    detection_waterfall,
    missing_runorder,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _flat():
    """Six features x four samples; F0 is missing in S0 and S1, F1 in S2."""
    values = np.ones((6, 4))
    values[0, :2] = np.nan
    values[1, 2] = np.nan
    return pd.DataFrame(values, index=[f"F{i}" for i in range(6)],
                        columns=[f"S{i}" for i in range(4)])


def _grouped():
    df = _flat()
    df.columns = pd.MultiIndex.from_tuples(
        [("A", "S0"), ("A", "S1"), ("B", "S2"), ("B", "S3")], names=["group", "sample"]
    )
    return df


# --- one label for the ungrouped case --------------------------------------


@pytest.mark.parametrize("plot", [completeness_bars, completeness_violin])
def test_flat_columns_return_the_label_the_plot_shows(plot):
    _, table = plot(_flat(), None, return_data=True)
    assert set(table["group"]) == {"All samples"}


def test_flat_columns_plot_label():
    fig = completeness_bars(_flat(), None)
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == ["All samples"]


# --- detection_waterfall return_data carries its groups ---------------------


def test_waterfall_data_ungrouped_has_one_group():
    _, table = detection_waterfall(_flat(), return_data=True)
    assert list(table.columns) == ["feature", "group", "detection_rate", "rank"]
    assert set(table["group"]) == {"All samples"}
    assert table["rank"].tolist() == list(range(1, 7))


def test_waterfall_data_grouped_has_one_curve_per_group():
    """The plot draws one curve per group and no pooled curve; the table used to
    hold only the pooled one."""
    df = _grouped()
    _, table = detection_waterfall(df, group_level="group", return_data=True)
    assert table["group"].unique().tolist() == ["A", "B"]
    for g in ("A", "B"):
        part = table[table["group"] == g]
        expected = df[g].notna().mean(axis=1).sort_values(ascending=False)
        assert part["detection_rate"].tolist() == expected.tolist()
        assert part["rank"].tolist() == list(range(1, 7))
    a = table[table["group"] == "A"].set_index("feature")["detection_rate"]
    assert a["F0"] == 0.0 and a["F1"] == 1.0


# --- comissing_heatmap subtitle ---------------------------------------------


def _bbox(fig, artist):
    return artist.get_window_extent(fig.canvas.get_renderer())


def test_comissing_subtitle_sits_between_title_and_axes():
    df = _flat()
    df.iloc[2, 0] = np.nan  # a second feature with missing values to pair up
    fig = comissing_heatmap(df, title="A title", subtitle="A subtitle")
    fig.canvas.draw()
    ax = fig.axes[0]
    (sub,) = [t for t in ax.texts if t.get_text() == "A subtitle"]
    title, subtitle, axes = _bbox(fig, ax.title), _bbox(fig, sub), ax.get_window_extent()
    assert subtitle.y1 <= title.y0, "subtitle overlaps the title"
    assert subtitle.y0 >= axes.y1 - 1, "subtitle overlaps the axes"


# --- missing_runorder with times --------------------------------------------


@pytest.mark.parametrize("run_order", [
    pd.date_range("2026-01-05", periods=4, freq="D"),
    pd.Series(pd.date_range("2026-01-05 08:00", periods=4, freq="h")),
    list(pd.date_range("2026-01-05", periods=4, freq="D")),
])
def test_runorder_accepts_times(run_order):
    fig, table = missing_runorder(_flat(), run_order=run_order, smooth_window=2,
                                  return_data=True)
    times = pd.DatetimeIndex(pd.Series(run_order))
    ax = fig.axes[0]
    left, right = ax.get_xlim()
    assert left < mdates.date2num(times.min()) and right > mdates.date2num(times.max())
    assert isinstance(ax.xaxis.get_major_formatter(), mdates.ConciseDateFormatter)
    assert pd.api.types.is_datetime64_any_dtype(table["run_order"])
    assert list(table["run_order"]) == list(times)


def test_runorder_times_with_groups_and_a_gap():
    times = pd.to_datetime(["2026-01-05 08:00", "2026-01-05 09:00",
                            "2026-02-20 08:00", "2026-02-20 09:00"])
    fig = missing_runorder(_grouped(), run_order=times, group_level="group",
                           smooth_window=2)
    assert len(fig.axes[0].collections) == 2  # one scatter per group


def test_runorder_numeric_is_unchanged():
    fig = missing_runorder(_flat(), run_order=[1, 2, 3, 4])
    assert fig.axes[0].get_xlim() == (0.5, 4.5)


# --- completeness_bars orientation ------------------------------------------


def test_bars_reject_an_unknown_orientation():
    with pytest.raises(ValueError, match="orientation must be"):
        completeness_bars(_grouped(), "group", orientation="diagonal")


def test_runorder_times_with_a_time_zone_keep_the_clock_time():
    times = pd.date_range("2026-01-05 08:00", periods=4, freq="h", tz="Europe/Zurich")
    fig, table = missing_runorder(_flat(), run_order=times, return_data=True)
    xs = fig.axes[0].collections[0].get_offsets()[:, 0]
    assert mdates.num2date(xs[0]).hour == 8  # 08:00 local, not 07:00 UTC
    assert table["run_order"].dt.tz is not None  # the data keeps the zone
