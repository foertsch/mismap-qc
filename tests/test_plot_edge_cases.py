"""Edge cases from the pyOpenSci review (#42): inputs that crashed or misdrew."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mismap_qc import missing_abundance_density, missing_matrix


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _grouped(values, groups):
    """features x samples frame with a (group, sample) MultiIndex."""
    samples = [f"S{i}" for i in range(len(groups))]
    cols = pd.MultiIndex.from_arrays([groups, samples], names=["group", "sample"])
    return pd.DataFrame(values, index=[f"F{i}" for i in range(len(values))], columns=cols)


def _levels_frame():
    """Group A has features with 0 and 1 missing; group B with 1 and 2.

    Each level has six features with spread-out means, so every level gets a
    density curve.
    """
    rng = np.random.default_rng(0)
    rows = []
    for a_missing, b_missing in [(0, 1), (1, 2)]:
        for _ in range(6):
            base = rng.normal(10, 2)
            a = [base + rng.normal(0, 0.3) for _ in range(3)]
            b = [base + rng.normal(0, 0.3) for _ in range(3)]
            for j in range(a_missing):
                a[j] = np.nan
            for j in range(b_missing):
                b[j] = np.nan
            rows.append(a + b)
    return _grouped(rows, ["A"] * 3 + ["B"] * 3)


def _curves(ax):
    return {line.get_label(): line.get_color() for line in ax.get_lines()}


# --- missing_abundance_density ---------------------------------------------


def test_density_all_missing_draws_an_empty_figure():
    df = _levels_frame() * np.nan
    fig = missing_abundance_density(df)
    assert isinstance(fig, plt.Figure)
    assert "every value is missing" in " ".join(t.get_text() for t in fig.axes[0].texts)


def test_density_all_missing_facet_leaves_the_others_drawn():
    df = _levels_frame()
    df.loc[:, "A"] = np.nan
    fig = missing_abundance_density(df, groups=df.columns.get_level_values("group"))
    ax_a, ax_b = fig.axes
    assert ax_a.get_lines() == [] and ax_a.texts
    assert set(_curves(ax_b)) == {"1", "2"}


def test_density_without_binning_labels_raw_counts():
    df = _levels_frame()
    fig = missing_abundance_density(df, max_na_levels=None)
    assert set(_curves(fig.axes[0])) == {"1", "3"}


def test_density_bins_high_counts():
    fig = missing_abundance_density(_levels_frame(), max_na_levels=2)
    assert set(_curves(fig.axes[0])) == {"1", "2+"}


def test_density_facets_colour_by_missing_count_not_position():
    """Group A draws levels 0 and 1, group B levels 1 and 2. Level 1 is the
    second curve in A and the first in B; it used to get two colours."""
    df = _levels_frame()
    fig = missing_abundance_density(df, groups=df.columns.get_level_values("group"))
    a, b = (_curves(ax) for ax in fig.axes)
    assert set(a) == {"0", "1"} and set(b) == {"1", "2"}
    assert a["1"] == b["1"]
    assert len({a["0"], a["1"], b["2"]}) == 3


def test_density_shared_legend_lists_every_facets_levels():
    df = _levels_frame()
    fig = missing_abundance_density(df, groups=df.columns.get_level_values("group"))
    (legend,) = fig.legends
    assert [t.get_text() for t in legend.get_texts()] == ["0", "1", "2"]


def test_density_custom_palette_is_indexed_by_level():
    df = _levels_frame()
    palette = ["#111111", "#222222", "#333333"]
    fig = missing_abundance_density(df, groups=df.columns.get_level_values("group"),
                                    palette=palette)
    a, b = (_curves(ax) for ax in fig.axes)
    assert (a["0"], a["1"], b["1"], b["2"]) == ("#111111", "#222222", "#222222", "#333333")


def test_density_identical_values_say_why_nothing_is_drawn():
    """A KDE of identical values is singular. It is skipped, and the panel says
    so instead of showing an empty axis."""
    df = _levels_frame()
    df.loc[:, :] = np.where(df.isna(), np.nan, 5.0)
    fig = missing_abundance_density(df)
    assert fig.axes[0].get_lines() == []
    assert "fewer than 2 distinct values" in fig.axes[0].texts[0].get_text()


# --- missing_matrix ---------------------------------------------------------


@pytest.mark.parametrize("backend", ["pdf", "svg"])
def test_missing_matrix_draws_on_backends_without_get_renderer(backend, tmp_path):
    """Grouped columns add legends, whose layout asked the canvas for a renderer.
    The pdf and svg canvases have none."""
    from matplotlib.backends import backend_pdf, backend_svg

    canvas = {"pdf": backend_pdf.FigureCanvasPdf, "svg": backend_svg.FigureCanvasSVG}[backend]
    assert not hasattr(canvas, "get_renderer")
    df = _levels_frame()
    original = plt.switch_backend
    current = matplotlib.get_backend()
    try:
        original(backend)
        fig = missing_matrix(df, save=str(tmp_path / f"m.{backend}"))
    finally:
        original(current)
    assert isinstance(fig, plt.Figure)
    assert (tmp_path / f"m.{backend}").stat().st_size > 0


# --- empty frames -----------------------------------------------------------


@pytest.mark.parametrize("shape", [(0, 4), (4, 0)])
def test_missing_matrix_rejects_an_empty_frame_clearly(shape):
    """It raised ZeroDivisionError (no rows) or an empty-reduction ValueError
    (no columns)."""
    with pytest.raises(ValueError, match=r"needs at least one feature and one sample"):
        missing_matrix(pd.DataFrame(np.ones(shape)))


@pytest.mark.parametrize("shape", [(0, 4), (4, 0)])
def test_missing_matrix_html_rejects_an_empty_frame_clearly(shape):
    pytest.importorskip("plotly")
    from mismap_qc import missing_matrix_html

    with pytest.raises(ValueError, match=r"missing_matrix_html\(\) needs at least one"):
        missing_matrix_html(pd.DataFrame(np.ones(shape)))
