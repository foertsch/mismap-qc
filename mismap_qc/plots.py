"""Plot functions. Each returns a Figure; with return_data=True, returns (Figure, DataFrame)."""
from __future__ import annotations

import inspect
import math
import warnings as _warnings
from contextlib import contextmanager
from typing import Literal, cast, overload

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from scipy.cluster import hierarchy

from ._core import (
    _PALETTES,  # noqa: F401
    FEATURE_TYPES,  # noqa: F401
    _assign_colors,
    _clean_ax,
    _get_feature_labels,
    _keyword_only_after_df,
    _require_features_and_samples,
    _resolve_color_overrides,
)
from .stats import _classify_mechanism, _comissing_matrix, _upset_intersections

# pandas 3.1 warns with Pandas4Warning about upsetplot's internal inplace= calls;
# older pandas has no such class.
_PANDAS4_WARNING = getattr(pd.errors, "Pandas4Warning", None)

# missing_matrix labels every row up to this many features. Past it the rows are
# unlabelled, so the auto-sized height stops growing at _MAX_AUTO_HEIGHT.
_ROW_LABEL_LIMIT = 120
_MAX_AUTO_HEIGHT = 12.0

def _is_time(values) -> bool:
    """True if a run order holds times (datetime64 or Timestamps)."""
    if values is None:
        return False
    return pd.api.types.is_datetime64_any_dtype(pd.Series(values))


def _as_naive_times(values) -> np.ndarray:
    """datetime64 values for matplotlib. Time zones are dropped, keeping the
    local clock time, so the axis shows the times as written."""
    times = pd.DatetimeIndex(pd.Series(values))
    if times.tz is not None:
        times = times.tz_localize(None)
    return times.to_numpy()


def _auto_matrix_figsize(n_genes: int, n_samples: int, n_ann: int,
                         spark_side: bool) -> tuple[float, float]:
    """The figure size missing_matrix picks when figsize is None."""
    w = max(10, n_samples * 0.35 + 4) + (2 if spark_side else 0)
    h = max(6, n_genes * 0.12 + 2 + n_ann * 0.4)
    if n_genes > _ROW_LABEL_LIMIT:
        # unlabelled rows need no height of their own; 3,000 rows would
        # otherwise give a figure over 360 in tall
        h = min(h, _MAX_AUTO_HEIGHT)
    return (float(w), float(h))

@overload
def missing_matrix(
    df: pd.DataFrame,
    *,
    title: str = "",
    subtitle: str = "",
    feature_type: str = "PROT",
    annotation_levels: list[int] | None = None,
    annotation_colors: dict[int | str, dict[str, str]] | None = None,
    label_level: int = -1,
    sort_features: str | None = "descending",
    cluster_samples: bool = True,
    cluster_method: str = "average",
    show_dendrogram: bool = True,
    color_present: str | tuple = "#2d2d2d",
    color_missing: str | tuple = "#f0f0f0",
    invert: bool = False,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    fontsize_legend: int | None = None,
    fontsize_rows: int | None = None,
    fontsize_cols: int | None = None,
    fontsize_annotations: int | None = None,
    completeness: str = "below",
    completeness_threshold: float | None = None,
    legend_loc: str = "upper right",
    group_summary: int | str | None = None,
    split_by: int | str | None = None,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[False] = False,
) -> plt.Figure: ...


@overload
def missing_matrix(
    df: pd.DataFrame,
    *,
    title: str = "",
    subtitle: str = "",
    feature_type: str = "PROT",
    annotation_levels: list[int] | None = None,
    annotation_colors: dict[int | str, dict[str, str]] | None = None,
    label_level: int = -1,
    sort_features: str | None = "descending",
    cluster_samples: bool = True,
    cluster_method: str = "average",
    show_dendrogram: bool = True,
    color_present: str | tuple = "#2d2d2d",
    color_missing: str | tuple = "#f0f0f0",
    invert: bool = False,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    fontsize_legend: int | None = None,
    fontsize_rows: int | None = None,
    fontsize_cols: int | None = None,
    fontsize_annotations: int | None = None,
    completeness: str = "below",
    completeness_threshold: float | None = None,
    legend_loc: str = "upper right",
    group_summary: int | str | None = None,
    split_by: int | str | None = None,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[True],
) -> tuple[plt.Figure, pd.DataFrame]: ...


@overload
def missing_matrix(
    df: pd.DataFrame,
    *,
    title: str = "",
    subtitle: str = "",
    feature_type: str = "PROT",
    annotation_levels: list[int] | None = None,
    annotation_colors: dict[int | str, dict[str, str]] | None = None,
    label_level: int = -1,
    sort_features: str | None = "descending",
    cluster_samples: bool = True,
    cluster_method: str = "average",
    show_dendrogram: bool = True,
    color_present: str | tuple = "#2d2d2d",
    color_missing: str | tuple = "#f0f0f0",
    invert: bool = False,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    fontsize_legend: int | None = None,
    fontsize_rows: int | None = None,
    fontsize_cols: int | None = None,
    fontsize_annotations: int | None = None,
    completeness: str = "below",
    completeness_threshold: float | None = None,
    legend_loc: str = "upper right",
    group_summary: int | str | None = None,
    split_by: int | str | None = None,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]: ...


def missing_matrix(
    df: pd.DataFrame,
    *,
    title: str = "",
    subtitle: str = "",
    feature_type: str = "PROT",
    annotation_levels: list[int] | None = None,
    annotation_colors: dict[int | str, dict[str, str]] | None = None,
    label_level: int = -1,
    sort_features: str | None = "descending",
    cluster_samples: bool = True,
    cluster_method: str = "average",
    show_dendrogram: bool = True,
    color_present: str | tuple = "#2d2d2d",
    color_missing: str | tuple = "#f0f0f0",
    invert: bool = False,
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    fontsize_legend: int | None = None,
    fontsize_rows: int | None = None,
    fontsize_cols: int | None = None,
    fontsize_annotations: int | None = None,
    completeness: str = "below",
    completeness_threshold: float | None = None,
    legend_loc: str = "upper right",
    group_summary: int | str | None = None,
    split_by: int | str | None = None,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]:
    """
    Pretty missing-data matrix with multi-level sample annotations.

    Parameters
    ----------
    df : DataFrame
        Features (rows) x Samples (columns). Use MultiIndex columns for
        annotation strips; level names become strip labels automatically.
        NaN = missing / not detected.
    title : str
        Figure title (empty string = no title).
    subtitle : str
        Secondary line below title for dataset metadata.
    feature_type : str
        Type of features: "PROT", "GENE", or "PEPTIDE". Used for labels.
    annotation_levels : list[int] | None
        Column-index levels to show as colour bars. Default: all levels
        except the innermost (used for tick labels).
    annotation_colors : dict | None
        Custom colours for annotation levels. Keys are level indices (int)
        or level names (str). Values are dicts mapping factor levels to
        hex colours.
    label_level : int
        Column level for x-axis tick labels (-1 = innermost).
    sort_features : "ascending" | "descending" | None
        Sort features by completeness. Default "descending".
    cluster_samples : bool
        Cluster samples by nullity pattern (default True).
    cluster_method : str
        scipy linkage method (default "average").
    show_dendrogram : bool
        Draw dendrogram above annotations (default True).
    color_present, color_missing : colour spec
        Colours for detected vs missing cells.
    invert : bool
        Swap present and missing colours. When ``True``, missing cells are dark
        and present cells are light — the inverse of the default.
    figsize : tuple | None
        Figure size; auto-calculated if None, with the height capped at 12 in
        once there are too many features (over 120) to label every row. With
        ``split_by`` it is the size of the whole figure, title included, shared
        equally across the panels.
    fontsize : int
        Base font size used as fallback (default 10).
    fontsize_legend : int | None
        Font size for legend entries.
    fontsize_rows : int | None
        Font size for row (feature) labels.
    fontsize_cols : int | None
        Font size for column (sample) labels.
    fontsize_annotations : int | None
        Font size for annotation strip labels.
    completeness : "below" | "side"
        Where to place the completeness sparkline.
    completeness_threshold : float | None
        Draw a threshold line on the sparkline at this value (0-1).
        E.g. 0.5 draws a line at 50% completeness.
    legend_loc : str
        Corner for the annotation legends: "upper right", "upper left",
        "lower right", "lower left" (default "upper right").
    group_summary : int | str | None
        Column level (int index or str name) to group by for a per-group
        completeness summary printed to the console. Only works when there
        is more than one factor level. Default None (disabled).
    split_by : int | str | None
        Split the matrix into side-by-side panels by this column level
        (int index or str name). Each factor value gets its own panel.
    save : str | None
        Save figure to this path if set.
    dpi : int
        Save resolution (default 150).
    return_data : bool
        Return ``(Figure, DataFrame)`` instead of the Figure alone. The
        table's columns are [feature, sample, missing].

    Returns
    -------
    matplotlib.figure.Figure or tuple of (Figure, DataFrame)
        The figure, or with ``return_data=True`` the figure and its data
        table [feature, sample, missing].

    Examples
    --------
    >>> fig = missing_matrix(df, title="Protein detection")
    >>> fig = missing_matrix(df, cluster_samples=False, sort_features=None)
    >>> fig = missing_matrix(df, split_by="Condition", annotation_levels=[0])
    >>> fig, table = missing_matrix(df, return_data=True)
"""
    _require_features_and_samples(df, "missing_matrix")
    if invert:
        color_present, color_missing = color_missing, color_present

    # -- handle split_by by delegating to sub-calls -------------------------
    if split_by is not None:
        _split_fig = _split_matrix(
            df, split_by=split_by, title=title, subtitle=subtitle,
            feature_type=feature_type,
            annotation_levels=annotation_levels,
            annotation_colors=annotation_colors,
            label_level=label_level, sort_features=sort_features,
            cluster_samples=cluster_samples, cluster_method=cluster_method,
            show_dendrogram=show_dendrogram,
            color_present=color_present, color_missing=color_missing,
            figsize=figsize, fontsize=fontsize,
            fontsize_legend=fontsize_legend, fontsize_rows=fontsize_rows,
            fontsize_cols=fontsize_cols, fontsize_annotations=fontsize_annotations,
            completeness=completeness,
            completeness_threshold=completeness_threshold,
            legend_loc=legend_loc, group_summary=group_summary,
            save=save, dpi=dpi,
        )
        if return_data:
            return _split_fig, _data_missing_matrix(df)
        return _split_fig

    # -- resolve font sizes -------------------------------------------------
    fs_legend = fontsize_legend if fontsize_legend is not None else fontsize - 2
    fs_cols = fontsize_cols if fontsize_cols is not None else max(4, fontsize - 3)
    fs_ann = fontsize_annotations if fontsize_annotations is not None else fontsize - 1

    # -- resolve multi-index ------------------------------------------------
    has_mi = isinstance(df.columns, pd.MultiIndex)
    n_levels = df.columns.nlevels if has_mi else 1

    if annotation_levels is None:
        annotation_levels = list(range(n_levels - 1)) if has_mi and n_levels > 1 else []

    level_names = []
    if has_mi:
        for lv in annotation_levels:
            name = df.columns.names[lv]
            level_names.append(name if name is not None else f"Level {lv}")
    n_ann = len(annotation_levels)

    _color_overrides = _resolve_color_overrides(annotation_colors, df.columns)

    # -- nullity mask, sort, cluster ----------------------------------------
    z = df.notnull().values.astype(np.int8)
    n_genes, n_samples = z.shape

    if sort_features == "ascending":
        row_order = np.argsort(z.sum(axis=1))
    elif sort_features == "descending":
        row_order = np.argsort(z.sum(axis=1))[::-1]
    else:
        row_order = np.arange(n_genes)

    col_linkage = None

    if cluster_samples and n_samples > 1:
        col_linkage = hierarchy.linkage(z.T, method=cluster_method)
        col_order = hierarchy.leaves_list(col_linkage)
    else:
        col_order = np.arange(n_samples)

    z = z[np.ix_(row_order, col_order)]
    df = df.iloc[row_order, col_order]

    # -- resolve row font size ----------------------------------------------
    if fontsize_rows is not None:
        fs_rows = fontsize_rows
    elif n_genes <= _ROW_LABEL_LIMIT:
        fs_rows = max(3, min(fontsize - 2, int(300 / n_genes)))
    else:
        fs_rows = fontsize - 2

    # -- figure layout ------------------------------------------------------
    show_spark = completeness in ("below", "side")
    spark_below = completeness == "below"
    spark_side = completeness == "side"
    show_dend = show_dendrogram and col_linkage is not None

    if figsize is None:
        figsize = _auto_matrix_figsize(n_genes, n_samples, n_ann, spark_side)

    parts: list[tuple[str, float]] = []
    matrix_h = max(6, n_genes * 0.08)
    # keep each annotation strip tall enough to hold its own label: 0.4 is a
    # sub-pixel sliver on tall matrices (label spills into the row above), so
    # scale it with the matrix while preserving the old value for small data.
    ann_h = max(0.4, matrix_h * 0.02)
    if show_dend:
        # scaled like the strips below: a fixed 2.0 flattens to a line once a
        # tall matrix sits in a capped or user-sized figure (no change under
        # ~250 rows)
        parts.append(("dend", max(2.0, matrix_h * 0.1)))
    for lv in annotation_levels:
        parts.append((f"ann_{lv}", ann_h))
    parts.append(("matrix", matrix_h))
    if show_spark and spark_below:
        # scale the completeness sparkline with the matrix so it stays readable
        # on tall matrices (1.2 renders as a few px against ~150 matrix units)
        parts.append(("spark", max(1.2, matrix_h * 0.045)))

    if "right" in legend_loc:
        gs_left, gs_right = 0.15, 0.82
    else:
        gs_left, gs_right = 0.22, 0.95

    fig = plt.figure(figsize=figsize, facecolor="white")

    if spark_side:
        outer = gridspec.GridSpec(
            1, 2, width_ratios=[15, 1], wspace=0.08,
            left=gs_left, right=gs_right, top=0.92, bottom=0.06,
        )
        gs: gridspec.GridSpecBase = gridspec.GridSpecFromSubplotSpec(
            len(parts), 1,
            height_ratios=[p[1] for p in parts],
            hspace=0.02, subplot_spec=outer[0],
        )
        gs_spark = outer[1]
    else:
        gs = gridspec.GridSpec(
            len(parts), 1,
            height_ratios=[p[1] for p in parts],
            hspace=0.02, left=gs_left, right=gs_right, top=0.92, bottom=0.06,
        )

    axes = {name: fig.add_subplot(gs[i]) for i, (name, _) in enumerate(parts)}

    # -- title + subtitle ---------------------------------------------------
    if title:
        y_title = 0.97
        fig.suptitle(title, fontsize=fontsize + 4, fontweight="bold", y=y_title)
        if subtitle:
            fig.text(0.5, y_title - 0.03, subtitle, ha="center", va="top",
                     fontsize=fontsize, color="#666666", style="italic")

    # -- dendrogram ---------------------------------------------------------
    if show_dend:
        ax = axes["dend"]
        hierarchy.dendrogram(
            col_linkage, orientation="top", no_labels=True,
            link_color_func=lambda _: "#555555",
            above_threshold_color="#555555", ax=ax,
        )
        ax.set_xlim(-0.5, n_samples * 10 - 0.5)
        _clean_ax(ax)
        # bare dendrogram (clustermap convention): no axis label or distance
        # ticks — they only crowd the "batch" strip on this thin row.
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)

    # -- annotation strips --------------------------------------------------
    legend_handles: list[tuple[str, list[mpatches.Patch]]] = []

    for idx, lv in enumerate(annotation_levels):
        ax = axes[f"ann_{lv}"]
        labels = (np.array(df.columns.get_level_values(lv)) if has_mi
                  else np.array(df.columns.astype(str)))

        rgb_row, cmap = _assign_colors(labels, idx, _color_overrides.get(lv))
        ax.imshow(
            rgb_row.reshape(1, -1, 3), aspect="auto", interpolation="none",
            extent=(-0.5, n_samples - 0.5, 0, 1),
        )
        ax.set_xlim(-0.5, n_samples - 0.5)
        _clean_ax(ax)
        lname = level_names[idx] if idx < len(level_names) else ""
        ax.set_ylabel(lname, fontsize=fs_ann, rotation=0,
                      ha="right", va="center", labelpad=10)

        patches = [mpatches.Patch(facecolor=c, edgecolor="#888", linewidth=0.5,
                                  label=str(lab)) for lab, c in cmap.items()]
        legend_handles.append((lname, patches))

    # -- nullity matrix -----------------------------------------------------
    ax_mat = axes["matrix"]
    c_p = np.array(mpl.colors.to_rgb(color_present), dtype=np.float32)
    c_m = np.array(mpl.colors.to_rgb(color_missing), dtype=np.float32)
    mask3d = z[:, :, np.newaxis].astype(np.float32)
    rgb_mat = mask3d * c_p + (1.0 - mask3d) * c_m

    ax_mat.imshow(
        rgb_mat, aspect="auto", interpolation="none",
        extent=(-0.5, n_samples - 0.5, n_genes - 0.5, -0.5),
    )

    if n_samples > 1:
        ax_mat.vlines(
            np.arange(0.5, n_samples - 0.5), -0.5, n_genes - 0.5,
            colors="white", linewidths=0.3,
        )

    # X tick labels — draw them on the lowest panel (the sparkline when it sits
    # below, otherwise the matrix) so rotated labels never overlap the panel
    # beneath them.
    sample_labels = (df.columns.get_level_values(label_level) if has_mi
                     else df.columns.astype(str))
    labels_on_matrix = not (show_spark and spark_below)
    ax_mat.set_xticks(range(n_samples))
    if n_samples <= 80 and labels_on_matrix:
        ax_mat.set_xticklabels(sample_labels, rotation=90,
                               fontsize=fs_cols, ha="center")
        ax_mat.xaxis.tick_bottom()
    else:
        ax_mat.set_xticklabels([])

    # Y tick labels
    if n_genes <= _ROW_LABEL_LIMIT:
        ax_mat.set_yticks(range(n_genes))
        ax_mat.set_yticklabels(df.index, fontsize=fs_rows)
    else:
        ax_mat.set_yticks([0, n_genes - 1])
        ax_mat.set_yticklabels(["1", str(n_genes)], fontsize=fs_rows)

    ax_mat.tick_params(axis="both", length=0)
    for sp in ax_mat.spines.values():
        sp.set_visible(False)

    # -- completeness sparkline ---------------------------------------------
    if show_spark:
        comp = z.sum(axis=0) / n_genes

        if spark_below:
            ax_sp = axes["spark"]
            xs = np.arange(n_samples)
            ax_sp.fill_between(xs, comp, alpha=0.25, color=color_present)
            ax_sp.plot(xs, comp, color=color_present, linewidth=1.2)
            ax_sp.set_xlim(-0.5, n_samples - 0.5)
            ax_sp.set_ylim(0, 1.05)
            ax_sp.set_ylabel("Completeness", fontsize=fs_ann,
                             rotation=0, ha="right", va="center", labelpad=10)
            ax_sp.set_yticks([0, 1])
            ax_sp.tick_params(axis="y", labelsize=fs_legend)
            # sample labels live here (bottom-most panel), not on the matrix;
            # the "Samples" title only stands in when there are too many to label
            ax_sp.set_xticks(range(n_samples))
            if n_samples <= 80:
                ax_sp.set_xticklabels(sample_labels, rotation=90,
                                      fontsize=fs_cols, ha="center")
            else:
                ax_sp.set_xticklabels([])
                ax_sp.set_xlabel("Samples", fontsize=fs_ann)
            ax_sp.tick_params(axis="x", length=0)
            ax_sp.spines["top"].set_visible(False)
            ax_sp.spines["right"].set_visible(False)
            ax_sp.spines["bottom"].set_visible(False)
            ax_sp.grid(axis="y", color="#eee", linewidth=0.5)
            if completeness_threshold is not None:
                ax_sp.axhline(completeness_threshold, color="#CC4444",
                              linestyle="--", linewidth=1.0, alpha=0.8)

        elif spark_side:
            ax_sp = fig.add_subplot(gs_spark)
            gene_comp = z.sum(axis=1) / n_samples
            ys = np.arange(n_genes)
            ax_sp.fill_betweenx(ys, gene_comp, alpha=0.25, color=color_present)
            ax_sp.plot(gene_comp, ys, color=color_present, linewidth=1.2)
            ax_sp.set_ylim(n_genes - 0.5, -0.5)
            ax_sp.set_xlim(0, 1.05)
            ax_sp.set_xlabel("Completeness", fontsize=fs_ann)
            ax_sp.tick_params(axis="x", labelsize=fs_legend)
            ax_sp.tick_params(axis="y", labelleft=False, length=0)
            ax_sp.spines["top"].set_visible(False)
            ax_sp.spines["right"].set_visible(False)
            ax_sp.spines["left"].set_visible(False)
            ax_sp.grid(axis="x", color="#eee", linewidth=0.5)
            if completeness_threshold is not None:
                ax_sp.axvline(completeness_threshold, color="#CC4444",
                              linestyle="--", linewidth=1.0, alpha=0.8)

    # -- legends (tightly stacked in chosen corner) -------------------------
    legend_handles.append(("", [
        mpatches.Patch(facecolor=color_present, edgecolor="#888",
                       linewidth=0.5, label="Detected"),
        mpatches.Patch(facecolor=color_missing, edgecolor="#888",
                       linewidth=0.5, label="Missing"),
    ]))

    _LOC_MAP = {
        "upper right":  (0.83, "top"),
        "upper left":   (0.01, "top"),
        "lower right":  (0.83, "bottom"),
        "lower left":   (0.01, "bottom"),
    }
    loc_x, loc_valign = _LOC_MAP.get(legend_loc, _LOC_MAP["upper right"])

    drawn_legs = []
    for lname, patches in legend_handles:
        leg = fig.legend(
            handles=patches,
            title=lname if lname else None,
            title_fontsize=fs_legend + 1, fontsize=fs_legend,
            loc="center left" if "right" in legend_loc else "center right",
            bbox_to_anchor=(loc_x, 0.5),
            frameon=True, fancybox=True, edgecolor="#ccc",
            borderpad=0.4, labelspacing=0.3, handletextpad=0.4,
        )
        leg._legend_box.align = "left"  # type: ignore[attr-defined]  # private mpl attr, no stub
        fig.add_artist(leg)
        drawn_legs.append(leg)

    fig.canvas.draw_idle()
    leg_heights = []
    for leg in drawn_legs:
        # No renderer argument: matplotlib then finds one itself. Asking the
        # canvas (fig.canvas.get_renderer()) fails on the pdf and svg backends.
        bb = leg.get_window_extent()
        bb_fig = bb.transformed(fig.transFigure.inverted())
        leg_heights.append(bb_fig.height)

    gap = 0.01
    if loc_valign == "top":
        y_cursor = 0.95
        for leg, lh in zip(drawn_legs, leg_heights):
            leg.set_bbox_to_anchor((loc_x, y_cursor - lh / 2),
                                   transform=fig.transFigure)
            y_cursor -= lh + gap
    else:
        y_cursor = 0.05
        for leg, lh in reversed(list(zip(drawn_legs, leg_heights))):
            leg.set_bbox_to_anchor((loc_x, y_cursor + lh / 2),
                                   transform=fig.transFigure)
            y_cursor += lh + gap

    # -- per-group completeness summary (printed to console) -----------------
    if group_summary is not None and has_mi:
        # Resolve the group level
        if isinstance(group_summary, str):
            grp_lv = list(df.columns.names).index(group_summary)
        else:
            grp_lv = group_summary
        labels = np.array(df.columns.get_level_values(grp_lv))
        groups = list(dict.fromkeys(labels))
        if len(groups) > 1:
            grp_name = df.columns.names[grp_lv] or f"Level {grp_lv}"
            print(f"\nGroup Completeness ({grp_name})")
            print("-" * 32)
            for group in groups:
                mask = labels == group
                grp_comp = z[:, mask].sum() / (n_genes * mask.sum()) if mask.any() else 0
                n_samp = mask.sum()
                print(f"  {group!s:14s} {grp_comp:>5.0%}  (n={n_samp})")
            print()

    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    if return_data:
        return fig, _data_missing_matrix(df)
    return fig

def _split_matrix(df, *, split_by, title, subtitle, save, dpi, figsize, **kwargs):
    """Render one panel per factor level, arranged side by side."""
    has_mi = isinstance(df.columns, pd.MultiIndex)
    if not has_mi:
        raise ValueError("split_by requires MultiIndex columns")

    # Resolve split_by to int level
    if isinstance(split_by, str):
        split_lv = list(df.columns.names).index(split_by)
    else:
        split_lv = split_by

    split_name = df.columns.names[split_lv] or f"Level {split_lv}"
    groups = list(dict.fromkeys(df.columns.get_level_values(split_lv)))
    n_panels = len(groups)

    # Filter split level out of annotation_levels
    ann_levels = kwargs.get("annotation_levels")
    if ann_levels is None:
        n_levels = df.columns.nlevels
        ann_levels = [i for i in range(n_levels - 1) if i != split_lv]
    else:
        ann_levels = [i for i in ann_levels if i != split_lv]
    kwargs["annotation_levels"] = ann_levels

    # Header band (inches) for the title and subtitle, inside the figure and
    # inside a requested figsize
    fontsize = kwargs.get("fontsize", 10)
    pad = 0.1
    title_h = (fontsize + 4) * 1.4 / 72 if title else 0.0
    sub_h = fontsize * 1.4 / 72 if subtitle else 0.0
    header_h = title_h + sub_h + 2 * pad if (title or subtitle) else 0.0

    # Every panel is drawn at the same size. A requested figsize is shared out
    # equally; without one, each panel gets the largest auto size among them.
    if figsize is not None:
        if figsize[1] <= header_h:
            raise ValueError(
                f"figsize height {figsize[1]} in leaves no room for the panels "
                f"under the {header_h:.2f} in title band"
            )
        panel_figsize = (figsize[0] / n_panels, figsize[1] - header_h)
    else:
        spark_side = kwargs.get("completeness", "below") == "side"
        sizes = [
            _auto_matrix_figsize(
                df.shape[0],
                int((df.columns.get_level_values(split_lv) == group).sum()),
                len(ann_levels), spark_side,
            )
            for group in groups
        ]
        panel_figsize = (max(w for w, _ in sizes), max(h for _, h in sizes))

    # Build individual panels as separate figures, then composite
    panel_figs = []
    for group in groups:
        mask = df.columns.get_level_values(split_lv) == group
        df_sub = df.loc[:, mask]
        sub_fig = missing_matrix(
            df_sub,
            title=f"{split_name}: {group}",
            subtitle="",
            split_by=None,
            figsize=panel_figsize,
            save=None,
            **kwargs,
        )
        panel_figs.append(sub_fig)

    # Composite: save each panel then arrange
    # For simplicity, use a fresh figure with subplots showing the panel images
    import io
    images = []
    for sf in panel_figs:
        buf = io.BytesIO()
        sf.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
        plt.close(sf)
        buf.seek(0)
        img = plt.imread(buf)
        images.append(img)
        buf.close()

    widths = [im.shape[1] for im in images]
    if figsize is not None:
        comp_w, body_h = figsize[0], figsize[1] - header_h
    else:
        comp_w = sum(widths) / dpi
        body_h = max(im.shape[0] for im in images) / dpi
    comp_h = body_h + header_h

    comp_fig, comp_axes = plt.subplots(
        1, n_panels,
        figsize=(comp_w, comp_h),
        facecolor="white",
        gridspec_kw={"width_ratios": widths},
    )
    if n_panels == 1:
        comp_axes = [comp_axes]

    for ax, img in zip(comp_axes, images):
        ax.imshow(img)
        # panels keep their aspect; pin them under the header so any slack
        # falls to the bottom, where bbox_inches="tight" trims it on save
        ax.set_anchor("N")
        _clean_ax(ax)

    comp_fig.subplots_adjust(wspace=0.02, left=0, right=1,
                             top=body_h / comp_h, bottom=0)

    if title:
        comp_fig.suptitle(title, fontsize=fontsize + 4, fontweight="bold",
                          y=1 - pad / comp_h)
    if subtitle:
        comp_fig.text(0.5, 1 - (pad + title_h) / comp_h, subtitle,
                      ha="center", va="top", fontsize=fontsize,
                      color="#666666", style="italic")

    if save:
        comp_fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    return comp_fig

def missing_matrix_html(
    df: pd.DataFrame,
    *,
    title: str = "Missing Data Matrix",
    subtitle: str = "",
    feature_type: str = "PROT",
    annotation_levels: list[int] | None = None,
    annotation_colors: dict[int | str, dict[str, str]] | None = None,
    label_level: int = -1,
    sort_features: str | None = "descending",
    cluster_samples: bool = True,
    cluster_method: str = "average",
    color_present: str = "#2d2d2d",
    color_missing: str = "#f0f0f0",
    invert: bool = False,
    completeness: str = "below",
    completeness_threshold: float | None = None,
    width: int | None = None,
    height: int | None = None,
    save: str | None = None,
) -> str:
    """
    Interactive HTML missing-data matrix using plotly.

    Hover tooltips show the feature name, sample ID, every annotation level, and
    detection status. Supports the same clustering, sorting, annotation and
    completeness options as ``missing_matrix()``.

    Requires the optional ``plotly`` dependency (``pip install mismap-qc[interactive]``).

    Parameters
    ----------
    df : pandas.DataFrame
        Features (rows) x samples (columns). NaN marks a missing value.
    title : str
        Figure title.
    subtitle : str
        Secondary line below the title, for dataset metadata.
    feature_type : str
        Type of features: "PROT", "GENE", or "PEPTIDE". Used for hover labels.
    annotation_levels : list of int, optional
        Column levels to draw as annotation strips. Defaults to all levels
        except the innermost.
    annotation_colors : dict, optional
        Per-level colour overrides, keyed by level index or level name. Levels
        left unspecified fall back to the built-in palettes.
    label_level : int
        Which column level supplies the x-axis tick labels. Labels may repeat
        across groups; every sample keeps its own column. Row labels are shown
        up to 120 features, as in ``missing_matrix()``.
    sort_features : {"ascending", "descending"}, optional
        Sort features by completeness. None leaves the input order.
    cluster_samples : bool
        Cluster samples by their binary nullity pattern.
    cluster_method : str
        scipy linkage method used when ``cluster_samples`` is True.
    color_present : str
        Colour for detected cells.
    color_missing : str
        Colour for missing cells.
    invert : bool
        Swap the present and missing colours.
    completeness : {"below", "side"} or None
        Place the completeness sparkline below (per sample) or to the side
        (per feature). None draws no sparkline.
    completeness_threshold : float, optional
        Draw a reference line at this completeness value, between 0 and 1.
    width, height : int, optional
        Plot dimensions in pixels. Calculated from the data when None.
    save : str, optional
        Write the HTML to this path, as UTF-8, in addition to returning it.

    Returns
    -------
    str
        The rendered HTML document.

    Examples
    --------
    >>> html = missing_matrix_html(df, title="Protein detection")
    >>> html = missing_matrix_html(df, completeness_threshold=0.5, invert=True)
"""
    _require_features_and_samples(df, "missing_matrix_html")
    if invert:
        color_present, color_missing = color_missing, color_present

    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError("pip install plotly  -- required for HTML export")

    fl = _get_feature_labels(feature_type)
    has_mi = isinstance(df.columns, pd.MultiIndex)
    n_levels = df.columns.nlevels if has_mi else 1

    if annotation_levels is None:
        annotation_levels = list(range(n_levels - 1)) if has_mi and n_levels > 1 else []

    level_names = []
    if has_mi:
        for lv in annotation_levels:
            name = df.columns.names[lv]
            level_names.append(name if name is not None else f"Level {lv}")

    _color_overrides = _resolve_color_overrides(annotation_colors, df.columns)

    # -- nullity mask, sort, cluster ----------------------------------------
    z = df.notnull().values.astype(np.int8)
    n_genes, n_samples = z.shape

    if sort_features == "ascending":
        row_order = np.argsort(z.sum(axis=1))
    elif sort_features == "descending":
        row_order = np.argsort(z.sum(axis=1))[::-1]
    else:
        row_order = np.arange(n_genes)

    if cluster_samples and n_samples > 1:
        col_linkage = hierarchy.linkage(z.T, method=cluster_method)
        col_order = hierarchy.leaves_list(col_linkage)
    else:
        col_order = np.arange(n_samples)

    z = z[np.ix_(row_order, col_order)]
    df = df.iloc[row_order, col_order]

    # -- sample labels & hover text -----------------------------------------
    if has_mi:
        sample_labels = [str(x) for x in df.columns.get_level_values(label_level)]
        hover_parts = []
        for lv in range(n_levels):
            lname = df.columns.names[lv] or f"Level {lv}"
            vals = df.columns.get_level_values(lv)
            hover_parts.append((lname, vals))
    else:
        sample_labels = [str(c) for c in df.columns]
        hover_parts = []

    feature_labels = [str(g) for g in df.index]

    # Build hover text matrix
    hover_text = []
    for i in range(n_genes):
        row = []
        for j in range(n_samples):
            parts = [f"<b>{fl['cap_singular']}:</b> {feature_labels[i]}"]
            parts.append(f"<b>Sample:</b> {sample_labels[j]}")
            for lname, vals in hover_parts:
                parts.append(f"<b>{lname}:</b> {vals[j]}")
            status = "Detected" if z[i, j] else "Missing"
            parts.append(f"<b>Status:</b> {status}")
            row.append("<br>".join(parts))
        hover_text.append(row)

    # -- build plotly figure ------------------------------------------------
    n_ann = len(annotation_levels)
    spark_below = completeness == "below"
    spark_side = completeness == "side"

    # Plot positions, not labels, place samples and features: plotly merges
    # categories with the same label, and innermost sample labels often repeat
    # across groups (rep1, rep2, ... in every condition). Labels go on the ticks.
    xs = list(range(n_samples))
    ys = list(range(n_genes))

    # Row layout: annotations + matrix + optional completeness below. With
    # completeness at the side, a narrow second column sits next to the matrix.
    subplot_rows = n_ann + 1 + (1 if spark_below else 0)
    ann_height = 0.02
    spark_height = 0.12 if spark_below else 0
    matrix_height = 1.0 - ann_height * n_ann - spark_height
    row_heights = [ann_height] * n_ann + [matrix_height]
    if spark_below:
        row_heights.append(spark_height)

    if spark_side:
        specs: list[list[dict | None]] = [[{}, None]] * n_ann + [[{}, {}]]
        fig = make_subplots(
            rows=subplot_rows, cols=2,
            row_heights=row_heights, column_widths=[0.86, 0.14],
            specs=specs, vertical_spacing=0.008, horizontal_spacing=0.01,
            shared_xaxes=True,
        )
    else:
        fig = make_subplots(
            rows=subplot_rows, cols=1,
            row_heights=row_heights,
            vertical_spacing=0.008,
            shared_xaxes=True,
        )

    # -- annotation strips (discrete colored cells) -------------------------
    for idx, lv in enumerate(annotation_levels):
        labels = np.array(df.columns.get_level_values(lv)) if has_mi else np.array(sample_labels)
        _, cmap = _assign_colors(labels, idx, _color_overrides.get(lv))

        # Use individual colored rectangles for crisp annotation strips
        unique_labels = list(dict.fromkeys(labels))
        label_to_int = {lab: i for i, lab in enumerate(unique_labels)}
        z_ann = [[label_to_int[lab] for lab in labels]]

        # Build discrete colorscale
        n_unique = len(unique_labels)
        discrete_cs = []
        for i, ul in enumerate(unique_labels):
            lo = i / n_unique
            hi = (i + 1) / n_unique
            discrete_cs.append([lo, cmap[ul]])
            discrete_cs.append([hi, cmap[ul]])

        fig.add_trace(go.Heatmap(
            z=z_ann,
            x=xs,
            colorscale=discrete_cs,
            showscale=False,
            xgap=1,
            hovertext=[[f"<b>{level_names[idx]}:</b> {lab}" for lab in labels]],
            hoverinfo="text",
        ), row=idx + 1, col=1)

        # The level name as the strip's one tick label, level with the
        # feature labels. As a vertical axis title it did not fit a strip this
        # thin and ran into the row labels below.
        fig.update_yaxes(
            tickmode="array", tickvals=[0],
            ticktext=[level_names[idx] if idx < len(level_names) else ""],
            tickfont={"size": 11}, showticklabels=True, ticks="",
            row=idx + 1, col=1,
        )

    # -- main heatmap -------------------------------------------------------
    matrix_row = n_ann + 1
    colorscale = [[0, color_missing], [1, color_present]]
    fig.add_trace(go.Heatmap(
        z=z,
        x=xs,
        y=ys,
        colorscale=colorscale,
        showscale=False,
        hovertext=hover_text,
        hoverinfo="text",
        xgap=1,
        ygap=0,
    ), row=matrix_row, col=1)

    fig.update_yaxes(
        autorange="reversed",
        tickmode="array", tickvals=ys, ticktext=feature_labels,
        showticklabels=n_genes <= _ROW_LABEL_LIMIT,
        tickfont={"size": max(6, min(10, int(400 / n_genes)))},
        row=matrix_row, col=1,
    )
    fig.update_xaxes(tickmode="array", tickvals=xs, ticktext=sample_labels, col=1)

    # -- completeness sparkline (filled area, matching static PNG style) -----
    if spark_below:
        spark_row = matrix_row + 1
        comp = z.sum(axis=0) / n_genes

        # Filled area under the line (numeric x for smooth curve)
        fig.add_trace(go.Scatter(
            x=xs,
            y=comp,
            fill="tozeroy",
            fillcolor="rgba(45,45,45,0.25)",
            line={"color": color_present, "width": 1.2},
            hovertext=[f"<b>{sample_labels[i]}</b>: {comp[i]:.1%}" for i in range(n_samples)],
            hoverinfo="text",
            showlegend=False,
        ), row=spark_row, col=1)

        if completeness_threshold is not None:
            fig.add_hline(
                y=completeness_threshold, row=spark_row, col=1,
                line={"color": "#CC4444", "width": 1.5, "dash": "dash"},
            )

        fig.update_yaxes(
            title_text="Completeness", title_font={"size": 11},
            range=[0, 1.05], tickformat=".0%",
            row=spark_row, col=1,
        )
        # The sparkline is the bottom row, so the sample labels go here.
        fig.update_xaxes(
            range=[-0.5, n_samples - 0.5],
            showticklabels=True, automargin=True,
            title_text="Samples", title_font={"size": 11},
            row=spark_row, col=1,
        )

    if spark_side:
        feature_comp = z.sum(axis=1) / n_samples
        fig.add_trace(go.Scatter(
            x=feature_comp,
            y=ys,
            fill="tozerox",
            fillcolor="rgba(45,45,45,0.25)",
            line={"color": color_present, "width": 1.2},
            hovertext=[f"<b>{feature_labels[i]}</b>: {feature_comp[i]:.1%}"
                       for i in range(n_genes)],
            hoverinfo="text",
            showlegend=False,
        ), row=matrix_row, col=2)

        if completeness_threshold is not None:
            fig.add_vline(
                x=completeness_threshold, row=matrix_row, col=2,
                line={"color": "#CC4444", "width": 1.5, "dash": "dash"},
            )

        matrix_y = fig.get_subplot(matrix_row, 1).yaxis.plotly_name.replace("axis", "")
        fig.update_yaxes(matches=matrix_y, showticklabels=False, row=matrix_row, col=2)
        fig.update_xaxes(
            range=[0, 1.05], tickformat=".0%",
            title_text="Completeness", title_font={"size": 11},
            row=matrix_row, col=2,
        )

    # -- annotation legends (shapes in margin) ------------------------------
    # Build legend annotations for each level
    legend_annotations = []
    y_legend = 0.98
    for idx, lv in enumerate(annotation_levels):
        labels = np.array(df.columns.get_level_values(lv)) if has_mi else np.array(sample_labels)
        _, cmap = _assign_colors(labels, idx, _color_overrides.get(lv))
        lname = level_names[idx] if idx < len(level_names) else ""

        # Title
        legend_annotations.append({
            "x": 1.02, "y": y_legend, "xref": "paper", "yref": "paper",
            "text": f"<b>{lname}</b>", "showarrow": False,
            "font": {"size": 11}, "xanchor": "left",
        })
        y_legend -= 0.025

        for label, color in cmap.items():
            legend_annotations.append({
                "x": 1.02, "y": y_legend, "xref": "paper", "yref": "paper",
                "text": f'<span style="color:{color};">\u25a0</span> {label}',
                "showarrow": False, "font": {"size": 10}, "xanchor": "left",
            })
            y_legend -= 0.022
        y_legend -= 0.015

    # Detected / Missing legend
    legend_annotations.append({
        "x": 1.02, "y": y_legend, "xref": "paper", "yref": "paper",
        "text": f'<span style="color:{color_present};">\u25a0</span> Detected',
        "showarrow": False, "font": {"size": 10}, "xanchor": "left",
    })
    y_legend -= 0.022
    legend_annotations.append({
        "x": 1.02, "y": y_legend, "xref": "paper", "yref": "paper",
        "text": f'<span style="color:{color_missing};">\u25a0</span> Missing',
        "showarrow": False, "font": {"size": 10}, "xanchor": "left",
    })

    # -- title + subtitle ---------------------------------------------------
    title_text = f"<b>{title}</b>"
    if subtitle:
        title_text += f"<br><span style='font-size:13px;color:#666666;'><i>{subtitle}</i></span>"

    # -- layout -------------------------------------------------------------
    fig.update_layout(
        title={"text": title_text, "font": {"size": 16}, "x": 0.5, "xanchor": "center"},
        showlegend=False,
        plot_bgcolor="white",
        paper_bgcolor="white",
        width=width or max(800, n_samples * 25 + 250 + (150 if spark_side else 0)),
        height=height or max(600, n_genes * 8 + 200),
        margin={"l": 120, "r": 160, "t": 80, "b": 40},
        annotations=legend_annotations,
    )

    # Style all axes
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)

    html = fig.to_html(include_plotlyjs="cdn", full_html=True)
    if save:
        with open(save, "w", encoding="utf-8") as f:
            f.write(html)
    return html

def missing_abundance_density(
    df: pd.DataFrame,
    *,
    groups: pd.Series | np.ndarray | list | None = None,
    max_na_levels: int | None = 6,
    title: str = "Abundance by Missingness",
    xlabel: str = "Mean Abundance",
    ylabel: str = "Density",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    palette: list[str] | None = None,
    alpha: float = 0.7,
    linewidth: float = 1.5,
    legend_title: str = "# Missing",
    save: str | None = None,
    dpi: int = 150,
) -> plt.Figure:
    """
    Density plot of mean abundance stratified by missingness count.

    This diagnostic plot reveals whether missing data follows the MNAR
    (Missing Not At Random) pattern typical of proteomics/mass-spec data,
    where low-abundance features are more likely to be missing due to
    detection limits.

    Parameters
    ----------
    df : DataFrame
        Genes/proteins (rows) x Samples (columns). NaN = missing.
    groups : Series, array, or list, optional
        Group labels for each sample (same length as df.columns).
        If provided, creates faceted subplots, one per group, with one shared
        legend. A facet with nothing to draw says so instead of failing.
    max_na_levels : int or None
        Missing counts at or above this are binned into one "N+" level
        (default 6). None shows every count separately.
    title : str
        Figure title.
    xlabel, ylabel : str
        Axis labels.
    figsize : tuple, optional
        Figure size. Auto-calculated if None.
    fontsize : int
        Base font size.
    palette : list[str], optional
        Colors for missingness levels, in order of missing count. With
        ``groups``, a count has the same colour in every facet. Uses a viridis
        ramp if None.
    alpha : float
        Line/fill transparency (default 0.7).
    linewidth : float
        Density line width (default 1.5).
    legend_title : str
        Legend title (default "# Missing").
    save : str, optional
        Save figure to this path.
    dpi : int
        Save resolution (default 150).

    Returns
    -------
    matplotlib.figure.Figure

    Examples
    --------
    >>> fig = missing_abundance_density(df)
    >>> fig = missing_abundance_density(df, groups=df.columns.get_level_values("Condition"))
    """
    from scipy import stats

    def _levels(frame):
        """Missing count (binned) and mean abundance per feature that has one."""
        na = frame.isna().sum(axis=1).to_numpy()
        mean = frame.mean(axis=1, skipna=True).to_numpy()
        valid = ~np.isnan(mean)
        na, mean = na[valid], mean[valid]
        if max_na_levels is not None:
            na = np.minimum(na, max_na_levels)
        return na, mean

    def _label(level):
        if max_na_levels is not None and level >= max_na_levels:
            return f"{max_na_levels}+"
        return str(level)

    # One panel per group, or one for everything.
    panels: list[tuple[str | None, pd.DataFrame]]
    if groups is not None:
        groups = np.asarray(groups)
        unique_groups = list(dict.fromkeys(groups))
        panels = [(str(g), df.loc[:, groups == g]) for g in unique_groups]
        if figsize is None:
            figsize = (5 * len(panels), 4)
    else:
        panels = [(None, df)]
        if figsize is None:
            figsize = (7, 5)
    computed = [(name, *_levels(frame)) for name, frame in panels]

    # Colours belong to a missing count, not to a curve's position in a panel,
    # so the same count has the same colour in every facet.
    all_levels = sorted({int(v) for _, na, _ in computed for v in np.unique(na)})
    if palette is None:
        cmap = plt.get_cmap("viridis_r")
        palette = [mpl.colors.to_hex(cmap(i / max(len(all_levels) - 1, 1)))
                   for i in range(len(all_levels))]
    colour = {lv: palette[min(i, len(palette) - 1)] for i, lv in enumerate(all_levels)}

    fig, axes = plt.subplots(1, len(panels), figsize=figsize, sharey=True,
                             facecolor="white", squeeze=False)
    handles: dict[int, mpl.lines.Line2D] = {}
    for ax, (name, na, mean) in zip(axes[0], computed):
        drawn = False
        for level in np.unique(na):
            values = mean[na == level]
            if len(values) < 2:
                continue
            try:
                kde = stats.gaussian_kde(values)
            except (np.linalg.LinAlgError, ValueError):
                continue  # identical values: no density to estimate
            x_range = np.linspace(values.min(), values.max(), 200)
            density = kde(x_range)
            c = colour[int(level)]
            ax.fill_between(x_range, density, alpha=alpha * 0.4, color=c)
            (line,) = ax.plot(x_range, density, color=c, linewidth=linewidth,
                              label=_label(int(level)))
            handles.setdefault(int(level), line)
            drawn = True
        if not drawn:
            message = (
                "No density to draw: every value is missing" if len(mean) == 0
                else "No density to draw: fewer than 2 distinct values per missing count"
            )
            ax.text(0.5, 0.5, message, ha="center", va="center",
                    fontsize=fontsize - 1, color="#666", transform=ax.transAxes,
                    wrap=True)
            ax.set_xticks([])
            if len(panels) == 1:
                ax.set_yticks([])  # facets share y, so only a lone panel drops it
        if name is not None:
            ax.set_title(name, fontsize=fontsize + 1)
        ax.set_xlabel(xlabel, fontsize=fontsize)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0][0].set_ylabel(ylabel, fontsize=fontsize)

    # One legend for all panels, in missing-count order.
    if handles:
        levels = sorted(handles)
        legend_args = {"title": legend_title, "fontsize": fontsize - 1,
                       "title_fontsize": fontsize}
        if groups is not None:
            fig.legend([handles[lv] for lv in levels], [_label(lv) for lv in levels],
                       loc="upper right", bbox_to_anchor=(0.98, 0.95), **legend_args)
        else:
            axes[0][0].legend([handles[lv] for lv in levels],
                              [_label(lv) for lv in levels], **legend_args)

    if title:
        fig.suptitle(title, fontsize=fontsize + 2, fontweight="bold", y=1.02)

    fig.tight_layout()

    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    return fig

@overload
def completeness_bars(
    df: pd.DataFrame,
    group_level: int | str,
    *,
    threshold: float | None = None,
    color: str | dict | None = None,
    orientation: str = "horizontal",
    title: str = "Per-Group Completeness",
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[False] = False,
) -> plt.Figure: ...


@overload
def completeness_bars(
    df: pd.DataFrame,
    group_level: int | str,
    *,
    threshold: float | None = None,
    color: str | dict | None = None,
    orientation: str = "horizontal",
    title: str = "Per-Group Completeness",
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[True],
) -> tuple[plt.Figure, pd.DataFrame]: ...


@overload
def completeness_bars(
    df: pd.DataFrame,
    group_level: int | str,
    *,
    threshold: float | None = None,
    color: str | dict | None = None,
    orientation: str = "horizontal",
    title: str = "Per-Group Completeness",
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]: ...


def completeness_bars(
    df: pd.DataFrame,
    group_level: int | str,
    *,
    threshold: float | None = None,
    color: str | dict | None = None,
    orientation: str = "horizontal",
    title: str = "Per-Group Completeness",
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]:
    """
    Horizontal (or vertical) bar chart of per-group detection completeness.

    For each group, shows the mean fraction of features detected across all
    samples in that group. Replaces the console-only ``group_summary`` output
    of ``missing_matrix`` with a publishable figure.

    Parameters
    ----------
    df : DataFrame
        Features (rows) x Samples (columns). NaN = missing / not detected.
        Columns may be a MultiIndex; use ``group_level`` to select the grouping.
    group_level : int or str
        Column level (index or name) to group samples by.
        If ``df`` has flat columns, pass ``0`` or any label — the whole dataset
        is treated as one group (useful for a single-bar sanity check).
    threshold : float or None
        Draw a dashed red line at this completeness value (0–1). E.g. ``0.7``
        marks the 70% completeness threshold.
    color : str, dict, or None
        Single hex colour for all bars, or ``{group_label: hex}`` dict for
        per-group colours. Uses the built-in palette if ``None``.
    orientation : "horizontal" or "vertical"
        Bar orientation; anything else raises ValueError. Horizontal
        (default) is easier to read with long group names.
    title : str
        Figure title.
    fontsize : int
        Base font size (default 10).
    save : str or None
        Save figure to this path if set.
    dpi : int
        Save resolution (default 150).
    return_data : bool
        Return ``(Figure, DataFrame)`` instead of the Figure alone. The
        table's columns are [group, completeness, n_samples].

    Returns
    -------
    matplotlib.figure.Figure or tuple of (Figure, DataFrame)
        The figure, or with ``return_data=True`` the figure and its data
        table [group, completeness, n_samples].

    Examples
    --------
    >>> fig = completeness_bars(df, "Condition")
    >>> fig = completeness_bars(df, "Condition", threshold=0.8, orientation="vertical")
    >>> fig, table = completeness_bars(df, "Condition", return_data=True)
"""
    if orientation not in ("horizontal", "vertical"):
        raise ValueError(
            f'orientation must be "horizontal" or "vertical", got {orientation!r}')
    has_mi = isinstance(df.columns, pd.MultiIndex)

    # Resolve groups
    if has_mi:
        if isinstance(group_level, str):
            grp_lv = list(df.columns.names).index(group_level)
        else:
            grp_lv = group_level
        labels = np.array(df.columns.get_level_values(grp_lv))
    else:
        labels = np.array(["All samples"] * len(df.columns))

    groups = list(dict.fromkeys(labels))

    # Compute completeness per group
    completeness = {}
    for grp in groups:
        mask = labels == grp
        completeness[grp] = float(df.loc[:, mask].notna().mean().mean())

    # Sort descending
    groups_sorted = sorted(groups, key=lambda g: completeness[g], reverse=True)
    values = [completeness[g] for g in groups_sorted]

    # Resolve colours
    if isinstance(color, dict):
        colours = [color.get(g, "#4C72B0") for g in groups_sorted]
    elif isinstance(color, str):
        colours = [color] * len(groups_sorted)
    else:
        _, cmap = _assign_colors(np.array(groups_sorted), 0)
        colours = [cmap[g] for g in groups_sorted]

    # Figure
    n_groups = len(groups_sorted)
    if orientation == "horizontal":
        figsize: tuple[float, float] = (7.0, max(3.0, n_groups * 0.5 + 1))
    else:
        figsize = (max(4.0, n_groups * 0.7 + 1), 5.0)

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")

    if orientation == "horizontal":
        bars = ax.barh(range(n_groups), values, color=colours, edgecolor="white",
                       linewidth=0.5)
        ax.set_yticks(range(n_groups))
        ax.set_yticklabels(groups_sorted, fontsize=fontsize)
        ax.set_xlabel("Completeness", fontsize=fontsize)
        ax.set_xlim(0, 1.05)
        ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1))
        if threshold is not None:
            ax.axvline(threshold, color="#CC4444", linestyle="--",
                       linewidth=1.2, alpha=0.9,
                       label=f"{threshold:.0%} threshold")
            ax.legend(fontsize=fontsize - 1)
        # Value labels
        for bar, val in zip(bars, values):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.1%}", va="center", ha="left", fontsize=fontsize - 1)
    else:
        bars = ax.bar(range(n_groups), values, color=colours, edgecolor="white",
                      linewidth=0.5)
        ax.set_xticks(range(n_groups))
        ax.set_xticklabels(groups_sorted, fontsize=fontsize, rotation=45, ha="right")
        ax.set_ylabel("Completeness", fontsize=fontsize)
        ax.set_ylim(0, 1.1)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1))
        if threshold is not None:
            ax.axhline(threshold, color="#CC4444", linestyle="--",
                       linewidth=1.2, alpha=0.9,
                       label=f"{threshold:.0%} threshold")
            ax.legend(fontsize=fontsize - 1)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01,
                    f"{val:.1%}", va="bottom", ha="center", fontsize=fontsize - 1)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if title:
        ax.set_title(title, fontsize=fontsize + 2, fontweight="bold", pad=10)

    fig.tight_layout()

    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    if return_data:
        return fig, _data_completeness_bars(df, group_level)
    return fig

@overload
def completeness_violin(
    df: pd.DataFrame,
    group_level: int | str,
    *,
    level: str = "samples",
    threshold: float | None = None,
    color: str | dict | None = None,
    orientation: str = "vertical",
    show_points: bool = True,
    title: str = "Per-Group Completeness",
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[False] = False,
) -> plt.Figure: ...


@overload
def completeness_violin(
    df: pd.DataFrame,
    group_level: int | str,
    *,
    level: str = "samples",
    threshold: float | None = None,
    color: str | dict | None = None,
    orientation: str = "vertical",
    show_points: bool = True,
    title: str = "Per-Group Completeness",
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[True],
) -> tuple[plt.Figure, pd.DataFrame]: ...


@overload
def completeness_violin(
    df: pd.DataFrame,
    group_level: int | str,
    *,
    level: str = "samples",
    threshold: float | None = None,
    color: str | dict | None = None,
    orientation: str = "vertical",
    show_points: bool = True,
    title: str = "Per-Group Completeness",
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]: ...


def completeness_violin(
    df: pd.DataFrame,
    group_level: int | str,
    *,
    level: str = "samples",
    threshold: float | None = None,
    color: str | dict | None = None,
    orientation: str = "vertical",
    show_points: bool = True,
    title: str = "Per-Group Completeness",
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]:
    """
    Violin plot of per-group detection completeness.

    Where ``completeness_bars()`` draws a single mean per group, this shows the
    full distribution behind that mean. By default each violin is the per-sample
    completeness (fraction of features detected in each sample) within a group,
    so variable or outlier runs are visible, not just the average. Set
    ``level="features"`` to instead show each feature's detection rate across the
    group.

    Parameters
    ----------
    df : DataFrame
        Features (rows) x Samples (columns). NaN = missing / not detected.
        Columns may be a MultiIndex; use ``group_level`` to select the grouping.
    group_level : int or str
        Column level (index or name) to group samples by. Flat columns are
        treated as a single group.
    level : "samples" or "features"
        What each violin summarises: the completeness of each sample in the group
        (default) or the detection rate of each feature across the group. Groups
        with fewer than two distinct values have no violin body, only their
        points and mean.
    threshold : float or None
        Draw a dashed red line at this completeness value (0-1).
    color : str, dict, or None
        Single colour, ``{group: hex}`` dict, or the built-in palette (None).
    orientation : "vertical" or "horizontal"
        Violin orientation. Vertical (default) reads well for a few groups.
    show_points : bool
        Overlay the individual values as jittered points. Default True.
    title : str
        Figure title.
    fontsize : int
        Base font size (default 10).
    save : str or None
        Save figure to this path if set.
    dpi : int
        Save resolution (default 150).
    return_data : bool
        If True, also return the long-format tidy frame behind the plot as a
        ``(Figure, DataFrame)`` tuple. Default False.

    Returns
    -------
    matplotlib.figure.Figure or tuple of (Figure, DataFrame)
        The figure, or with ``return_data=True`` the figure and its data
        table [group, member, value, level].
        The violin figure. When ``return_data=True``, a
        ``(Figure, pandas.DataFrame)`` tuple whose frame has one row per
        (group, member) value.

    Examples
    --------
    >>> fig = completeness_violin(df, "Condition")
    >>> fig = completeness_violin(df, "Condition", level="features", threshold=0.5)
    >>> fig, table = completeness_violin(df, "Condition", return_data=True)
"""
    if level not in ("samples", "features"):
        raise ValueError(f'level must be "samples" or "features", got {level!r}')
    if orientation not in ("vertical", "horizontal"):
        raise ValueError(
            f'orientation must be "vertical" or "horizontal", got {orientation!r}')
    has_mi = isinstance(df.columns, pd.MultiIndex)

    # Resolve groups (same convention as completeness_bars)
    if has_mi:
        if isinstance(group_level, str):
            grp_lv = list(df.columns.names).index(group_level)
        else:
            grp_lv = group_level
        labels = np.array(df.columns.get_level_values(grp_lv))
    else:
        labels = np.array(["All samples"] * len(df.columns))
    groups = list(dict.fromkeys(labels))

    # Distribution behind each group's mean completeness
    dist: dict = {}
    for grp in groups:
        sub = df.loc[:, labels == grp]
        axis = 1 if level == "features" else 0
        dist[grp] = np.asarray(sub.notna().mean(axis=axis).values, dtype=float)

    # Order groups by mean completeness, descending, as completeness_bars does,
    # so the two plots list groups in the same order
    groups_sorted = sorted(groups, key=lambda g: np.mean(dist[g]), reverse=True)
    data = [dist[g] for g in groups_sorted]

    # Colours (same resolution as completeness_bars)
    if isinstance(color, dict):
        colours = [color.get(g, "#4C72B0") for g in groups_sorted]
    elif isinstance(color, str):
        colours = [color] * len(groups_sorted)
    else:
        _, cmap = _assign_colors(np.array(groups_sorted), 0)
        colours = [cmap[g] for g in groups_sorted]

    n_groups = len(groups_sorted)
    vert = orientation == "vertical"
    figsize = ((max(4, n_groups * 1.4 + 1), 5) if vert
               else (7, max(3, n_groups * 0.9 + 1)))
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    positions = np.arange(n_groups)

    # Violin bodies — skip degenerate groups (a KDE needs >=2 distinct values)
    vp_data = [(i, d) for i, d in enumerate(data)
               if d.size >= 2 and np.ptp(d) > 0]
    if vp_data:
        # matplotlib 3.10 replaced vert= with orientation= and warns on vert=
        if "orientation" in inspect.signature(ax.violinplot).parameters:
            orient_kw: dict = {"orientation": orientation}
        else:
            orient_kw = {"vert": vert}
        parts = ax.violinplot([d for _, d in vp_data],
                              positions=[positions[i] for i, _ in vp_data],
                              widths=0.7, showmeans=False, showmedians=False,
                              showextrema=False, **orient_kw)
        # a list of PolyCollections at runtime; the stubs type it as one Collection
        bodies = cast("list[mpl.collections.PolyCollection]", parts["bodies"])
        for body, (i, _) in zip(bodies, vp_data):
            body.set_facecolor(colours[i])
            body.set_edgecolor("#666666")
            body.set_alpha(0.35)

    rng = np.random.default_rng(0)
    for i, d in enumerate(data):
        jit = (rng.random(d.size) - 0.5) * 0.12
        if show_points:
            px, py = (positions[i] + jit, d) if vert else (d, positions[i] + jit)
            ax.scatter(px, py, s=18, color=colours[i], alpha=0.8,
                       edgecolors="white", linewidths=0.4, zorder=3)
        # mean marker, with its label just outside the widest violin (0.35)
        m = float(np.mean(d))
        if vert:
            ax.plot([positions[i] - 0.25, positions[i] + 0.25], [m, m],
                    color="#222222", linewidth=2, zorder=4)
            ax.text(positions[i] + 0.38, m, f"{m:.1%}", va="center", ha="left",
                    fontsize=fontsize - 1)
        else:
            ax.plot([m, m], [positions[i] - 0.25, positions[i] + 0.25],
                    color="#222222", linewidth=2, zorder=4)
            ax.text(m, positions[i] + 0.38, f"{m:.1%}", va="bottom", ha="center",
                    fontsize=fontsize - 1)

    pct = mpl.ticker.PercentFormatter(xmax=1)
    if vert:
        ax.set_xticks(positions)
        ax.set_xticklabels(groups_sorted, fontsize=fontsize)
        ax.set_ylabel("Completeness", fontsize=fontsize)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(pct)
        if threshold is not None:
            ax.axhline(threshold, color="#CC4444", linestyle="--", linewidth=1.2,
                       alpha=0.9, label=f"{threshold:.0%} threshold")
            ax.legend(fontsize=fontsize - 1)
    else:
        ax.set_yticks(positions)
        ax.set_yticklabels(groups_sorted, fontsize=fontsize)
        ax.set_xlabel("Completeness", fontsize=fontsize)
        ax.set_xlim(0, 1.05)
        ax.xaxis.set_major_formatter(pct)
        if threshold is not None:
            ax.axvline(threshold, color="#CC4444", linestyle="--", linewidth=1.2,
                       alpha=0.9, label=f"{threshold:.0%} threshold")
            ax.legend(fontsize=fontsize - 1)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if title:
        ax.set_title(title, fontsize=fontsize + 2, fontweight="bold", pad=10)

    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    if return_data:
        return fig, _data_completeness_violin(df, group_level, level=level)
    return fig

@overload
def detection_waterfall(
    df: pd.DataFrame,
    *,
    thresholds: list[float] | None = None,
    group_level: int | str | None = None,
    feature_type: str = "PROT",
    color: str = "#2d2d2d",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[False] = False,
) -> plt.Figure: ...


@overload
def detection_waterfall(
    df: pd.DataFrame,
    *,
    thresholds: list[float] | None = None,
    group_level: int | str | None = None,
    feature_type: str = "PROT",
    color: str = "#2d2d2d",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[True],
) -> tuple[plt.Figure, pd.DataFrame]: ...


@overload
def detection_waterfall(
    df: pd.DataFrame,
    *,
    thresholds: list[float] | None = None,
    group_level: int | str | None = None,
    feature_type: str = "PROT",
    color: str = "#2d2d2d",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]: ...


@_keyword_only_after_df(
    "thresholds", "group_level", "feature_type", "color", "title", "subtitle",
    "figsize", "fontsize", "save", "dpi", "return_data",
)
def detection_waterfall(
    df: pd.DataFrame,
    *,
    thresholds: list[float] | None = None,
    group_level: int | str | None = None,
    feature_type: str = "PROT",
    color: str = "#2d2d2d",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]:
    """
    Waterfall plot showing features ranked by detection rate.

    Features are ranked by their detection rate across samples and plotted as
    a cumulative curve. Threshold lines show how many features survive at
    different filtering cutoffs.

    Parameters
    ----------
    df : pandas.DataFrame
        Features (rows) x samples (columns). NaN = missing/not detected.
    thresholds : list of float or None
        Detection rate thresholds to draw as horizontal lines (0-1 scale),
        each labelled with the number of features at or above it.
        Without ``group_level``, a vertical line also drops from each threshold
        to that count on the x-axis. Default: [0.5, 0.7, 0.9].
    group_level : int, str, or None
        If set, compute and plot separate curves per group (MultiIndex level).
        ``return_data`` then holds one ranked block per group.
        The threshold counts stay pooled across all samples.
    feature_type : str
        Type of features: "PROT", "GENE", or "PEPTIDE". Used for axis labels.
    color : str
        Colour for the curve when not grouping. Default "#2d2d2d".
    title : str or None
        Figure title. Auto-generated from feature_type if None.
    subtitle : str
        Italic line below title.
    figsize : tuple or None
        Figure size. Auto-calculated if None.
    fontsize : int
        Base font size (default 10).
    save : str or None
        Save figure to this path if set.
    dpi : int
        Save resolution (default 150).
    return_data : bool
        Return ``(Figure, DataFrame)`` instead of the Figure alone. The
        table's columns are [feature, group, detection_rate, rank].

    Returns
    -------
    matplotlib.figure.Figure or tuple of (Figure, DataFrame)
        The figure, or with ``return_data=True`` the figure and its data
        table [feature, group, detection_rate, rank].

    Examples
    --------
    >>> fig = detection_waterfall(df, thresholds=[0.5, 0.7])
    >>> fig = detection_waterfall(df, group_level="Condition", feature_type="GENE")
    """
    if thresholds is None:
        thresholds = [0.5, 0.7, 0.9]

    fl = _get_feature_labels(feature_type)
    if title is None:
        title = f"{fl['cap_singular']} Detection Waterfall"

    has_mi = isinstance(df.columns, pd.MultiIndex)

    if figsize is None:
        figsize = (8, 5)

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")

    # If grouping, plot one curve per group
    grouped = False
    if group_level is not None and has_mi:
        grouped = True
        if isinstance(group_level, str):
            grp_lv = list(df.columns.names).index(group_level)
        else:
            grp_lv = group_level
        labels = np.array(df.columns.get_level_values(grp_lv))
        groups = list(dict.fromkeys(labels))

        _, cmap = _assign_colors(np.array(groups), 0)

        for grp in groups:
            mask = labels == grp
            df_grp = df.loc[:, mask]
            detection_rates = df_grp.notna().mean(axis=1).sort_values(ascending=False)
            x = np.arange(len(detection_rates))
            y = detection_rates.values

            ax.fill_between(x, y, alpha=0.3, color=cmap[grp])
            ax.plot(x, y, linewidth=1.5, color=cmap[grp], label=grp)
    else:
        # Single curve for all samples
        detection_rates = df.notna().mean(axis=1).sort_values(ascending=False)
        x = np.arange(len(detection_rates))
        y = detection_rates.values

        ax.fill_between(x, y, alpha=0.3, color=color)
        ax.plot(x, y, linewidth=1.5, color=color)

    # Draw threshold lines with annotations
    n_features = len(df)
    for thresh in sorted(thresholds, reverse=True):
        # Count features at or above this detection threshold
        n_above = int((df.notna().mean(axis=1) >= thresh).sum())
        ax.axhline(thresh, color="#CC4444", linestyle="--", linewidth=1, alpha=0.8)
        # Drop a vertical line from the threshold to the x-axis at the count, so
        # it reads straight off the axis. The curve is ranked, so features 0 to
        # n_above - 1 sit at or above the threshold and the curve has fallen
        # below it by x = n_above. Only drawn for the single pooled curve: with
        # one curve per group, the pooled count is not where any of them cross.
        if not grouped:
            ax.plot([n_above, n_above], [0, thresh], color="#CC4444",
                    linestyle="--", linewidth=1, alpha=0.8)

        # Annotation at the right edge (detection-rate cutoff; no % of total).
        ax.text(
            n_features * 0.98, thresh + 0.02,
            f"{n_above:,} {fl['plural']} at ≥{thresh:.0%} detection",
            ha="right", va="bottom", fontsize=fontsize - 1, color="#CC4444"
        )

    # Axis formatting
    ax.set_xlim(0, n_features)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(f"{fl['cap_plural']} (ranked by detection rate)", fontsize=fontsize)
    ax.set_ylabel("Detection rate", fontsize=fontsize)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1))
    ax.tick_params(labelsize=fontsize - 1)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend if grouping
    if group_level is not None and has_mi:
        ax.legend(fontsize=fontsize - 1, loc="lower left")

    # Title and subtitle (stacked in the top margin; point-based offsets so the
    # two never overlap regardless of figure size)
    if title:
        ax.set_title(title, fontsize=fontsize + 2, fontweight="bold",
                     pad=24 if subtitle else 10)
    if subtitle:
        ax.annotate(
            subtitle, xy=(0.5, 1.0), xycoords="axes fraction",
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom",
            fontsize=fontsize - 1, fontstyle="italic", color="#666666"
        )

    fig.tight_layout()

    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    if return_data:
        return fig, _data_detection_waterfall(df, group_level=group_level)
    return fig

@overload
def missing_runorder(
    df: pd.DataFrame,
    *,
    run_order: list | pd.Series | np.ndarray | None = None,
    group_level: int | str | None = None,
    smooth: bool = True,
    smooth_window: int = 5,
    title: str = "Missingness Over Run Order",
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[False] = False,
) -> plt.Figure: ...


@overload
def missing_runorder(
    df: pd.DataFrame,
    *,
    run_order: list | pd.Series | np.ndarray | None = None,
    group_level: int | str | None = None,
    smooth: bool = True,
    smooth_window: int = 5,
    title: str = "Missingness Over Run Order",
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[True],
) -> tuple[plt.Figure, pd.DataFrame]: ...


@overload
def missing_runorder(
    df: pd.DataFrame,
    *,
    run_order: list | pd.Series | np.ndarray | None = None,
    group_level: int | str | None = None,
    smooth: bool = True,
    smooth_window: int = 5,
    title: str = "Missingness Over Run Order",
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]: ...


@_keyword_only_after_df(
    "run_order", "group_level", "smooth", "smooth_window", "title", "subtitle",
    "figsize", "fontsize", "save", "dpi", "return_data",
)
def missing_runorder(
    df: pd.DataFrame,
    *,
    run_order: list | pd.Series | np.ndarray | None = None,
    group_level: int | str | None = None,
    smooth: bool = True,
    smooth_window: int = 5,
    title: str = "Missingness Over Run Order",
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]:
    """
    Plot per-sample missingness rate against run order.

    Shows how missingness varies across sample acquisition order. Useful for
    detecting instrument drift or batch effects in proteomics experiments.

    Parameters
    ----------
    df : pandas.DataFrame
        Features (rows) x samples (columns). NaN = missing/not detected.
    run_order : array-like or None
        Explicit run order values (one per sample): numbers, or times
        (datetime64 or Timestamps), which put dates on the x axis. Uses column
        index if None.
    group_level : int, str, or None
        If set, colour points by this MultiIndex level (e.g. batch, condition),
        and compute the smoother separately within each group.
    smooth : bool
        Add a rolling mean smoother line. Default True. With ``group_level``,
        one line per group, so drift within an acquisition session is not
        averaged with the next session. The line breaks wherever the gap
        between consecutive run-order values exceeds ten times the median gap.
    smooth_window : int
        Window size for rolling mean. Default 5.
    title : str
        Figure title.
    subtitle : str
        Italic line below title.
    figsize : tuple or None
        Figure size. Auto-calculated if None.
    fontsize : int
        Base font size (default 10).
    save : str or None
        Save figure to this path if set.
    dpi : int
        Save resolution (default 150).
    return_data : bool
        Return ``(Figure, DataFrame)`` instead of the Figure alone. The
        table's columns are [sample, run_order, missing_rate, group].

    Returns
    -------
    matplotlib.figure.Figure or tuple of (Figure, DataFrame)
        The figure, or with ``return_data=True`` the figure and its data
        table [sample, run_order, missing_rate, group].

    Examples
    --------
    >>> fig = missing_runorder(df)
    >>> fig = missing_runorder(df, group_level="Batch", smooth=True)
    """
    has_mi = isinstance(df.columns, pd.MultiIndex)
    n_samples = len(df.columns)

    # Per-sample missingness rate
    missing_rate = df.isna().mean(axis=0).values

    # Run order
    if run_order is None:
        x = np.arange(n_samples)
        x_label = "Sample index"
    else:
        x = np.array(run_order)
        x_label = "Run order"
    # Times (datetime64, Timestamps): plot on matplotlib's date axis. Everything
    # below then works on plain numbers (days), padding included.
    is_time = _is_time(run_order)
    if is_time:
        x = mdates.date2num(_as_naive_times(run_order))
        x_label = "Run time"

    if figsize is None:
        figsize = (10, 5)

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")

    # Plot points, optionally coloured by group
    grouped = False
    labels: np.ndarray | None = None
    groups: list | None = None
    if group_level is not None and has_mi:
        grouped = True
        if isinstance(group_level, str):
            grp_lv = list(df.columns.names).index(group_level)
        else:
            grp_lv = group_level
        labels = np.array(df.columns.get_level_values(grp_lv))
        groups = list(dict.fromkeys(labels))

        _, cmap = _assign_colors(np.array(groups), 0)

        for grp in groups:
            mask = labels == grp
            ax.scatter(x[mask], missing_rate[mask], c=cmap[grp], label=grp,
                       s=40, alpha=0.7, edgecolors="white", linewidths=0.5)
    else:
        ax.scatter(x, missing_rate, c="#2d2d2d", s=40, alpha=0.7,
                   edgecolors="white", linewidths=0.5)

    # Smoother line (rolling mean). When grouped (e.g. by batch) the smoother is
    # computed within each group, so it shows within-session drift and stops at
    # group boundaries instead of averaging two separate sessions together.
    # Either way the line breaks across large gaps in run order.
    if smooth and n_samples >= smooth_window:
        def _smoothed(xs, ys):
            """Sorted x and rolling mean, with NaN breaks across large gaps so
            the line does not draw a flat segment through empty run order."""
            si = np.argsort(xs)
            xs = xs[si].astype(float)
            ys = pd.Series(ys[si]).rolling(
                window=smooth_window, center=True, min_periods=1
            ).mean().to_numpy(dtype=float)
            if xs.size > 2:
                gaps = np.diff(xs)
                pos = gaps[gaps > 0]
                if pos.size:
                    breaks = np.where(gaps > 10 * np.median(pos))[0] + 1
                    xs = np.insert(xs, breaks, np.nan)
                    ys = np.insert(ys, breaks, np.nan)
            return xs, ys

        smooth_label: str | None = f"Rolling mean (n={smooth_window})"
        if grouped and labels is not None and groups is not None:
            segments = [(x[labels == g], missing_rate[labels == g]) for g in groups]
        else:
            segments = [(x, missing_rate)]
        for xs, ys in segments:
            if xs.size < 2:
                continue
            ax.plot(*_smoothed(xs, ys), color="#CC4444", linewidth=2, alpha=0.8,
                    label=smooth_label)
            smooth_label = None  # one legend entry however many lines

    # Dataset mean line
    mean_missing = missing_rate.mean()
    ax.axhline(mean_missing, color="#666666", linestyle="--", linewidth=1,
               alpha=0.8, label=f"Mean: {mean_missing:.1%}")

    # Axis formatting
    if is_time:
        pad = max((x.max() - x.min()) * 0.02, 1 / 24)  # 2% of the span, at least 1 h
        ax.set_xlim(x.min() - pad, x.max() + pad)
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    else:
        ax.set_xlim(x.min() - 0.5, x.max() + 0.5)
    ax.set_ylim(0, min(1.05, missing_rate.max() * 1.2 + 0.05))
    ax.set_xlabel(x_label, fontsize=fontsize)
    ax.set_ylabel("Missing rate per sample", fontsize=fontsize)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1))
    ax.tick_params(labelsize=fontsize - 1)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend
    ax.legend(fontsize=fontsize - 1, loc="upper right")

    # Title and subtitle (stacked in the top margin; point-based offsets so the
    # two never overlap regardless of figure size)
    if title:
        ax.set_title(title, fontsize=fontsize + 2, fontweight="bold",
                     pad=24 if subtitle else 10)
    if subtitle:
        ax.annotate(
            subtitle, xy=(0.5, 1.0), xycoords="axes fraction",
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom",
            fontsize=fontsize - 1, fontstyle="italic", color="#666666"
        )

    fig.tight_layout()

    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    if return_data:
        return fig, _data_missing_runorder(df, run_order=run_order, group_level=group_level)
    return fig

def missing_mechanism(
    df: pd.DataFrame,
    *,
    method: str = "mannwhitneyu",
    alpha: float = 0.05,
    min_present: int = 3,
    feature_type: str = "PROT",
    show_scatter: bool = True,
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
) -> tuple[plt.Figure, pd.DataFrame]:
    """Classify per-feature missing-data mechanism and plot the result.

    For each feature, compares the per-sample mean abundance of samples where
    the feature is detected against samples where it is missing (one-sided
    Mann-Whitney U). Significantly higher present-side means => MNAR (the
    feature drops out preferentially in low-abundance samples).

    Parameters
    ----------
    df : DataFrame
        features (rows) x samples (columns). NaN = missing.
    method : str
        Classification method. Only "mannwhitneyu" is currently implemented.
    alpha : float
        Significance threshold for the MNAR call.
    min_present : int
        Minimum number of detected samples, and of missing samples, needed to
        test a feature. Features with fewer on either side are "INSUFFICIENT".
        So are features where the sample counts make ``alpha`` unreachable: with
        three detected and three missing, the smallest possible one-sided p-value
        is 1/20 = 0.05, so the test cannot decide at ``alpha=0.05``.
    feature_type : str
        "PROT" | "GENE" | "PEPTIDE".
    show_scatter : bool
        Show the abundance-vs-missing-rate scatter panel.
    title : str, optional
        Figure title. None => auto from feature_type.
    subtitle : str
        Italic line below the title.
    figsize : tuple, optional
        Auto-sized when None.
    fontsize : int
        Base font size.
    save : str, optional
        Path to save the figure.
    dpi : int
        Save resolution.

    Returns
    -------
    fig : matplotlib.figure.Figure
    classification : DataFrame
        Columns: feature, mechanism, missing_rate, mean_abundance, p_value.
        mechanism is one of {"MNAR", "MAR", "INSUFFICIENT"}. "MAR" means no
        evidence of abundance-dependent dropout; the test does not separate
        missing-at-random from missing-completely-at-random.

    Examples
    --------
    >>> fig, table = missing_mechanism(df)
    >>> fig, table = missing_mechanism(df, alpha=0.01, show_scatter=False)
    >>> table.query("mechanism == 'MNAR'")
"""
    if method != "mannwhitneyu":
        raise ValueError(
            f"method must be 'mannwhitneyu' (only option in v0.2.0). Got: {method!r}"
        )
    fl = _get_feature_labels(feature_type)
    classification = _classify_mechanism(df, min_present=min_present, alpha=alpha)

    if title is None:
        title = f"Missing-data mechanism ({fl['plural']})"

    # Stable category order for plotting. These are exactly the labels
    # _classify_mechanism can return. It does not separate MCAR from MAR, so
    # plotting an MCAR bar would show a permanently empty category, which reads
    # as "tested for MCAR and found none".
    categories = ["MNAR", "MAR", "INSUFFICIENT"]
    counts = classification["mechanism"].value_counts().reindex(categories, fill_value=0)

    # Literature-standard colours
    colors = {
        "MNAR": "#C44E52",
        "MAR": "#E1A050",
        "INSUFFICIENT": "#8C8C8C",
    }

    if figsize is None:
        figsize = (12, 5) if show_scatter else (6, 4)

    if show_scatter:
        fig, (ax_bar, ax_sc) = plt.subplots(
            1, 2, figsize=figsize, facecolor="white",
            gridspec_kw={"width_ratios": [1, 1.6], "wspace": 0.3},
        )
    else:
        fig, ax_bar = plt.subplots(figsize=figsize, facecolor="white")
        ax_sc = None

    # --- Bar chart ---
    y_pos = np.arange(len(categories))
    bar_colors = [colors[c] for c in categories]
    ax_bar.barh(y_pos, counts.values, color=bar_colors, edgecolor="white")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(categories, fontsize=fontsize)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel(f"Number of {fl['plural']}", fontsize=fontsize)

    max_count = int(counts.max()) if len(counts) else 0
    for i, v in enumerate(counts.values):
        if v > 0:
            ax_bar.text(
                v + max(max_count * 0.02, 0.5),
                i,
                f"{int(v)}",
                va="center",
                fontsize=fontsize - 1,
            )

    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.tick_params(labelsize=fontsize - 1)

    # --- Scatter ---
    if ax_sc is not None and len(classification) > 0:
        for cat in categories:
            sub = classification[classification["mechanism"] == cat]
            if len(sub) == 0:
                continue
            ax_sc.scatter(
                sub["mean_abundance"],
                sub["missing_rate"],
                c=colors[cat],
                s=15,
                alpha=0.6,
                edgecolors="none",
                label=f"{cat} (n={len(sub)})",
            )
        ax_sc.set_xlabel(f"Mean abundance ({fl['singular']})", fontsize=fontsize)
        ax_sc.set_ylabel("Missing rate", fontsize=fontsize)
        ax_sc.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1))
        ax_sc.legend(fontsize=fontsize - 2, loc="upper right", frameon=False)
        ax_sc.spines["top"].set_visible(False)
        ax_sc.spines["right"].set_visible(False)
        ax_sc.tick_params(labelsize=fontsize - 1)

    # Adjust spacing manually rather than tight_layout (avoids gridspec/suptitle conflict)
    fig.subplots_adjust(left=0.10, right=0.97, bottom=0.13, top=0.88 if title else 0.95)
    if title:
        fig.suptitle(title, fontsize=fontsize + 2, fontweight="bold", y=0.98)
    if subtitle:
        fig.text(
            0.5, 0.92, subtitle, ha="center",
            fontsize=fontsize - 1, fontstyle="italic", color="#666666",
        )

    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    return fig, classification

@overload
def comissing_heatmap(
    df: pd.DataFrame,
    *,
    top_n: int = 50,
    cluster: bool = True,
    method: str = "average",
    feature_type: str = "PROT",
    cmap: str = "Blues",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[False] = False,
) -> plt.Figure: ...


@overload
def comissing_heatmap(
    df: pd.DataFrame,
    *,
    top_n: int = 50,
    cluster: bool = True,
    method: str = "average",
    feature_type: str = "PROT",
    cmap: str = "Blues",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[True],
) -> tuple[plt.Figure, pd.DataFrame]: ...


@overload
def comissing_heatmap(
    df: pd.DataFrame,
    *,
    top_n: int = 50,
    cluster: bool = True,
    method: str = "average",
    feature_type: str = "PROT",
    cmap: str = "Blues",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]: ...


def comissing_heatmap(
    df: pd.DataFrame,
    *,
    top_n: int = 50,
    cluster: bool = True,
    method: str = "average",
    feature_type: str = "PROT",
    cmap: str = "Blues",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]:
    """Heatmap of pairwise co-missingness for the top_n most-missing features.

    Cell (i, j) = fraction of samples where features i and j are simultaneously
    missing. Tight clusters indicate co-dropping protein complexes, batch
    failures, or correlated low-abundance features.

    Parameters
    ----------
    df : DataFrame
        features (rows) x samples (columns). NaN = missing.
    top_n : int
        Number of most-missing features to display.
    cluster : bool
        Hierarchically cluster features by co-missingness pattern.
    method : str
        scipy linkage method ("average", "complete", "ward", etc.).
    feature_type : str
        "PROT" | "GENE" | "PEPTIDE".
    cmap : str
        matplotlib colormap.
    title, subtitle : str
        Title / subtitle.
    figsize : tuple, optional
        Auto-sized when None.
    fontsize : int
        Base font size.
    save : str, optional
        Path to save the figure.
    dpi : int
        Save resolution.
    return_data : bool
        Return ``(Figure, DataFrame)`` instead of the Figure alone. The
        table's columns are [feature_a, feature_b, comissingness].

    Returns
    -------
    matplotlib.figure.Figure or tuple of (Figure, DataFrame)
        The figure, or with ``return_data=True`` the figure and its data
        table [feature_a, feature_b, comissingness].

    Examples
    --------
    >>> fig = comissing_heatmap(df)
    >>> fig = comissing_heatmap(df, top_n=20, cluster=False)
    >>> fig, table = comissing_heatmap(df, return_data=True)
"""
    fl = _get_feature_labels(feature_type)
    co_df = _comissing_matrix(df, top_n=top_n)

    if title is None:
        title = f"Co-missingness heatmap (top {len(co_df)} {fl['plural']})"

    if figsize is None:
        side = max(6.0, min(12.0, 0.15 * len(co_df) + 4))
        figsize = (side, side)

    fig, ax = plt.subplots(figsize=figsize, facecolor="white")

    if cluster and len(co_df) > 1:
        from scipy.spatial.distance import squareform
        co_vals = co_df.values
        dist = np.clip(1.0 - co_vals, 0.0, None)
        np.fill_diagonal(dist, 0.0)
        # Make sure dist is symmetric (floating-point safety)
        dist = (dist + dist.T) / 2.0
        try:
            link = hierarchy.linkage(squareform(dist, checks=False), method=method)
            order = hierarchy.leaves_list(link)
            co_df = co_df.iloc[order, :].iloc[:, order]
        except ValueError:
            # linkage raises on non-finite distances; the heatmap then keeps the
            # input order, unclustered
            pass

    # Set diagonal to NaN so it doesn't dominate the colour scale
    plot_values = co_df.values.astype(float).copy()
    np.fill_diagonal(plot_values, np.nan)

    vmax = float(np.nanmax(plot_values)) if plot_values.size and not np.all(np.isnan(plot_values)) else 1.0
    if vmax <= 0:
        vmax = 1.0

    im = ax.imshow(plot_values, aspect="equal", cmap=cmap, vmin=0, vmax=vmax)

    n = len(co_df)
    if n <= 30 and n > 0:
        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(co_df.columns, rotation=90, fontsize=fontsize - 2)
        ax.set_yticklabels(co_df.index, fontsize=fontsize - 2)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction of samples co-missing", fontsize=fontsize - 1)
    cbar.ax.tick_params(labelsize=fontsize - 2)

    ax.set_xlabel(fl["cap_plural"], fontsize=fontsize)
    ax.set_ylabel(fl["cap_plural"], fontsize=fontsize)

    # Title and subtitle stacked in the top margin, as in the other plots:
    # point offsets keep them apart at any figure size.
    if title:
        ax.set_title(title, fontsize=fontsize + 2, fontweight="bold",
                     pad=24 if subtitle else 10)
    if subtitle:
        ax.annotate(
            subtitle, xy=(0.5, 1.0), xycoords="axes fraction",
            xytext=(0, 5), textcoords="offset points",
            ha="center", va="bottom",
            fontsize=fontsize - 1, fontstyle="italic", color="#666666",
        )

    fig.tight_layout()

    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    if return_data:
        return fig, _data_comissing_heatmap(df, top_n=top_n)
    return fig

@contextmanager
def _upset_matrix_fills_nan_styles(ax):
    """Fill the dot styles upsetplot 0.9.0 leaves as NaN on pandas 3.

    upsetplot's matrix fills unset styles with in-place ``fillna`` calls on
    DataFrame columns. Under pandas 3 copy-on-write those no longer write back,
    so NaN edge colours reach ``ax.scatter`` and matplotlib raises "Invalid RGBA
    argument: nan" (jnothman/UpSetPlot#303). While active, this applies the same
    defaults upsetplot meant to: edge colour from the face colour, line width 1,
    solid lines. On pandas 2 the values are already filled and nothing changes.
    """
    def is_nan(value):
        return isinstance(value, float) and math.isnan(value)

    scatter = ax.scatter

    def filled_scatter(*args, **kwargs):
        faces, edges = kwargs.get("facecolors"), kwargs.get("edgecolors")
        if faces is not None and edges is not None:
            kwargs["edgecolors"] = [f if is_nan(e) else e for e, f in zip(edges, faces)]
        for key, default in (("linewidths", 1), ("linestyles", "solid")):
            if kwargs.get(key) is not None:
                kwargs[key] = [default if is_nan(v) else v for v in kwargs[key]]
        return scatter(*args, **kwargs)

    ax.scatter = filled_scatter
    try:
        yield
    finally:
        del ax.scatter

@overload
def missing_upset(
    df: pd.DataFrame,
    *,
    by="sample",
    group_min_frac: float = 0.5,
    min_size: int = 1,
    max_intersections: int = 50,
    feature_type: str = "PROT",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[False] = False,
) -> plt.Figure: ...


@overload
def missing_upset(
    df: pd.DataFrame,
    *,
    by="sample",
    group_min_frac: float = 0.5,
    min_size: int = 1,
    max_intersections: int = 50,
    feature_type: str = "PROT",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: Literal[True],
) -> tuple[plt.Figure, pd.DataFrame]: ...


@overload
def missing_upset(
    df: pd.DataFrame,
    *,
    by="sample",
    group_min_frac: float = 0.5,
    min_size: int = 1,
    max_intersections: int = 50,
    feature_type: str = "PROT",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]: ...


def missing_upset(
    df: pd.DataFrame,
    *,
    by="sample",
    group_min_frac: float = 0.5,
    min_size: int = 1,
    max_intersections: int = 50,
    feature_type: str = "PROT",
    title: str | None = None,
    subtitle: str = "",
    figsize: tuple[float, float] | None = None,
    fontsize: int = 10,
    save: str | None = None,
    dpi: int = 150,
    return_data: bool = False,
) -> plt.Figure | tuple[plt.Figure, pd.DataFrame]:
    """UpSet plot of which sample combinations share missing features.

    For each intersection of samples (or groups), shows how many features are
    missing in exactly that combination and no others. Bar charts show totals and
    Venn diagrams stop working past three sets; this answers whether particular
    replicates lose the same features together, which is what separates technical
    dropout from biology at small n.

    Every feature with at least one missing value belongs to exactly one
    intersection. Fully detected features carry no intersection information and are
    excluded.

    Requires upsetplot (``pip install mismap-qc[upset]``).

    Parameters
    ----------
    df : DataFrame
        features (rows) x samples (columns). NaN = missing.
    by : str or int
        ``"sample"`` (default) for one set per sample, or a MultiIndex level name
        or index for one set per group.
    group_min_frac : float
        Group mode only. A feature counts as missing in a group when it is missing
        in at least this fraction of that group's samples. The 0.5 default treats a
        feature as lost in a group once it is absent from the majority of it.
    min_size : int
        Intersections smaller than this are not drawn.
    max_intersections : int
        Draw at most this many intersections, largest first. Intersection count
        grows quickly with sample count, and an uncapped plot is unreadable past a
        few dozen samples. Truncation is annotated on the figure, and
        ``return_data=True`` still returns every intersection.
    feature_type : str
        "PROT" | "GENE" | "PEPTIDE".
    title, subtitle : str
        Title / subtitle. Title is auto-generated when None.
    figsize : tuple, optional
        Auto-sized when None.
    fontsize : int
        Base font size.
    save : str, optional
        Path to save the figure.
    dpi : int
        Save resolution.
    return_data : bool
        Return ``(Figure, DataFrame)`` instead of just the Figure. Schema:
        [feature, members, n_features, rank, plotted].

    Returns
    -------
    matplotlib.figure.Figure or tuple of (Figure, DataFrame)
        The figure, or with ``return_data=True`` the figure and its data
        table [feature, members, n_features, rank, plotted].

    Examples
    --------
    >>> fig = missing_upset(df)
    >>> fig = missing_upset(df, by="Condition", group_min_frac=0.5)
    >>> fig, table = missing_upset(df, min_size=2, return_data=True)
    >>> table.query("~plotted")
"""
    try:
        import upsetplot
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch
        raise ImportError(
            "missing_upset() requires upsetplot. Install it with "
            "'pip install mismap-qc[upset]' or 'pip install upsetplot'."
        ) from exc

    fl = _get_feature_labels(feature_type)
    frame, members_of = _upset_intersections(
        df,
        with_members=True,
        by=by,
        group_min_frac=group_min_frac,
        min_size=min_size,
        max_intersections=max_intersections,
    )
    shown = frame[frame["plotted"]] if len(frame) else frame

    n_total = int(frame["rank"].nunique()) if len(frame) else 0
    n_shown = int(shown["rank"].nunique()) if len(shown) else 0

    if title is None:
        unit = "samples" if (isinstance(by, str) and by == "sample") else "groups"
        title = f"Co-missingness across {unit} ({n_shown} intersections)"

    if len(shown) == 0:
        fig, ax = plt.subplots(figsize=figsize or (7.0, 3.0), facecolor="white")
        _clean_ax(ax)
        if not df.isna().to_numpy().any():
            message = f"No missing values: every {fl['singular']} is detected in every sample"
        elif n_total == 0:
            message = (
                f"No {fl['singular']} is missing in {group_min_frac:.0%} of a group's "
                f"samples (group_min_frac={group_min_frac})"
            )
        else:
            message = f"No intersection reaches min_size={min_size}"
        ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=fontsize)
        if title:
            ax.set_title(title, fontsize=fontsize + 2, fontweight="bold", pad=10)
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")
        if return_data:
            return fig, frame
        return fig

    # The member tuples, not shown["members"].str.split("|"): a set name may
    # itself contain "|".
    memberships = [members_of[rank] for rank in shown["rank"]]

    if figsize is None:
        n_sets = len({name for m in memberships for name in m})
        width = max(7.0, min(16.0, 0.30 * n_shown + 4.0))
        height = max(4.5, min(12.0, 0.28 * n_sets + 3.0))
        figsize = (width, height)

    fig = plt.figure(figsize=figsize, facecolor="white")
    # upsetplot 0.9.0 uses chained inplace fillna internally, which emits several
    # pandas warnings per call: FutureWarning on pandas 2, ChainedAssignmentError
    # on pandas 3, and Pandas4Warning for its inplace= calls on pandas 3.1. They
    # are upstream and not actionable by callers of this
    # function, so they are suppressed here rather than shown. Scoped to these
    # calls only, so warnings from our own code still surface.
    with mpl.rc_context({"font.size": fontsize}), _warnings.catch_warnings():
        _warnings.simplefilter("ignore", FutureWarning)
        _warnings.simplefilter("ignore", pd.errors.ChainedAssignmentError)
        if _PANDAS4_WARNING is not None:  # pandas >= 3.1: inplace= deprecations
            _warnings.simplefilter("ignore", _PANDAS4_WARNING)
        series = upsetplot.from_memberships(memberships)
        # show_counts is deliberately off: upsetplot 0.9.0 draws those labels in a
        # way matplotlib 3.10 rejects ("only 0-dimensional arrays can be converted
        # to Python scalars") and the figure then fails at draw time, not at
        # construction. Intersection sizes are on the bar axis and in the
        # return_data table.
        upset = upsetplot.UpSet(
            series,
            subset_size="count",
            sort_by="cardinality",
            facecolor="#2d2d2d",
        )
        draw_matrix = upset.plot_matrix

        def plot_matrix(ax):
            with _upset_matrix_fills_nan_styles(ax):
                return draw_matrix(ax)

        upset.plot_matrix = plot_matrix  # type: ignore[method-assign]
        upset.plot(fig=fig)

    caption = subtitle
    if n_shown < n_total:
        truncation = f"showing the {n_shown} largest of {n_total} intersections"
        caption = f"{subtitle} | {truncation}" if subtitle else truncation

    # Title and caption are stacked above the UpSet axes, which upsetplot lays out
    # itself. y positions are chosen so the caption clears the title's descenders.
    if title:
        fig.suptitle(title, y=0.995, va="top", fontsize=fontsize + 2, fontweight="bold")
    if caption:
        fig.text(
            0.5, 0.955 if title else 0.99, caption, ha="center", va="top",
            fontsize=fontsize - 1, fontstyle="italic", color="#666666",
        )

    if save:
        fig.savefig(save, dpi=dpi, bbox_inches="tight", facecolor="white")

    if return_data:
        return fig, frame
    return fig


def _data_missing_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Long-form schema for missing_matrix: columns [feature, sample, missing]."""
    if isinstance(df.columns, pd.MultiIndex):
        df_flat = df.copy()
        df_flat.columns = pd.Index(
            ["__".join(str(x) for x in c) for c in df_flat.columns]
        )
    else:
        df_flat = df
    long = df_flat.isna().stack(future_stack=True).reset_index()
    long.columns = ["feature", "sample", "missing"]
    long["feature"] = long["feature"].astype(str)
    long["sample"] = long["sample"].astype(str)
    return long

def _data_completeness_bars(df: pd.DataFrame, group_level) -> pd.DataFrame:
    """Schema: columns [group, completeness, n_samples]."""
    if isinstance(df.columns, pd.MultiIndex):
        if isinstance(group_level, str):
            gl = list(df.columns.names).index(group_level)
        else:
            gl = group_level
        groups = np.array([t[gl] for t in df.columns])
    else:
        # Treat the whole df as one synthetic group, matching plot behavior.
        groups = np.array(["All samples"] * df.shape[1])
    rows = []
    for g in pd.unique(groups):
        mask = groups == g
        sub = df.iloc[:, mask]
        # Mean per-sample detection rate within the group
        comp = float(sub.notna().mean(axis=0).mean()) if mask.any() else 0.0
        rows.append((g, comp, int(mask.sum())))
    return pd.DataFrame(rows, columns=["group", "completeness", "n_samples"])

def _data_completeness_violin(df: pd.DataFrame, group_level, *, level: str = "samples") -> pd.DataFrame:
    """Long-form schema: columns [group, member, value, level]. One row per
    (group, member): a sample's completeness (level="samples") or a feature's
    detection rate (level="features") within the group."""
    if isinstance(df.columns, pd.MultiIndex):
        if isinstance(group_level, str):
            gl = list(df.columns.names).index(group_level)
        else:
            gl = group_level
        labels = np.array(df.columns.get_level_values(gl))
    else:
        labels = np.array(["All samples"] * df.shape[1])
    rows = []
    for g in dict.fromkeys(labels):
        sub = df.loc[:, labels == g]
        vals = sub.notna().mean(axis=1) if level == "features" else sub.notna().mean(axis=0)
        for member, value in zip(vals.index, np.asarray(vals.values, dtype=float)):
            rows.append((g, str(member), float(value), level))
    return pd.DataFrame(rows, columns=["group", "member", "value", "level"])

def _data_detection_waterfall(df: pd.DataFrame, group_level=None) -> pd.DataFrame:
    """Schema: columns [feature, group, detection_rate, rank]. One row per feature
    per curve the plot draws: per group with ``group_level``, otherwise one
    "All samples" curve. ``rank`` counts within the group."""
    if group_level is not None and isinstance(df.columns, pd.MultiIndex):
        gl = (list(df.columns.names).index(group_level)
              if isinstance(group_level, str) else group_level)
        labels = np.array(df.columns.get_level_values(gl))
    else:
        labels = np.array(["All samples"] * df.shape[1])
    parts = []
    for g in dict.fromkeys(labels):
        rates = df.loc[:, labels == g].notna().mean(axis=1).sort_values(ascending=False)
        parts.append(pd.DataFrame(
            {
                "feature": [str(x) for x in rates.index],
                "group": g,
                "detection_rate": rates.to_numpy(dtype=float),
                "rank": np.arange(1, len(rates) + 1, dtype=int),
            }
        ))
    return pd.concat(parts, ignore_index=True)

def _data_missing_runorder(df, run_order=None, group_level=None) -> pd.DataFrame:
    """Schema: columns [sample, run_order, missing_rate, group]. ``run_order``
    holds timestamps when the run order was given as times."""
    missing_rate = df.isna().mean(axis=0).values.astype(float)
    sample_names = [str(c) for c in df.columns]
    ro: np.ndarray | pd.Series
    if run_order is None:
        ro = np.arange(len(df.columns), dtype=float)
    elif _is_time(run_order):
        ro = pd.Series(run_order).reset_index(drop=True)  # keep the timestamps
    else:
        ro = np.asarray(run_order, dtype=float)
    groups = [None] * len(df.columns)
    if group_level is not None and isinstance(df.columns, pd.MultiIndex):
        if isinstance(group_level, str):
            gl = list(df.columns.names).index(group_level)
        else:
            gl = group_level
        groups = [t[gl] for t in df.columns]
    return pd.DataFrame(
        {
            "sample": sample_names,
            "run_order": ro,
            "missing_rate": missing_rate,
            "group": groups,
        }
    )

def _data_comissing_heatmap(df: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """Long-form schema: columns [feature_a, feature_b, comissingness]. Upper triangle only."""
    co_df = _comissing_matrix(df, top_n=top_n)
    cols = ["feature_a", "feature_b", "comissingness"]
    if len(co_df) < 2:
        return pd.DataFrame(columns=cols)
    n = len(co_df)
    iu = np.triu_indices(n, k=1)
    names = list(co_df.index)
    rows = [
        (names[i], names[j], float(co_df.iloc[i, j])) for i, j in zip(iu[0], iu[1])
    ]
    return pd.DataFrame(rows, columns=cols)

def _data_missing_upset(
    df: pd.DataFrame,
    *,
    by="sample",
    group_min_frac: float = 0.5,
    min_size: int = 1,
    max_intersections: int = 50,
) -> pd.DataFrame:
    """Schema: columns [feature, members, n_features, rank, plotted]. One row per
    feature with at least one missing value. Intersections beyond max_intersections
    are present with plotted=False rather than dropped."""
    return _upset_intersections(
        df,
        by=by,
        group_min_frac=group_min_frac,
        min_size=min_size,
        max_intersections=max_intersections,
    )


_RETURN_DATA_SCHEMAS = {
    "missing_matrix": ["feature", "sample", "missing"],
    "completeness_bars": ["group", "completeness", "n_samples"],
    "completeness_violin": ["group", "member", "value", "level"],
    "detection_waterfall": ["feature", "group", "detection_rate", "rank"],
    "missing_runorder": ["sample", "run_order", "missing_rate", "group"],
    "comissing_heatmap": ["feature_a", "feature_b", "comissingness"],
    "missing_upset": ["feature", "members", "n_features", "rank", "plotted"],
}

# Legacy alias for missing_matrix
rna_missing_matrix = missing_matrix
