"""missing_matrix_html() draws what it was given (#42, part 2).

The tests read the plotly figure embedded in the returned HTML, so they check
what a browser would draw rather than the code's intermediate variables.
"""
from __future__ import annotations

import base64
import builtins
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("plotly")

from mismap_qc import missing_matrix_html


def _decode(value):
    """plotly 6 writes numpy arrays as {'dtype', 'bdata'[, 'shape']}."""
    if isinstance(value, dict) and "bdata" in value:
        arr = np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"])
        if "shape" in value:
            arr = arr.reshape([int(n) for n in str(value["shape"]).split(",")])
        return arr.tolist()
    return value


def _figure(html):
    """(traces, layout) from the Plotly.newPlot(...) call in the HTML."""
    s = html[html.index("Plotly.newPlot(") + len("Plotly.newPlot("):].lstrip()
    dec = json.JSONDecoder()
    _, i = dec.raw_decode(s)
    data, j = dec.raw_decode(s, s.index("[", i))
    layout, _ = dec.raw_decode(s, s.index("{", j))
    for trace in data:
        for key in ("x", "y", "z"):
            if key in trace:
                trace[key] = _decode(trace[key])
    return data, layout


def _matrix(data):
    """The main heatmap: the one whose hover text reports detection status."""
    (trace,) = [t for t in data if t["type"] == "heatmap" and "Status" in str(t["hovertext"])]
    return trace


def _repeated_labels_df():
    """Ten samples, two conditions, but only five distinct innermost labels:
    rep0..rep4 in each condition, as in a plate layout."""
    cols = pd.MultiIndex.from_tuples(
        [(c, f"rep{r}") for c in ("ctrl", "treat") for r in range(5)],
        names=["condition", "replicate"],
    )
    values = np.ones((6, 10))
    values[0, 5:] = np.nan  # F0 missing in every treat sample
    values[1, 0] = np.nan
    return pd.DataFrame(values, index=[f"F{i}" for i in range(6)], columns=cols)


def test_repeated_sample_labels_keep_every_column():
    """Labels repeat across groups; the heatmap used to collapse onto the five
    distinct ones while the sparkline still spanned ten samples."""
    data, _ = _figure(missing_matrix_html(_repeated_labels_df(), cluster_samples=False,
                                          sort_features=None))
    trace = _matrix(data)
    assert len(set(trace["x"])) == 10
    assert trace["z"][0] == [1] * 5 + [0] * 5  # F0 is missing in the treat half


def test_repeated_sample_labels_still_label_the_axis():
    data, layout = _figure(missing_matrix_html(_repeated_labels_df(), cluster_samples=False,
                                               completeness=None))
    axis = layout[_matrix(data)["xaxis"].replace("x", "xaxis")]
    assert axis["ticktext"] == [f"rep{r}" for r in range(5)] * 2


def test_annotation_strip_keeps_every_column():
    data, _ = _figure(missing_matrix_html(_repeated_labels_df(), cluster_samples=False))
    strip = next(t for t in data if t["type"] == "heatmap" and t is not _matrix(data))
    assert len(set(strip["x"])) == 10
    assert strip["z"][0] == [0] * 5 + [1] * 5


def test_side_completeness_draws_per_feature_completeness():
    """completeness='side' was documented but drew nothing."""
    df = _repeated_labels_df()
    data, _ = _figure(missing_matrix_html(df, completeness="side", sort_features=None))
    (side,) = [t for t in data if t["type"] == "scatter"]
    assert side["fill"] == "tozerox"
    assert side["x"] == pytest.approx(df.notna().mean(axis=1).tolist())
    assert side["y"] == list(range(len(df)))


def test_side_completeness_shares_rows_with_the_matrix():
    data, layout = _figure(missing_matrix_html(_repeated_labels_df(), completeness="side"))
    (side,) = [t for t in data if t["type"] == "scatter"]
    matrix_y = _matrix(data)["yaxis"]
    side_axis = layout[side["yaxis"].replace("y", "yaxis")]
    assert side_axis.get("matches") == matrix_y


def test_side_completeness_threshold_is_a_vertical_line():
    _, layout = _figure(missing_matrix_html(_repeated_labels_df(), completeness="side",
                                            completeness_threshold=0.8))
    (line,) = [s for s in layout.get("shapes", []) if s.get("type") == "line"]
    assert line["x0"] == line["x1"] == 0.8


def test_below_completeness_is_unchanged():
    data, _ = _figure(missing_matrix_html(_repeated_labels_df(), cluster_samples=False))
    (spark,) = [t for t in data if t["type"] == "scatter"]
    assert spark["fill"] == "tozeroy"
    assert len(spark["x"]) == 10


def test_no_completeness_draws_no_sparkline():
    data, _ = _figure(missing_matrix_html(_repeated_labels_df(), completeness=None))
    assert [t for t in data if t["type"] == "scatter"] == []


def test_save_writes_utf8(tmp_path, monkeypatch):
    """The encoding is asked for explicitly, not left to the platform default."""
    out = tmp_path / "m.html"
    seen = {}
    real_open = builtins.open

    def spy(file, mode="r", *args, **kwargs):
        if str(file) == str(out):
            seen["encoding"] = kwargs.get("encoding")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    missing_matrix_html(_repeated_labels_df(), subtitle="Größe", save=str(out))
    assert seen["encoding"] == "utf-8"
    _, layout = _figure(out.read_bytes().decode("utf-8"))
    assert "Größe" in layout["title"]["text"]


@pytest.mark.parametrize("n_features, shown", [(120, True), (121, False)])
def test_row_labels_follow_the_static_matrix_limit(n_features, shown):
    df = pd.DataFrame(np.ones((n_features, 3)), index=[f"F{i}" for i in range(n_features)],
                      columns=["S0", "S1", "S2"])
    data, layout = _figure(missing_matrix_html(df, sort_features=None))
    axis = layout[_matrix(data)["yaxis"].replace("y", "yaxis")]
    assert axis["showticklabels"] is shown
    assert axis["ticktext"][:2] == ["F0", "F1"]


def test_below_completeness_keeps_the_sample_labels():
    """The sparkline row is the bottom axis, so the sample labels belong there.
    It hid its tick labels, and no sample label showed anywhere."""
    data, layout = _figure(missing_matrix_html(_repeated_labels_df(), cluster_samples=False))
    (spark,) = [t for t in data if t["type"] == "scatter"]
    axis = layout[spark["xaxis"].replace("x", "xaxis")]
    assert axis.get("showticklabels", True) is True
    assert axis["ticktext"] == [f"rep{r}" for r in range(5)] * 2


def test_annotation_strip_names_its_level_beside_the_strip():
    """The level name was a vertical axis title in a strip 2% of the figure
    tall, so it ran into the row labels. It is the strip's one tick label now."""
    data, layout = _figure(missing_matrix_html(_repeated_labels_df()))
    strip = next(t for t in data if t["type"] == "heatmap" and t is not _matrix(data))
    axis = layout[strip["yaxis"].replace("y", "yaxis")]
    assert axis["ticktext"] == ["condition"]
    assert axis.get("showticklabels", True) is True
    assert not axis.get("title", {}).get("text")
