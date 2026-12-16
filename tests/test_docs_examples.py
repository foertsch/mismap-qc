"""The README quick start and docs/quickstart.md run as written (#43).

Every ```python block in each file is executed in order, in one namespace per
file, the way a reader would paste them. A block preceded by an
``<!-- not run: reason -->`` comment is skipped; the reason says why (it needs
the reader's own data). Output written as a comment under ``print(repr(report))``
must match what the code prints.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", ROOT / "docs" / "quickstart.md"]

# The examples call missing_upset(), which needs the [upset] extra.
pytest.importorskip("upsetplot", reason="the quickstart uses missing_upset")

_BLOCK = re.compile(r"(<!-- not run:[^>]*-->\s*\n)?```python\n(.*?)```", re.DOTALL)


def _blocks(path: Path) -> list[tuple[str, bool]]:
    """(code, runs) for every python block in the file."""
    return [(m.group(2), m.group(1) is None) for m in _BLOCK.finditer(path.read_text())]


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_examples_run_as_written(path):
    if not path.exists():
        pytest.skip("running from a build that does not ship this file")
    blocks = _blocks(path)
    assert any(runs for _, runs in blocks)
    ns: dict = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i, (code, runs) in enumerate(blocks):
            if not runs:
                continue
            try:
                exec(compile(code, f"<{path.name} block {i + 1}>", "exec"), ns)  # noqa: S102
            except Exception as exc:  # noqa: BLE001
                pytest.fail(f"{path.name} block {i + 1} failed: {exc!r}\n{code}")
            finally:
                plt.close("all")


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_shown_repr_matches_the_code(path):
    if not path.exists():
        pytest.skip("running from a build that does not ship this file")
    from mismap_qc import load_example, qc

    shown = re.findall(r"print\(repr\(report\)\)\n# (MismapReport\(.*\))", path.read_text())
    assert shown, "the quickstart should show the report's one-line repr"
    report = qc(load_example(), group_level="Medium_Condition", feature_type="GENE")
    assert set(shown) == {repr(report)}


def test_skipped_blocks_say_why():
    for path in DOCS:
        if path.exists():
            for reason in re.findall(r"<!-- not run:([^>]*)-->", path.read_text()):
                assert reason.strip(), f"{path.name}: a skipped block needs a reason"


def test_load_example_matches_its_docstring():
    from mismap_qc import load_example

    df = load_example()
    assert df.shape == (80, 30)
    assert list(df.columns.names) == ["Medium_Type", "Medium_Condition", "OMS_ID"]
    assert df.T.groupby(level=["Medium_Type", "Medium_Condition"]).size().eq(5).all()
    assert df.columns.get_level_values("OMS_ID").nunique() == 5
    assert round(float(df.isna().to_numpy().mean()), 2) == 0.23
    by_condition = df.isna().T.groupby(level="Medium_Condition").mean().mean(axis=1)
    assert by_condition.idxmax() == "SF"
