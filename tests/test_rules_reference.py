"""The threshold-rules table in docs/api/validation.md matches the code (#43).

A reference table that drifts from the registry is worse than none, so every
row's name, default severity and required check are compared with
_RULE_DEFAULT_SEVERITY and _RULE_REQUIRES.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from mismap_qc.validation import _RULE_DEFAULT_SEVERITY, _RULE_REQUIRES

DOC = Path(__file__).resolve().parents[1] / "docs" / "api" / "validation.md"
pytestmark = pytest.mark.skipif(not DOC.exists(), reason="docs/ is not shipped in the sdist")

_ROW = re.compile(r"^\| `(\w+)` \| (\w+) \| .*? \| (.*?) \|$", re.MULTILINE)


def _rows():
    return {name: (severity, needs) for name, severity, needs in _ROW.findall(DOC.read_text())}


def test_every_rule_has_one_row():
    assert set(_rows()) == set(_RULE_DEFAULT_SEVERITY)


@pytest.mark.parametrize("rule", sorted(_RULE_DEFAULT_SEVERITY))
def test_row_matches_the_registry(rule):
    severity, needs = _rows()[rule]
    assert severity == _RULE_DEFAULT_SEVERITY[rule]
    check, inputs = _RULE_REQUIRES[rule]
    named = re.findall(r"`(\w+)`", needs)
    assert named[0] == check
    assert set(named[1:]) == set(inputs)


PLOTS_DOC = DOC.parent / "plots.md"


def test_return_data_table_matches_the_schema_registry():
    """docs/api/plots.md listed an intersection_id column that never existed."""
    from mismap_qc.plots import _RETURN_DATA_SCHEMAS

    rows = re.findall(r"^\| `(\w+)` \| (`.*`) \|$", PLOTS_DOC.read_text(), re.MULTILINE)
    documented = {name: re.findall(r"`(\w+)`", cols) for name, cols in rows}
    assert documented == _RETURN_DATA_SCHEMAS
