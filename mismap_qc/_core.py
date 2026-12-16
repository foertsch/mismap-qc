"""Core helpers: palettes, feature-type labels, axis layout, warning attribution."""
from __future__ import annotations

import functools as _functools
import os as _os
import sys as _sys
import types as _types
import warnings as _warnings
from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar, cast

import matplotlib as mpl
import numpy as np
import pandas as pd

_PACKAGE_DIR = _os.path.dirname(_os.path.abspath(__file__))


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _keyword_only_after_df(*names: str) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Accept the old positional arguments after ``df`` for one deprecation cycle.

    The decorated function is keyword-only after ``df``. ``names`` lists the
    arguments in their old positional order. A call that still passes some of
    them by position works, with a DeprecationWarning naming them, and raises
    the same TypeErrors Python would for too many arguments or a duplicate.
    Type checkers see the keyword-only signature, which is where this is going.
    """

    def decorate(func: Callable[_P, _R]) -> Callable[_P, _R]:
        @_functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if len(args) > 1:
                extra = args[1:]
                if len(extra) > len(names):
                    raise TypeError(
                        f"{func.__name__}() takes at most {len(names) + 1} positional "
                        f"arguments ({len(args)} given)"
                    )
                given = names[: len(extra)]
                for name in given:
                    if name in kwargs:
                        raise TypeError(
                            f"{func.__name__}() got multiple values for argument {name!r}"
                        )
                _warnings.warn(
                    f"Passing {', '.join(given)} to {func.__name__}() by position is "
                    f"deprecated; pass {'it' if len(given) == 1 else 'them'} by keyword "
                    f"({', '.join(f'{n}=...' for n in given)}). Everything after df will "
                    "be keyword-only in a future release.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                kwargs.update(zip(given, extra, strict=True))
                args = args[:1]
            return func(*args, **kwargs)

        return cast(Callable[_P, _R], wrapper)

    return decorate


def _require_features_and_samples(df: pd.DataFrame, func_name: str) -> None:
    """Raise a clear ValueError for a frame with no rows or no columns, instead
    of the ZeroDivisionError or empty-reduction error the computation hits."""
    n_features, n_samples = df.shape
    if n_features == 0 or n_samples == 0:
        raise ValueError(
            f"{func_name}() needs at least one feature and one sample; got a "
            f"{n_features} x {n_samples} DataFrame."
        )


def _stacklevel_outside_package() -> int:
    """stacklevel attributing a warning to the first caller outside mismap_qc.

    Python hides DeprecationWarning by default unless it is attributed to
    __main__, and any warning is more useful pointing at the caller's line than
    at mismap_qc's. Public functions reach the code that warns through different
    numbers of internal frames, so a fixed stacklevel would point some of them
    inside the package.
    """
    frame: _types.FrameType | None = _sys._getframe(1)
    level = 1
    while frame is not None and _os.path.abspath(frame.f_code.co_filename).startswith(
        _PACKAGE_DIR
    ):
        frame = frame.f_back
        level += 1
    return level


_PALETTES = [
    ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
     "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"],
    ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E",
     "#E6AB02", "#A6761D", "#666666", "#F781BF", "#A65628"],
    ["#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00",
     "#FFFF33", "#A65628", "#F781BF", "#999999", "#66C2A5"],
]

FEATURE_TYPES = {
    "PROT": {"singular": "protein", "plural": "proteins", "cap_singular": "Protein", "cap_plural": "Proteins"},
    "GENE": {"singular": "gene", "plural": "genes", "cap_singular": "Gene", "cap_plural": "Genes"},
    "PEPTIDE": {"singular": "peptide", "plural": "peptides", "cap_singular": "Peptide", "cap_plural": "Peptides"},
}

def _get_feature_labels(feature_type: str) -> dict:
    """Get label strings for a feature type. Returns PROT labels if unknown."""
    return FEATURE_TYPES.get(feature_type.upper(), FEATURE_TYPES["PROT"])

def _assign_colors(
    labels: np.ndarray,
    palette_idx: int,
    overrides: dict[str, str] | None = None,
) -> tuple[np.ndarray, dict]:
    palette = _PALETTES[palette_idx % len(_PALETTES)]
    unique = list(dict.fromkeys(labels))
    cmap = {u: palette[i % len(palette)] for i, u in enumerate(unique)}
    if overrides:
        for k, v in overrides.items():
            if k in cmap:
                cmap[k] = v
    rgb_lut = np.array([mpl.colors.to_rgb(cmap[lab]) for lab in unique])
    idx_map = {u: i for i, u in enumerate(unique)}
    indices = np.array([idx_map[lab] for lab in labels])
    return rgb_lut[indices], cmap

def _clean_ax(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

def _resolve_color_overrides(annotation_colors, df_columns):
    """Build {int_level: {factor: hex}} lookup from user's annotation_colors."""
    out: dict[int, dict[str, str]] = {}
    if not annotation_colors or not isinstance(df_columns, pd.MultiIndex):
        return out
    for key, val in annotation_colors.items():
        if isinstance(key, int):
            out[key] = val
        elif isinstance(key, str):
            for i, n in enumerate(df_columns.names):
                if n == key:
                    out[i] = val
                    break
    return out
