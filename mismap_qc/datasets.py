"""Bundled example data: load_example()."""
from __future__ import annotations

from importlib.resources import files

import pandas as pd


def load_example() -> pd.DataFrame:
    """Load the bundled toy RNA-Seq dataset, 80 genes x 30 samples.

    The columns are a three-level MultiIndex: ``Medium_Type`` (Fresh,
    Conditioned), ``Medium_Condition`` (SF, FBS, AS) and ``OMS_ID``. Each of
    the six Type x Condition groups holds five samples, and the same five
    ``OMS_ID`` values repeat in every group. About 23% of values are missing,
    most in the serum-free (SF) samples (37%, against 20% for AS and 12% for
    FBS). The quickstart runs on it as written.

    The data is synthetic. ``make_toy_data.py`` in the repository regenerates it.

    Returns
    -------
    DataFrame
        Genes (rows) x samples (columns). NaN marks a missing value.

    Examples
    --------
    >>> df = load_example()
    >>> report = qc(df, group_level="Medium_Condition", feature_type="GENE")
    """
    resource = files("mismap_qc").joinpath("data").joinpath("toy_rnaseq.csv")
    with resource.open("r", encoding="utf-8") as fh:
        return pd.read_csv(fh, index_col=0, header=[0, 1, 2])
