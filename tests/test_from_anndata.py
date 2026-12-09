"""Tests for from_anndata() interop reader."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from mismap_qc import from_anndata

anndata = pytest.importorskip("anndata")


def _make_adata(n_obs=12, n_vars=20, missing_frac=0.2, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(10, 2, (n_obs, n_vars))
    mask = rng.random((n_obs, n_vars)) < missing_frac
    X[mask] = np.nan
    obs = pd.DataFrame(
        {
            "batch": ["B1"] * (n_obs // 2) + ["B2"] * (n_obs - n_obs // 2),
            "condition": (["ctrl", "treat"] * ((n_obs + 1) // 2))[:n_obs],
        },
        index=[f"S{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(
        {"gene_symbol": [f"sym_{i}" for i in range(n_vars)]},
        index=[f"F{i}" for i in range(n_vars)],
    )
    return anndata.AnnData(X=X, obs=obs, var=var)


def test_basic_conversion():
    adata = _make_adata()
    df = from_anndata(adata)
    assert df.shape == (20, 12)  # features x samples (transposed)
    # Default: flat Index of sample names
    assert not isinstance(df.columns, pd.MultiIndex)


def test_obs_levels_builds_multiindex():
    adata = _make_adata()
    df = from_anndata(adata, obs_levels=["batch", "condition"])
    assert isinstance(df.columns, pd.MultiIndex)
    assert list(df.columns.names) == ["batch", "condition", "sample"]
    assert df.shape == (20, 12)


def test_var_index_uses_alt_feature_name():
    adata = _make_adata()
    df = from_anndata(adata, var_index="gene_symbol")
    assert list(df.index)[:3] == ["sym_0", "sym_1", "sym_2"]


def test_missing_value_zero():
    rng = np.random.default_rng(0)
    X = rng.random((5, 10))
    X[X < 0.3] = 0  # ~30% zeros
    adata = anndata.AnnData(X=X)
    df = from_anndata(adata, missing_value="zero")
    assert df.isna().sum().sum() > 0
    # No zeros remain
    assert (df.fillna(1) > 0).all().all()


def test_missing_value_threshold():
    X = np.array([[0.5, 1.5, 2.5], [0.1, 5.0, 0.8]])
    adata = anndata.AnnData(X=X)
    df = from_anndata(adata, missing_value=1.0)
    # Values <= 1.0 become NaN
    # df is 3 features x 2 samples (transposed)
    arr = df.values
    assert np.isnan(arr).sum() == 3  # 0.5, 0.1, 0.8 are below threshold


def test_layer_selection():
    rng = np.random.default_rng(0)
    X = rng.normal(10, 2, (4, 6))
    layer = rng.normal(20, 2, (4, 6))
    adata = anndata.AnnData(X=X, layers={"norm": layer})
    df_x = from_anndata(adata)
    df_l = from_anndata(adata, layer="norm")
    assert not np.allclose(df_x.values, df_l.values)


def test_unknown_layer_raises():
    adata = _make_adata()
    with pytest.raises(ValueError, match="Layer 'missing' not in adata.layers"):
        from_anndata(adata, layer="missing")


def test_unknown_obs_levels_raises():
    adata = _make_adata()
    with pytest.raises(ValueError, match="obs_levels not present"):
        from_anndata(adata, obs_levels=["nonexistent"])


def test_unknown_var_index_raises():
    adata = _make_adata()
    with pytest.raises(ValueError, match="var_index"):
        from_anndata(adata, var_index="nonexistent")


def test_invalid_missing_value_raises():
    adata = _make_adata()
    with pytest.raises(ValueError, match="missing_value must be"):
        from_anndata(adata, missing_value="invalid")


def test_non_anndata_raises():
    with pytest.raises(TypeError, match="Expected AnnData"):
        from_anndata({"X": np.zeros((3, 3))})


def test_sparse_input_densified():
    sparse = pytest.importorskip("scipy.sparse")
    rng = np.random.default_rng(0)
    X = rng.random((5, 10))
    X[X < 0.3] = 0
    X_sparse = sparse.csr_matrix(X)
    adata = anndata.AnnData(X=X_sparse)
    df = from_anndata(adata)
    assert df.shape == (10, 5)
    assert isinstance(df, pd.DataFrame)


def test_roundtrip_into_qc():
    """End-to-end: AnnData -> from_anndata -> qc()."""
    from mismap_qc import qc

    adata = _make_adata()
    df = from_anndata(adata, obs_levels=["condition"])
    report = qc(df, group_level="condition")
    assert report.passed in (True, False)  # whatever it is, it didn't crash
    assert report.n_features == 20
    assert report.n_samples == 12


# --- review fixes (#41) ----------------------------------------------------


def _features_by_samples_adata():
    """3 features stored as obs, 2 samples as var: the 'already features x
    samples' layout that transpose=False is for. Non-square on purpose."""
    X = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]])
    obs = pd.DataFrame({"gene_symbol": ["g1", "g2", "g3"]}, index=["F0", "F1", "F2"])
    var = pd.DataFrame({"condition": ["ctrl", "treat"]}, index=["S0", "S1"])
    return anndata.AnnData(X=X, obs=obs, var=var)


def test_transpose_false_labels_features_and_samples():
    adata = _features_by_samples_adata()
    with pytest.warns(DeprecationWarning, match=r"adata\.T"):
        df = from_anndata(adata, transpose=False)
    assert list(df.index) == ["F0", "F1", "F2"]
    assert list(df.columns) == ["S0", "S1"]
    assert df.loc["F0", "S1"] == 2.0
    assert np.isnan(df.loc["F1", "S1"])


def test_transpose_false_square_is_not_swapped():
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    adata = anndata.AnnData(X=X, obs=pd.DataFrame(index=["F0", "F1"]),
                            var=pd.DataFrame(index=["S0", "S1"]))
    with pytest.warns(DeprecationWarning):
        df = from_anndata(adata, transpose=False)
    assert list(df.index) == ["F0", "F1"] and list(df.columns) == ["S0", "S1"]
    assert df.loc["F0", "S1"] == 2.0


def test_transpose_false_is_the_same_as_passing_adata_t():
    """obs_levels and var_index then read adata.T's obs and var."""
    adata = _features_by_samples_adata()
    kwargs = {"obs_levels": ["condition"], "var_index": "gene_symbol"}
    with pytest.warns(DeprecationWarning):
        old = from_anndata(adata, transpose=False, **kwargs)
    pd.testing.assert_frame_equal(old, from_anndata(adata.T, **kwargs))
    assert list(old.index) == ["g1", "g2", "g3"]
    assert list(old.columns.get_level_values("condition")) == ["ctrl", "treat"]


def test_transpose_deprecation_points_at_the_caller():
    with pytest.warns(DeprecationWarning) as record:
        from_anndata(_features_by_samples_adata(), transpose=False)
    assert record[0].filename == __file__


def test_missing_value_threshold_is_inclusive():
    """The documented rule: values at or below the threshold are missing."""
    adata = anndata.AnnData(X=np.array([[-1.0, 0.0, 1e-9, 2.0]]))
    df = from_anndata(adata, missing_value=0.0)
    assert df.iloc[:, 0].isna().tolist() == [True, True, False, False]


def test_missing_value_is_checked_before_densifying(monkeypatch):
    sparse = pytest.importorskip("scipy.sparse")
    adata = anndata.AnnData(X=sparse.csr_matrix(np.eye(3)))

    def _no_densify(self, *args, **kwargs):
        raise AssertionError("densified before missing_value was checked")

    monkeypatch.setattr(type(adata.X), "toarray", _no_densify)
    with pytest.raises(ValueError, match="missing_value must be"):
        from_anndata(adata, missing_value="invalid")


def test_empty_x_names_the_layers():
    adata = anndata.AnnData(obs=pd.DataFrame(index=["S0", "S1"]),
                            var=pd.DataFrame(index=["F0"]))
    adata.layers["counts"] = np.ones((2, 1))
    with pytest.raises(ValueError, match=r"adata\.X is empty.*layer='counts'"):
        from_anndata(adata)


def test_empty_x_without_layers_says_so():
    adata = anndata.AnnData(obs=pd.DataFrame(index=["S0"]), var=pd.DataFrame(index=["F0"]))
    with pytest.raises(ValueError, match=r"adata\.X is empty and adata has no layers"):
        from_anndata(adata)


def test_large_sparse_warning_points_at_the_caller(monkeypatch):
    sparse = pytest.importorskip("scipy.sparse")
    import mismap_qc.io

    monkeypatch.setattr(mismap_qc.io, "_DENSIFY_WARN_BYTES", 0)
    with pytest.warns(UserWarning, match="Densifying a large sparse matrix") as record:
        from_anndata(anndata.AnnData(X=sparse.csr_matrix(np.eye(3))))
    assert record[0].filename == __file__
