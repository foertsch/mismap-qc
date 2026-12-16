# Quickstart

Every example on this page runs as written on the toy dataset that ships with the package, and a test runs them.

## Inspect a dataset

```python
from mismap_qc import load_example, qc

df = load_example()  # 80 genes x 30 samples, three column levels
report = qc(df, group_level="Medium_Condition", feature_type="GENE")
print(repr(report))
# MismapReport(n=80x30, 0 outliers, 4 MNAR genes, passed=True)
```

`report` is a frozen snapshot. Re-run `qc()` to get a new one; it never mutates.

`repr(report)`, which a notebook shows, is the one line above. `print(report)` prints the multi-section summary:

```python
print(report)
```

For your own data, read a features x samples table with one header row per column level, for example `pd.read_csv("proteomics.tsv", sep="\t", index_col=0, header=[0, 1])`, and pass the level that holds the groups as `group_level`.

## Drill into what was flagged

The report holds pandas DataFrames, so anything flagged can be queried directly:

```python
report.sample_outliers.query("flagged")
report.feature_mechanism.query("mechanism == 'MNAR'")
```

## Gate a pipeline

`assert_qc()` raises `MismapQCFailure` when a rule is violated:

```python
from mismap_qc import assert_qc

assert_qc(df, group_level="Medium_Condition", thresholds={
    "min_sample_completeness": 0.50,
    "max_mnar_fraction": 0.30,
    "max_sample_outliers": 3,
})
```

Rules carry a default severity of error, warning, or info. Warning-severity violations emit `MismapQCWarning` through the standard `warnings` module rather than raising, and can be silenced the usual way:

```python
import warnings
from mismap_qc import MismapQCWarning

warnings.filterwarnings("ignore", category=MismapQCWarning)
```

Override a rule's severity per call with `severity_overrides`.

## Get the numbers behind a plot

Seven of the plot functions accept `return_data=True` and then return `(Figure, DataFrame)` against a documented schema. `missing_mechanism()` always returns both; `missing_abundance_density()` and `missing_matrix_html()` have no table to return.

```python
from mismap_qc import detection_waterfall

fig, table = detection_waterfall(df, group_level="Medium_Condition", return_data=True)
# table columns: feature, group, detection_rate, rank
```

This matters when a plot truncates. `missing_upset()` caps the figure at the 50 largest intersections, but the returned table contains every intersection with a `plotted` column recording which ones made the figure, so nothing is hidden:

```python
from mismap_qc import missing_upset

fig, table = missing_upset(df, by="Medium_Condition", return_data=True)
table.query("~plotted")                    # what the figure left out
table.query("members == 'SF'").feature     # genes missing in the SF group and no other
```

## Start from AnnData

<!-- not run: needs an AnnData object of your own -->
```python
from mismap_qc import from_anndata, qc

df = from_anndata(adata, obs_levels=["batch", "condition"])
report = qc(df, group_level="condition")
```

`from_anndata()` needs the optional `anndata` extra: `pip install mismap-qc[anndata]`.
