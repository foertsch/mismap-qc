"""Pure-numeric analytical helpers shared by qc() and the plot functions.

None of these produce figures. Each operates on a features x samples DataFrame
(or a derived structure) and returns a DataFrame, Series, or dict.
"""
from __future__ import annotations

import warnings
from math import comb

import numpy as np
import pandas as pd

from ._core import _stacklevel_outside_package


def _resolve_group_labels(df: pd.DataFrame, group_level):
    """Return (level_index, group_array) or (None, None) when group_level is None."""
    if group_level is None:
        return None, None
    if not isinstance(df.columns, pd.MultiIndex):
        # ValueError, not the TypeError ruff suggests: callers already catch it,
        # and it is a mismatch between group_level and the frame's columns
        raise ValueError(  # noqa: TRY004
            "group_level was specified but df.columns is not a MultiIndex."
        )
    if isinstance(group_level, str):
        lv = list(df.columns.names).index(group_level)
    else:
        lv = group_level
    groups = np.array([t[lv] for t in df.columns])
    return lv, groups

# Scale factors that put an absolute-deviation measure on the same footing as a
# standard deviation for normally distributed data.
_MAD_SCALE = 0.6745          # Phi^-1(0.75), for the median absolute deviation
_MEANAD_SCALE = 1.253314     # sqrt(pi / 2), for the mean absolute deviation


def _robust_z(values):
    """Modified z-score of each value against its peers, and the peers' median.

    Uses the median and the median absolute deviation (MAD) rather than the mean
    and standard deviation, following Iglewicz & Hoaglin (1993). A single extreme
    value inflates the standard deviation it is measured against, which caps the
    classic z-score at (n - 1) / sqrt(n): below 2.5 for any n <= 8. The MAD is
    not inflated that way, so an outlier registers even in a group of three.

    When more than half the values are identical the MAD is zero. The mean
    absolute deviation is then used instead, a common fallback. If every value
    is identical there is nothing to detect, and all scores are zero.
    """
    median = float(np.median(values))
    deviation = values - median
    mad = float(np.median(np.abs(deviation)))
    if mad > 0:
        return _MAD_SCALE * deviation / mad, median
    mean_ad = float(np.mean(np.abs(deviation)))
    if mean_ad > 0:
        return deviation / (_MEANAD_SCALE * mean_ad), median
    return np.zeros_like(values), median


def _compute_sample_outliers(
    df, sample_missing_rate, groups, *, z_threshold=3.5, min_delta=0.10, min_samples=3
):
    """Flag samples whose missingness is unusually high for their group.

    A sample is flagged when both of these hold, within its group (or across all
    samples when no groups are given):

    - its robust z-score (see ``_robust_z``) exceeds ``z_threshold``, and
    - its missing rate is more than ``min_delta`` above the group median.

    Either condition alone gives false alarms. The z-score alone flags a
    trivially worse sample in a group that happens to agree closely; the gap
    alone flags ordinary variation in a noisy group. Only samples worse than
    their peers are flagged: unusually low missingness is not a quality problem.

    Groups with fewer than ``min_samples`` samples cannot estimate spread. Their
    samples get ``z_score`` NaN and ``evaluable`` False and are never flagged,
    so a small group reports "not evaluable" rather than "no outliers".
    """
    miss = sample_missing_rate.values.astype(float)
    n = len(miss)
    z = np.full(n, np.nan)
    group_median = np.full(n, np.nan)
    evaluable = np.zeros(n, dtype=bool)

    if groups is not None:
        group_labels = list(groups)
        blocks = [groups == g for g in np.unique(groups)]
    else:
        group_labels = [None] * n
        blocks = [np.ones(n, dtype=bool)]

    for mask in blocks:
        if mask.sum() < min_samples:
            continue
        scores, median = _robust_z(miss[mask])
        z[mask] = scores
        group_median[mask] = median
        evaluable[mask] = True

    excess = miss - group_median
    with np.errstate(invalid="ignore"):
        flagged = evaluable & (z > z_threshold) & (excess > min_delta)

    return pd.DataFrame(
        {
            "sample": [str(c) for c in df.columns],
            "group": group_labels,
            "missing_rate": miss,
            "z_score": z,
            "evaluable": evaluable,
            "flagged": flagged,
        }
    )


def _classify_mechanism(df: pd.DataFrame, *, min_present: int = 3, alpha: float = 0.05) -> pd.DataFrame:
    """Per-feature MNAR / MAR classification via Mann-Whitney U.

    Per-sample mean abundance is computed once. For each feature, compare the
    sample-mean abundance distribution of (samples where feature is detected)
    vs (samples where feature is missing). One-sided test for present_means
    > absent_means: significant => MNAR.

    A feature is INSUFFICIENT, not MAR, when the test cannot decide. That covers
    fewer than ``min_present`` samples on either side, and designs where even the
    most extreme outcome cannot reach ``alpha``. With every detected sample
    outranking every missing one, the one-sided exact p-value is 1 / C(n, k) for
    n samples of which k are missing: 1/20 = 0.05 for three against three, which
    fails p < 0.05. Calling that MAR would state a conclusion the data cannot
    support.

    The same check stops a normal approximation claiming what the exact test
    cannot. With a tied sample mean scipy switches from the exact test to an
    approximation, which reports p = 0.038 for three against three.

    Samples with no detections at all have no mean abundance to rank, and one
    of them would put a NaN into every feature's test. They are left out of the
    test, with a warning saying how many. ``missing_rate`` still counts every
    sample.

    Returns DataFrame: feature, mechanism, missing_rate, mean_abundance, p_value.
    """
    from scipy import stats

    sample_mean = df.mean(axis=0, skipna=True).values
    testable = ~np.isnan(sample_mean)
    n_empty = int((~testable).sum())
    if n_empty:
        warnings.warn(
            f"{n_empty} sample(s) have no detected values and were left out of "
            "the missingness-mechanism test.",
            UserWarning,
            stacklevel=_stacklevel_outside_package(),
        )
    rows = []
    for feature, vals in df.iterrows():
        detected = vals.notna().values
        missing_rate = 1.0 - (int(detected.sum()) / len(vals))
        mean_abundance = float(np.nanmean(vals)) if detected.any() else np.nan
        present_mask = detected[testable]
        n_present = int(present_mask.sum())
        n_total = len(present_mask)
        n_absent = n_total - n_present
        if n_present < min_present or n_absent < min_present:
            rows.append((feature, "INSUFFICIENT", missing_rate, mean_abundance, np.nan))
            continue
        if 1 / comb(n_total, n_absent) >= alpha:
            # The most extreme possible outcome still cannot reach alpha.
            rows.append((feature, "INSUFFICIENT", missing_rate, mean_abundance, np.nan))
            continue
        present_means = sample_mean[testable][present_mask]
        absent_means = sample_mean[testable][~present_mask]
        try:
            _, p = stats.mannwhitneyu(
                present_means, absent_means, alternative="greater"
            )
        except ValueError:
            p = np.nan
        if np.isnan(p):
            mech = "INSUFFICIENT"
        elif p < alpha:
            mech = "MNAR"
        else:
            mech = "MAR"
        rows.append((feature, mech, missing_rate, mean_abundance, float(p)))
    return pd.DataFrame(
        rows, columns=["feature", "mechanism", "missing_rate", "mean_abundance", "p_value"]
    )

def _top_codropouts(df: pd.DataFrame, *, top_n: int = 20) -> pd.DataFrame:
    """Top co-missing feature pairs by fraction-of-samples-co-missing."""
    # int64, not int8: the matrix product below counts samples, and int8 wraps
    # past 127 (130 of 150 co-missing came out as -0.84)
    M = df.isna().astype(np.int64).values
    has_missing = M.sum(axis=1) > 0
    if has_missing.sum() < 2:
        return pd.DataFrame(columns=["feature_a", "feature_b", "comissingness"])
    Mf = M[has_missing]
    names = df.index[has_missing].tolist()
    n_samples = M.shape[1]
    co = (Mf @ Mf.T) / n_samples
    n = co.shape[0]
    iu = np.triu_indices(n, k=1)
    co_vals = co[iu]
    if len(co_vals) == 0:
        return pd.DataFrame(columns=["feature_a", "feature_b", "comissingness"])
    order = np.argsort(co_vals)[::-1][:top_n]
    rows = [(names[iu[0][i]], names[iu[1][i]], float(co_vals[i])) for i in order]
    return pd.DataFrame(rows, columns=["feature_a", "feature_b", "comissingness"])

def _bh_qvalues(p_values) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), in the input order.

    ``p * m / rank`` alone is not monotone in ``p``, so a smaller p-value can get
    a larger q-value than the one above it. Taking the running minimum from the
    largest rank down fixes that, and it is what makes ``q < alpha`` the same
    set as the Benjamini-Hochberg step-up rejections. Tied p-values share one
    q-value.
    """
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="stable")
    scaled = p[order] * m / np.arange(1, m + 1)
    q_sorted = np.minimum.accumulate(scaled[::-1])[::-1]
    q = np.empty(m, dtype=float)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def _batch_missing_test(df, groups, group_a, group_b, *, alpha=0.05) -> pd.DataFrame:
    """Per-feature Fisher's exact test of missingness between two groups.

    ``q_value`` is the Benjamini-Hochberg adjustment (see ``_bh_qvalues``) over the
    features that were tested, and ``significant`` is ``q_value < alpha``.
    """
    from scipy import stats

    mask_a = groups == group_a
    mask_b = groups == group_b
    n_a = int(mask_a.sum())
    n_b = int(mask_b.sum())
    cols = ["feature", "log2_OR", "p_value", "q_value", "significant", "enriched_in"]
    if n_a < 2 or n_b < 2:
        return pd.DataFrame(columns=cols)
    M = df.isna().values
    rows = []
    for i, feature in enumerate(df.index):
        miss_a = int(M[i, mask_a].sum())
        miss_b = int(M[i, mask_b].sum())
        pres_a = n_a - miss_a
        pres_b = n_b - miss_b
        if (miss_a + miss_b) < 2:
            continue
        try:
            res = stats.fisher_exact([[miss_a, pres_a], [miss_b, pres_b]])
            p = res.pvalue if hasattr(res, "pvalue") else res[1]
        except ValueError:
            continue
        a, b, c, d = miss_a + 0.5, pres_a + 0.5, miss_b + 0.5, pres_b + 0.5
        log2_OR = float(np.log2((a / b) / (c / d)))
        rows.append((feature, log2_OR, float(p)))
    if not rows:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows, columns=["feature", "log2_OR", "p_value"])
    out["q_value"] = _bh_qvalues(out["p_value"].to_numpy())
    out["significant"] = out["q_value"] < alpha
    out["enriched_in"] = np.where(out["log2_OR"] > 0, str(group_a), str(group_b))
    return out[cols]

def _runorder_trend(sample_missing_rate, run_order):
    from scipy import stats

    x = np.asarray(run_order, dtype=float)
    y = sample_missing_rate.values.astype(float)
    if len(x) < 3 or np.std(x) == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    if np.std(y) == 0:
        # every sample equally complete: no trend, and the correlation is
        # undefined (scipy warns and returns NaN)
        r, p = 0.0, 1.0
    else:
        try:
            r, p = stats.pearsonr(x, y)
        except ValueError:
            r, p = 0.0, 1.0
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r": float(r),
        "p": float(p),
    }

def _comissing_matrix(df: pd.DataFrame, *, top_n: int = 50) -> pd.DataFrame:
    """Full pairwise co-missingness matrix for the top_n most-missing features.

    Cell (i, j) = fraction of samples where both features i and j are missing.
    Diagonal = per-feature missingness rate.
    """
    # int64, not int8: see _top_codropouts
    M = df.isna().astype(np.int64).values
    if M.shape[0] == 0 or M.shape[1] == 0:
        return pd.DataFrame()
    miss_per_feature = M.sum(axis=1)
    if M.shape[0] > top_n:
        top_idx = np.argsort(miss_per_feature)[::-1][:top_n]
    else:
        top_idx = np.arange(M.shape[0])
    Mf = M[top_idx]
    names = df.index[top_idx].tolist()
    n_samples = M.shape[1]
    co = (Mf @ Mf.T) / n_samples
    return pd.DataFrame(co, index=names, columns=names)


def _upset_set_names(df: pd.DataFrame) -> list[str]:
    """Sample-axis set names for UpSet membership.

    Uses the innermost MultiIndex level, which is the sample identifier by
    convention. Falls back to the full tuple when innermost labels are not
    unique, because UpSet set names have to be distinct.
    """
    if isinstance(df.columns, pd.MultiIndex):
        inner = [str(t[-1]) for t in df.columns]
        if len(set(inner)) == len(inner):
            return inner
        return [str(tuple(t)) for t in df.columns]
    return [str(c) for c in df.columns]


def _upset_intersections(
    df: pd.DataFrame,
    *,
    by="sample",
    group_min_frac: float = 0.5,
    min_size: int = 1,
    max_intersections: int = 50,
    with_members: bool = False,
):
    """Per-feature co-missingness intersections for missing_upset().

    Every feature with at least one missing value belongs to exactly one
    intersection: the set of samples (or groups) it is missing in. That makes one
    row per feature both complete and non-redundant. Fully detected features carry
    no intersection information and are excluded.

    Parameters
    ----------
    df : DataFrame
        features (rows) x samples (columns). NaN = missing.
    by : str or int
        ``"sample"`` for one set per sample, otherwise a MultiIndex level name or
        index for one set per group.
    group_min_frac : float
        Group mode only. A feature counts as missing in a group when it is missing
        in at least this fraction of the group's samples.
    min_size : int
        Intersections with fewer features than this are not plotted.
    max_intersections : int
        Only the largest this many intersections are plotted.
    with_members : bool
        Also return ``{rank: member tuple}``. The plot needs the set names as a
        tuple; splitting ``members`` on "|" breaks names that contain "|".

    Returns
    -------
    DataFrame
        Columns [feature, members, n_features, rank, plotted]. ``members`` is the
        pipe-joined set names (ambiguous if a set name itself contains "|"; use
        ``with_members=True`` for the tuples), ``n_features`` the intersection size, ``rank`` its
        rank by size (1 = largest), and ``plotted`` whether it survives min_size
        and max_intersections. Rows outside the cap are still returned, so nothing
        is silently truncated.
    """
    cols = ["feature", "members", "n_features", "rank", "plotted"]
    nulls = df.isna()
    if nulls.empty:
        empty = pd.DataFrame(columns=cols)
        return (empty, {}) if with_members else empty

    if isinstance(by, str) and by == "sample":
        set_names = _upset_set_names(df)
        member_masks = [(name, nulls.iloc[:, j].values) for j, name in enumerate(set_names)]
    else:
        _, groups = _resolve_group_labels(df, by)
        member_masks = []
        for g in pd.unique(groups):
            in_group = groups == g
            frac = nulls.loc[:, in_group].mean(axis=1).values
            member_masks.append((str(g), frac >= group_min_frac))

    memberships: list[list[str]] = [[] for _ in range(len(df))]
    for name, mask in member_masks:
        for i in np.nonzero(np.asarray(mask))[0]:
            memberships[i].append(name)

    rows = [
        (str(feature), tuple(members))
        for feature, members in zip(df.index, memberships)
        if members
    ]
    if not rows:
        empty = pd.DataFrame(columns=cols)
        return (empty, {}) if with_members else empty

    sizes: dict[tuple, int] = {}
    for _, members in rows:
        sizes[members] = sizes.get(members, 0) + 1

    # Deterministic ordering: size descending, then fewer members, then name.
    ordered = sorted(sizes.items(), key=lambda kv: (-kv[1], len(kv[0]), "|".join(kv[0])))
    ranks = {members: i + 1 for i, (members, _) in enumerate(ordered)}

    out = pd.DataFrame(
        [
            {
                "feature": feature,
                "members": "|".join(members),
                "n_features": sizes[members],
                "rank": ranks[members],
                "plotted": bool(
                    sizes[members] >= min_size and ranks[members] <= max_intersections
                ),
            }
            for feature, members in rows
        ],
        columns=cols,
    )
    out = out.sort_values(["rank", "feature"], ignore_index=True)
    if with_members:
        return out, {rank: members for members, rank in ranks.items()}
    return out
