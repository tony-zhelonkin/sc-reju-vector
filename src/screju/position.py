"""Scalar positions on an axis between two reference arms."""

import numpy as np

from .axis import Axis, project
from .bands import Bands
from .intervals import fieller_interval, percentile_interval

POSITION_EDGES = (-0.25, 0.25, 0.75, 1.25)
POSITION_BANDS = Bands(POSITION_EDGES, ("b0", "b1", "b2", "b3", "b4"))
POSITION_REASONS = (
    "unmeasured",
    "no_axis_effect",
    "below_floor",
    "axis_interval_includes_zero",
    "not_estimable_zero_reads",
)


def toward_origin(r):
    """Test whether each position is strictly below 0.75."""
    return np.asarray(r) < POSITION_EDGES[2]


def _interval_side(lo, hi):
    finite = np.isfinite(lo) & np.isfinite(hi)
    return np.select(
        [~finite, lo > 0, hi < 0],
        ["unavailable", "positive", "negative"],
        default="includes zero",
    )


def interval_side_from_draws(draws, level=0.95):
    """Classify percentile intervals of anchor-difference draws along axis 0."""
    lo, hi, _ = percentile_interval(draws, level)
    return _interval_side(lo, hi)


def _rows(frame, keys, origin, target, arms):
    import pandas as pd

    arms = tuple(arms)
    if len(set((origin, target, *arms))) != len(arms) + 2:
        raise ValueError("origin, target and arms must be distinct")
    return (
        frame[list(keys)].drop_duplicates().merge(pd.DataFrame({"arm": arms}), how="cross"),
        frame.loc[frame["arm"].isin((origin, target, *arms))],
    )


def _align(rows, summary, keys, origin, target, names):
    from pandas import MultiIndex

    return [
        summary.reindex(MultiIndex.from_frame(rows[list(keys)].assign(arm=arm)))[names]
        .to_numpy(dtype=float, na_value=np.nan).T
        for arm in (origin, target, rows["arm"])
    ]


def _floor(value):
    floor = np.asarray(value, dtype=float)
    if np.any(~np.isfinite(floor) | (floor < 0)):
        raise ValueError("floor must be finite and nonnegative")
    return floor


def pooled_position(frame, *, origin, target, arms, floor, keys=("feature", "group")):
    """Read one scalar value per slice and arm from a long pandas DataFrame.

    Input columns are `keys`, `arm`, and `value`. Supply a nonnegative scalar
    floor or name a floor column on the input rows for the requested arms.
    A zero floor admits every nonzero anchor difference.

    Returns the key columns and `arm` for each requested arm in every slice,
    plus `r` (origin = 0, target = 1), `band` (b0 through b4), and `reason`
    (None, unmeasured, no_axis_effect, or below_floor). Below-floor rows
    retain their ratio and band. Missing arm values give unmeasured rows.
    """
    from pandas import MultiIndex

    rows, selected = _rows(frame, keys, origin, target, arms)
    summary = selected.set_index([*keys, "arm"], verify_integrity=True)
    (a,), (b,), (t,) = _align(rows, summary, keys, origin, target, ["value"])
    if isinstance(floor, str):
        row_index = MultiIndex.from_frame(rows[[*keys, "arm"]])
        _floor(summary.loc[row_index.intersection(summary.index), floor])
        floors = summary[floor].reindex(row_index)
        floor = floors.to_numpy(dtype=float, na_value=np.nan)
    else:
        floor = _floor(floor)
        if floor.ndim != 0:
            raise ValueError("floor must be a scalar or a column name")
    projection = project(t, Axis.between(a, b))
    reason = np.select(
        [projection.flags["unmeasured"], projection.flags["degenerate_axis"], projection.axis_norm < floor],
        ["unmeasured", "no_axis_effect", "below_floor"],
        default=None,
    )
    return rows.assign(r=projection.r, band=POSITION_BANDS.assign(projection.r), reason=reason)


def _arm_means(grouped, values, counts):
    """Match the reduction order of a separate mean for each arm."""
    order = np.argsort(grouped.ngroup().to_numpy(), kind="stable")
    starts = np.cumsum(counts) - counts
    means = np.empty(len(counts))
    for size in np.unique(counts):
        same_size = counts == size
        indices = starts[same_size, None] + np.arange(size)
        means[same_size] = values[order[indices]].mean(axis=1)
    return means


def _unit_summary(frame, keys, unit, evaluable, reads):
    selected = frame
    if evaluable is not None:
        selected = selected.loc[selected[evaluable].eq(True).fillna(False)]
    by = [*keys, "arm"]
    if unit is not None and (selected[unit].isna().any() or selected.duplicated([*by, unit]).any()):
        raise ValueError("each slice and arm must have unique, nonmissing unit ids")
    values = selected["value"].to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(values)
    values = values[finite]
    selected = selected.loc[finite].assign(value=values)
    stats = dict(n=("value", "size"), median=("value", "median"), var=("value", "var"))
    if reads is not None:
        counts = selected[reads].to_numpy(dtype=float, na_value=np.nan)
        if np.any(~np.isfinite(counts) | (counts < 0)):
            raise ValueError("reads must be finite and nonnegative for each included unit")
        stats["max_reads"] = (reads, "max")
    grouped = selected.groupby(by, sort=False, observed=True, dropna=False)
    summary = grouped.agg(**stats)
    summary["mean"] = _arm_means(grouped, values, summary["n"].to_numpy())
    return summary


def _anchor_side(rows, keys, supplied, den, var_a, var_b, n_a, n_b, level):
    if supplied is not None:
        side = rows[list(keys)].merge(supplied[[*keys, "side"]], how="left", on=list(keys), validate="many_to_one")
        side = side["side"].fillna("unavailable")
        if not side.isin(("negative", "positive", "includes zero", "unavailable")).all():
            raise ValueError("invalid anchor interval side")
        return side.to_numpy()

    from scipy.stats import t

    var_den = var_a + var_b
    with np.errstate(divide="ignore", invalid="ignore"):
        df = var_den ** 2 / (var_a ** 2 / (n_a - 1) + var_b ** 2 / (n_b - 1))
    width = t.ppf((1 + level) / 2, df) * np.sqrt(var_den)
    width[var_den == 0] = 0
    return _interval_side(den - width, den + width)


def per_unit_position(
    frame, *, origin, target, arms, gate="interval", floor=0, anchor_side=None,
    zero_effect="mean", level=0.95, keys=("feature", "group"), unit=None, evaluable=None, reads=None,
    min_units=3,
):
    """Read a scalar position on arm means with an independent-arm Fieller set.

    Input columns are `keys`, `arm`, and `value`, with one row per unit.
    Optionally name a unit id column to check uniqueness and an evaluable
    column to select eligible units. Each arm needs `min_units` finite values
    (default three, at least two).
    Set `reads` to a raw count column to enable zero-read handling.

    With gate="interval", compute a Welch t interval for target minus origin,
    or supply an `anchor_side` DataFrame keyed by `keys` with a `side` column
    of positive, negative, includes zero, or unavailable. With gate="floor",
    compare the absolute mean difference with the nonnegative scalar floor.
    Use zero_effect="median" to also suppress positions when the anchor medians
    tie. The ratio and interval always use means. A floor of zero with the
    median option reproduces the median gate on nondegenerate mean axes.

    Returns the key columns and `arm` for each requested arm in every slice,
    plus `r`, `band`, `lo`, `hi`, `shape`, `reason`, and `one_arm_zero`.
    The reason is None or one of `POSITION_REASONS`.
    The Fieller shape is bounded (between roots), exclusive (outside roots),
    or unbounded (NaN bounds). The critical value uses total units minus three
    degrees of freedom and the covariance uses the shared origin mean.
    Floor and zero-crossing gates retain estimates. Unmeasured inputs, tied
    anchors, and two zero-read compared arms suppress them. The compared
    arms for the read flag are the target and the requested arm.
    """
    from scipy.stats import t

    if gate not in ("interval", "floor"):
        raise ValueError("gate must be 'interval' or 'floor'")
    if zero_effect not in ("mean", "median"):
        raise ValueError("zero_effect must be 'mean' or 'median'")
    if not 0 < level < 1:
        raise ValueError("level must be strictly between zero and one")
    if int(min_units) != min_units or min_units < 2:
        raise ValueError("min_units must be an integer of at least two")
    rows, selected = _rows(frame, keys, origin, target, arms)
    summary = _unit_summary(selected, keys, unit, evaluable, reads)
    names = ["n", "mean", "median", "var"]
    if reads is not None:
        names.append("max_reads")
    a, b, c = _align(rows, summary, keys, origin, target, names)
    n_a, mean_a, median_a, var_a = a[:4]
    n_b, mean_b, median_b, var_b = b[:4]
    n_c, mean_c, _, var_c = c[:4]
    axis = Axis.between(mean_a, mean_b)
    projection = project(mean_c, axis)

    insufficient = ~((n_a >= min_units) & (n_b >= min_units) & (n_c >= min_units))
    unmeasured = projection.flags["unmeasured"]
    both_zero = np.zeros(len(rows), dtype=bool)
    one_zero = both_zero.copy()
    if reads is not None:
        zero_b, zero_c = b[4] == 0, c[4] == 0
        both_zero = zero_b & zero_c
        one_zero = (zero_b ^ zero_c) & ~insufficient
    tied = projection.flags["degenerate_axis"]
    if zero_effect == "median":
        tied = tied | (median_a == median_b)

    den = axis.direction
    cov, v_b, v_c = var_a / n_a, var_b / n_b, var_c / n_c
    if gate == "interval":
        side = _anchor_side(rows, keys, anchor_side, den, cov, v_b, n_a, n_b, level)
        unavailable_side = side == "unavailable"
        failed = side == "includes zero"
        failure_reason = "axis_interval_includes_zero"
    else:
        threshold = _floor(floor)
        if threshold.ndim != 0:
            raise ValueError("floor must be a scalar")
        unavailable_side = np.zeros(len(rows), dtype=bool)
        failed = projection.axis_norm < threshold
        failure_reason = "below_floor"

    reason = np.select(
        [insufficient, both_zero, unmeasured, tied, unavailable_side, failed],
        ["unmeasured", "not_estimable_zero_reads", "unmeasured", "no_axis_effect", "unmeasured", failure_reason],
        default=None,
    )
    keep = ~(insufficient | both_zero | unmeasured | tied | unavailable_side)
    r = np.where(keep, projection.r, np.nan)
    crit = t.ppf((1 + level) / 2, n_a + n_b + n_c - 3)
    lo, hi, shape = fieller_interval(mean_c[keep] - mean_a[keep], den[keep],
                                    (v_c + cov)[keep], (v_b + cov)[keep], cov[keep], crit[keep])
    result = rows.assign(r=r, band=POSITION_BANDS.assign(r), lo=np.nan, hi=np.nan, shape=None,
                         reason=reason, one_arm_zero=one_zero)
    result.loc[keep, ["lo", "hi"]] = np.column_stack((lo, hi))
    result.loc[keep, "shape"] = shape
    return result
