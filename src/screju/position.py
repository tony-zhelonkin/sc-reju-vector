"""Scalar positions on an axis between two reference arms."""

from functools import lru_cache
from itertools import chain, combinations, repeat
from math import fsum, gcd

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


CORRECTED_POSITION_REASONS = ("unmeasured", "weak_axis", "not_distinguishable", "off_axis")
CORRECTED_POSITION_STATES = ("drawn", "blank")


def _position_units(values, n_features=None, *, minimum=2):
    values = np.asarray(values, dtype=float)
    if (
        values.ndim != 2
        or not values.shape[1]
        or (n_features is not None and values.shape[1] != n_features)
        or len(values) < minimum
        or not np.isfinite(values).all()
    ):
        raise ValueError("expected finite unit-by-feature arrays with aligned features and sufficient units")
    return values


def _mean_variance(values):
    return values.var(axis=0, ddof=1) / len(values)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def corrected_position(origin, target, treated):
    """Return the corrected estimate and additive pieces for aligned unit-by-feature matrices.

    Pass origin=None for within-unit differences against a fixed zero.
    Each measured group needs two or more units. A nonpositive D leaves r undefined.
    """
    target = _position_units(target)
    treated = _position_units(treated, target.shape[1])
    if origin is not None:
        origin = _position_units(origin, target.shape[1])
    reference = _position_reference(origin, target)
    return _position_on_reference(reference, treated)


def _position_reference(origin, target):
    if origin is None:
        mean_origin = v_origin = np.zeros(target.shape[1])
    else:
        mean_origin, v_origin = origin.mean(axis=0), _mean_variance(origin)
    d = target.mean(axis=0) - mean_origin
    v_target = _mean_variance(target)
    den = d**2 - v_target - v_origin
    return dict(
        mean_origin=mean_origin, d=d, v_origin=v_origin, v_target=v_target,
        denominator_by_feature=den, D=den.sum(), V=(v_target + v_origin).sum(),
    )


def _position_on_reference(reference, treated):
    mean_origin = reference["mean_origin"]
    d, D, v_origin = (reference[key] for key in ("d", "D", "v_origin"))
    x = treated.mean(axis=0) - mean_origin
    v_treated = _mean_variance(treated)
    raw_num = x * d
    num = raw_num - v_origin
    N = num.sum()
    result = {key: value for key, value in reference.items() if key != "mean_origin"}
    return result | dict(
        r=_ratio(N, D), N=N, uncorrected_r=_ratio(raw_num.sum(), (d**2).sum()),
        x=x, v_treated=v_treated, numerator_by_feature=num,
        distance_ratio=_ratio((x**2 - v_treated - v_origin).sum(), D),
    )


@lru_cache(maxsize=8)
def _exchange_masks(n):
    masks = []
    for split in combinations(range(2 * n), n):
        mask = np.zeros(2 * n, dtype=bool)
        mask[list(split)] = True
        masks.append(mask)
    return np.stack(masks)


def _pooled_axis(pooled, origin):
    if origin is None:
        return np.array([fsum(column) for column in pooled.T])

    # Cross-multiply the means inside one accurate sum per feature.
    divisor = gcd(len(pooled), len(origin))
    pooled_weight = len(origin) // divisor
    origin_weight = len(pooled) // divisor
    return np.array([
        fsum(chain.from_iterable(chain(repeat(p, pooled_weight), repeat(y, origin_weight))))
        for p, y in zip(pooled.T, (-origin).T)
    ])


def exchange_rank(origin, target, treated):
    """Return (rank, number of splits) for same-size target and treated groups.

    The upper rank counts all scores at least as extreme as the observed score.
    Tie tolerance is 1e-12 of the largest split score. Complementary assignments
    are counted separately. Pass origin=None when the origin is fixed at zero.
    """
    target = _position_units(target, minimum=1)
    treated = _position_units(treated, target.shape[1], minimum=1)
    if len(target) != len(treated):
        raise ValueError("balanced exchange requires equally sized target and treated groups")
    pooled = np.concatenate((target, treated))
    scale = np.abs(pooled).max()
    if origin is not None:
        origin = _position_units(origin, target.shape[1], minimum=1)
        scale = max(scale, np.abs(origin).max())
    masks = _exchange_masks(len(target))
    if scale == 0:
        return len(masks), len(masks)
    exponent = int(np.frexp(scale)[1])
    pooled = np.ldexp(pooled, -exponent)
    if origin is not None:
        origin = np.ldexp(origin, -exponent)
    axis = _pooled_axis(pooled, origin)
    axis_scale = np.abs(axis).max()
    if axis_scale == 0:
        return len(masks), len(masks)
    axis = np.ldexp(axis, -int(np.frexp(axis_scale)[1]))
    scores = (pooled - pooled[0]) @ axis
    differences = np.abs((masks * scores).sum(axis=1) - (~masks * scores).sum(axis=1)) / len(target)
    largest = differences.max()
    if largest == 0:
        return len(masks), len(masks)
    return int(np.count_nonzero(differences >= differences[0] - largest * 1e-12)), len(masks)


def _mouse_range(groups):
    positions = []
    for arm, values in enumerate(groups):
        if values is None or len(values) <= 2:
            continue
        for i in range(len(values)):
            reduced = list(groups)
            reduced[arm] = np.delete(values, i, axis=0)
            positions.append(corrected_position(*reduced)["r"])
    finite = np.asarray(positions)[np.isfinite(positions)]
    return (float(finite.min()), float(finite.max())) if finite.size else (np.nan, np.nan)


def _reference_shares(d, policy):
    squared = d**2
    total = squared.sum()
    if total == 0:
        return np.full_like(squared, np.nan), (), dict(top_share=np.nan, top_two_share=np.nan)
    shares = squared / total
    top = np.argsort(-shares, kind="stable")[:2]
    largest, pair = shares[top[0]], shares[top].sum()
    drivers = ()
    if len(d) > 1:
        if largest >= policy.driver_share:
            drivers = tuple(top[:1])
        elif pair >= policy.driver_share:
            drivers = tuple(top)
    return shares, drivers, dict(top_share=largest, top_two_share=pair)


def _sum_except_each(values):
    """Sum both sides of each omitted feature independently."""
    retained = np.zeros_like(values)
    retained[1:] = np.cumsum(values[:-1])
    retained[:-1] += np.cumsum(values[:0:-1])[::-1]
    return retained


def _response_diagnostics(point, features, names, row):
    if len(features) == 1 or not np.isfinite(point["r"]):
        return
    denominator = _sum_except_each(point["denominator_by_feature"])
    numerator = _sum_except_each(point["numerator_by_feature"])
    deleted = np.full(len(features), np.nan)
    np.divide(numerator, denominator, out=deleted, where=denominator > 0)
    shifts = np.abs(deleted - point["r"])
    if np.isfinite(shifts).any():
        i = int(np.nanargmax(shifts))
        row.update(response_driver=features[i], response_driver_name=names[i], response_shift=shifts[i])


def _blank_position(policy):
    return dict(
        n_features=0, n_origin=0, n_target=0, n_treated=0,
        r=np.nan, r_estimate=np.nan, band=None, state="blank", reason="unmeasured",
        D=np.nan, V=np.nan, uncorrected_r=np.nan, distance_ratio=np.nan, exchange_rank=None,
        n_splits=0, loo_min=np.nan, loo_max=np.nan, top_share=np.nan, top_two_share=np.nan,
        flag="", flag_case="", driver_ids="", driver_names="", driver_shares="",
        driver_direction="", driver_rule=policy.name, response_driver=None,
        response_driver_name=None, response_shift=np.nan,
    )


def _reference_decision(origin, target, policy):
    counts = [len(g) for g in (origin, target) if g is not None]
    min_refs = min(counts)
    reference, shares, drivers, diagnostics = None, None, (), {}
    if min_refs >= 2:
        reference = _position_reference(origin, target)
        shares, drivers, diagnostics = _reference_shares(reference["d"], policy)
        diagnostics.update(D=reference["D"], V=reference["V"])
    if min_refs < policy.min_units:
        reason = "unmeasured"
    elif not policy.real_axis(reference["D"], reference["V"]):
        reason = "weak_axis"
    else:
        reason = None
    return reference, shares, drivers, diagnostics, reason


def _cell_decision(groups, features, names, policy, axis):
    origin, target, treated = groups
    reference, shares, drivers, diagnostics, reference_reason = axis
    row = _blank_position(policy) | diagnostics
    row.update(
        n_features=len(features), n_origin=len(origin) if origin is not None else 0,
        n_target=len(target), n_treated=len(treated),
    )
    if reference is not None and len(treated) >= 2:
        point = _position_on_reference(reference, treated)
        row.update(r_estimate=point["r"], uncorrected_r=point["uncorrected_r"], distance_ratio=point["distance_ratio"])
        _response_diagnostics(point, features, names, row)
    if len(treated) < policy.min_units or reference_reason == "unmeasured":
        return row
    if reference_reason == "weak_axis" or not np.isfinite(point["r"]):
        return row | dict(reason="weak_axis")
    if len(target) == len(treated) == policy.exchange_units:
        row["exchange_rank"], row["n_splits"] = exchange_rank(*groups)
    row["loo_min"], row["loo_max"] = _mouse_range(groups)
    r = point["r"]
    band = POSITION_BANDS.assign(r).item()
    away = band != "b3"
    if away and (row["exchange_rank"] is None or row["exchange_rank"] > policy.max_exchange_rank):
        return row | dict(reason="not_distinguishable")
    if toward_origin(r) and len(features) > 1 and point["distance_ratio"] >= policy.max_distance_ratio:
        return row | dict(reason="off_axis")
    response = away and row["response_shift"] > policy.response_shift
    if drivers:
        row.update(
            driver_ids=";".join(str(features[i]) for i in drivers),
            driver_names=";".join(str(names[i]) for i in drivers),
            driver_shares=";".join(str(shares[i]) for i in drivers),
            driver_direction=";".join("higher" if point["d"][i] > 0 else "lower" for i in drivers),
        )
    flags = [flag for applies, flag in ((drivers, "few_genes"), (response, "one_gene_response")) if applies]
    case = "both" if len(flags) == 2 else ("reference" if drivers else "response" if response else "")
    return row | dict(r=r, band=band, state="drawn", reason=None, flag=";".join(flags), flag_case=case)


def _summarize_position_row(cells, reference_reason):
    shown = [cell for cell in cells if cell["state"] == "drawn"]
    flagged = [cell for cell in shown if cell["flag"]]
    state = "shown" if shown else reference_reason or "no_drawn_tile"
    cases = {
        case for cell in flagged for case in (
            ("reference", "response") if cell["flag_case"] == "both" else (cell["flag_case"],)
        )
    }
    return dict(
        row_state=state,
        row_flag=bool(flagged),
        row_flag_cases=";".join(case for case in ("reference", "response") if case in cases),
        row_flag_arms=";".join(str(cell["arm"]) for cell in flagged),
        row_driver_n=max((len(cell["driver_ids"].split(";")) for cell in flagged if cell["driver_ids"]), default=0),
    )


def corrected_positions(frame, *, origin, target, arms, feature_sets, policy, keys=("group",),
                        unit="unit", feature_names=None):
    """Return a position record per feature set, group and requested arm.

    The wide frame contains one row per unit and group, with an arm column and
    aligned feature columns. Consumers apply their cell floor before calling.
    A non-finite coordinate excludes that unit for the whole set. Pass
    origin=None when the feature columns already hold within-unit differences.
    """
    import pandas as pd

    keys, arms = tuple(keys), tuple(arms)
    labels = (target, *arms) if origin is None else (origin, target, *arms)
    if not arms or len(set(labels)) != len(labels) or None in labels:
        raise ValueError("provide distinct references and comparison arms")
    if not frame.columns.is_unique or len(set((*keys, unit, "arm"))) != len(keys) + 2:
        raise ValueError("group, arm and unit columns must be distinct")
    output = ["feature_set", "arm", *_blank_position(policy), *_summarize_position_row((), None)]
    if set(keys).intersection(output):
        raise ValueError("group columns must be distinct from output columns")
    feature_sets = {name: tuple(features) for name, features in feature_sets.items()}
    metadata = {*keys, "arm", unit}
    if any(not f or len(set(f)) != len(f) or metadata.intersection(f) for f in feature_sets.values()):
        raise ValueError("each set requires distinct feature columns separate from metadata")
    features_used = dict.fromkeys(f for features in feature_sets.values() for f in features)
    frame = frame[[*keys, unit, "arm", *features_used]]
    relevant = frame.loc[frame["arm"].isin(labels)]
    if relevant[[*keys, unit]].isna().any().any() or relevant.duplicated([*keys, unit]).any():
        raise ValueError("units must have unique, complete identities within each group")
    names = {} if feature_names is None else feature_names
    records = []
    grouped = frame.groupby(list(keys), dropna=False, sort=False, observed=True) if keys else [((), frame)]
    for group, subset in grouped:
        group = dict(zip(keys, group))
        for name, features in feature_sets.items():
            values = subset[list(features)].to_numpy(dtype=float, na_value=np.nan)
            finite = np.isfinite(values).all(axis=1)
            arrays = {label: values[finite & subset["arm"].eq(label).fillna(False).to_numpy(dtype=bool)] for label in labels}
            axis = _reference_decision(arrays.get(origin), arrays[target], policy)
            display = tuple(names.get(f, f) for f in features)
            cells = [
                group | dict(feature_set=name, arm=arm) |
                _cell_decision((arrays.get(origin), arrays[target], arrays[arm]), features, display, policy, axis)
                for arm in arms
            ]
            summary = _summarize_position_row(cells, axis[-1])
            records.extend(cell | summary for cell in cells)
    return pd.DataFrame.from_records(records, columns=[*keys, *output])
