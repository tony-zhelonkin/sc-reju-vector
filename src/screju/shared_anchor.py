"""Corrected positions with two anchors measured on the same units."""

from fractions import Fraction

import numpy as np

from .policy import _position_flags
from .position import (
    POSITION_BANDS,
    _blank_position,
    _exchange_masks,
    _mean_variance,
    _pooled_axis,
    _position_units,
    _reference_shares,
    _sum_except_each,
    _summarize_position_row,
    toward_origin,
)


def _scale_exponent(*groups):
    largest = max(np.abs(group).max(initial=0) for group in groups)
    return int(np.frexp(largest)[1])


def _restore(values, exponent):
    with np.errstate(over="ignore", under="ignore"):
        return np.ldexp(values, exponent)


def _center(values, origin):
    """Center and scale each feature before computing its moments."""
    with np.errstate(over="ignore"):
        shifted = values - origin
    overflow = np.isinf(shifted).any(axis=0)
    if overflow.any():
        origins = np.broadcast_to(origin, values.shape)
        shifted[:, overflow] = np.ldexp(values[:, overflow], -1) - np.ldexp(origins[:, overflow], -1)
    exponent = np.frexp(np.abs(shifted).max(axis=0))[1]
    return _restore(shifted, -exponent), exponent + overflow


def _combine(*terms):
    """Align powers separately for each feature before adding terms."""
    inactive = np.iinfo(np.int32).min // 2
    powers = [
        np.where(values != 0, power + np.frexp(values)[1], inactive)
        for values, power in terms
    ]
    exponent = np.max(powers, axis=0)
    exponent = np.where(exponent == inactive, 0, exponent)
    return sum(_restore(values, power - exponent) for values, power in terms), exponent


def _pack(values, powers):
    """Put feature values on one scale for a vector operation."""
    active = values != 0
    if not active.any():
        return values, 0
    exponent = int(np.max(powers[active] + np.frexp(values[active])[1]))
    return _restore(values, powers - exponent), exponent


def _integer_sum_terms(values, powers):
    """Convert scaled binary64 values to exact integers in a shared binary unit."""
    ratios = [float(value).as_integer_ratio() for value in values]
    exponents = [int(power) - (den.bit_length() - 1) for power, (_, den) in zip(powers, ratios)]
    base = min(exponent for exponent, (num, _) in zip(exponents, ratios) if num)
    terms = [num << (exponent - base) if num else 0 for exponent, (num, _) in zip(exponents, ratios)]
    return terms, base


def _normalized_integer(value, base):
    bits = abs(value).bit_length()
    return value / (1 << bits), base + bits


def _scaled_sum(values, powers, *, omit_one=False):
    """Sum full or retained contributions, keeping a usable exponent after cancellation."""
    active = values != 0
    exponents = powers[active] + np.frexp(values[active])[1]
    if exponents.size and np.ptp(exponents) > 40:
        terms, base = _integer_sum_terms(values, powers)
        total = sum(terms)
        if omit_one:
            mantissas, exponents = zip(*(_normalized_integer(total - term, base) for term in terms))
            return np.asarray(mantissas), np.asarray(exponents)
        return _normalized_integer(total, base)
    packed, exponent = _pack(values, powers)
    if omit_one:
        return _sum_except_each(packed), exponent
    return packed.sum(), exponent


def _scaled_ratio(numerator, denominator, exponent):
    num, ne = np.frexp(numerator)
    den, de = np.frexp(denominator)
    quotient = np.full_like(num, np.nan)
    np.divide(num, den, out=quotient, where=denominator > 0)
    return _restore(quotient, exponent + ne - de)


def _covariance_of_means(centered_reference, values):
    centered_values = values - values.mean(axis=0)
    n = len(values)
    return (centered_reference * centered_values).sum(axis=0) / (n * (n - 1))


def _paired_reference(target, reference):
    origin = reference[0]
    anchor, exponent = _center(np.concatenate((target, reference)), origin)
    differences, difference_exponent = _center(target, reference)
    target, reference = np.split(anchor, 2)
    d = differences.mean(axis=0)
    v_difference = _mean_variance(differences)
    mean_reference = reference.mean(axis=0)
    centered_reference = reference - mean_reference
    covariance = _covariance_of_means(centered_reference, target)
    correction = _covariance_of_means(centered_reference, differences)
    axis_d, _ = _pack(d, difference_exponent)
    squared_exponents = 2 * difference_exponent
    den = d**2 - v_difference
    D, D_exponent = _scaled_sum(den, squared_exponents)
    V, V_exponent = _scaled_sum(v_difference, squared_exponents)
    norm, norm_exponent = _scaled_sum(d**2, squared_exponents)
    return dict(
        origin=origin, exponent=exponent, mean_origin=mean_reference,
        d=d, difference_exponent=difference_exponent, axis_d=axis_d,
        v_origin=_mean_variance(reference), v_target=_mean_variance(target),
        v_difference=v_difference, covariance_by_feature=covariance, correction=correction,
        denominator_by_feature=den, D=D, D_exponent=D_exponent, V=V, V_exponent=V_exponent,
        norm=norm, norm_exponent=norm_exponent,
    )


def _paired_point(reference, treated):
    d, D, ae, diff_e = (reference[key] for key in ("d", "D", "exponent", "difference_exponent"))
    treated, te = _center(treated, reference["origin"])
    x, xe = _combine((treated.mean(axis=0), te), (-reference["mean_origin"], ae))
    v_treated = _mean_variance(treated)
    raw_numerator = x * d
    raw_total, raw_e = _scaled_sum(raw_numerator, xe + diff_e)
    numerator, ne = _combine((raw_numerator, xe + diff_e), (reference["correction"], ae + diff_e))
    N, N_exponent = _scaled_sum(numerator, ne)
    distance = _combine((x**2, 2 * xe), (-v_treated, 2 * te))
    distance, de = _scaled_sum(*_combine(distance, (-reference["v_origin"], 2 * ae)))
    return dict(
        r=_scaled_ratio(N, D, N_exponent - reference["D_exponent"]),
        uncorrected_r=_scaled_ratio(raw_total, reference["norm"], raw_e - reference["norm_exponent"]),
        distance_ratio=_scaled_ratio(distance, D, de - reference["D_exponent"]),
        x=x, x_exponent=xe, v_treated=v_treated, treated_exponent=te,
        numerator_by_feature=numerator, numerator_exponent=ne, N=N, N_exponent=N_exponent,
    )


def _moment_total(values, powers):
    return _restore(*_scaled_sum(values, powers))


def shared_anchor_position(target, reference, treated):
    """Estimate the position from finite arrays with paired target and reference rows.

    The caller aligns paired rows and uses the same feature order in all arrays.
    Treated rows are independent of the reference-group pairs.
    """
    target = _position_units(target)
    reference = _position_units(reference, target.shape[1])
    treated = _position_units(treated, target.shape[1])
    if len(target) != len(reference):
        raise ValueError("target and reference must have one row per paired unit")
    anchor = _paired_reference(target, reference)
    point = _paired_point(anchor, treated)
    ae, diff_e = anchor["exponent"], anchor["difference_exponent"]
    return dict(
        r=point["r"], uncorrected_r=point["uncorrected_r"], distance_ratio=point["distance_ratio"],
        D=_restore(anchor["D"], anchor["D_exponent"]), V=_restore(anchor["V"], anchor["V_exponent"]),
        C=_moment_total(anchor["covariance_by_feature"], 2 * ae),
        v_origin=_restore(anchor["v_origin"], 2 * ae), v_target=_restore(anchor["v_target"], 2 * ae),
        covariance_by_feature=_restore(anchor["covariance_by_feature"], 2 * ae),
        v_difference=_restore(anchor["v_difference"], 2 * diff_e),
        denominator_by_feature=_restore(anchor["denominator_by_feature"], 2 * diff_e),
        d=_restore(anchor["d"], diff_e), x=_restore(point["x"], point["x_exponent"]),
        v_treated=_restore(point["v_treated"], 2 * point["treated_exponent"]),
        N=_restore(point["N"], point["N_exponent"]),
        numerator_by_feature=_restore(point["numerator_by_feature"], point["numerator_exponent"]),
    )


def _exact_exchange_rank(targets, references, masks):
    """Score supplied floats as dyadic rationals when binary64 scaling is suspect."""
    values = [[Fraction(float(v)) for v in row] for row in targets]
    axis = [
        sum(column) - sum(Fraction(float(v)) for v in ref_column)
        for column, ref_column in zip(zip(*values), references.T)
    ]
    if not any(axis):
        return len(masks), len(masks)
    scores = [sum(value * weight for value, weight in zip(row, axis)) for row in values]
    denominator = max(score.denominator for score in scores)
    integer_scores = [score.numerator * (denominator // score.denominator) for score in scores]
    total = sum(integer_scores)
    gaps = [abs(2 * sum(score for score, selected in zip(integer_scores, mask) if selected) - total)
            for mask in masks]
    largest = max(gaps)
    tolerance_num, tolerance_den = (1e-12).as_integer_ratio()
    return sum((gaps[0] - gap) * tolerance_den <= largest * tolerance_num for gap in gaps), len(masks)


def shared_anchor_exchange_rank(target, reference, treated, treated_reference):
    """Rank the observed split against all balanced splits of complete unit records.

    Align paired rows within each group and use a common feature order.
    Complementary assignments count separately, with the existing relative tie tolerance.
    """
    target = _position_units(target, minimum=1)
    reference = _position_units(reference, target.shape[1], minimum=1)
    treated = _position_units(treated, target.shape[1], minimum=1)
    treated_reference = _position_units(treated_reference, target.shape[1], minimum=1)
    if len({len(target), len(reference), len(treated), len(treated_reference)}) != 1:
        raise ValueError("balanced exchange requires equally sized groups of complete pairs")
    pooled = np.concatenate((target, treated))
    origins = np.concatenate((reference, treated_reference))
    masks = _exchange_masks(len(target))
    nonzero = np.abs(np.concatenate((pooled, origins)))
    largest = nonzero.max()
    smallest = nonzero.min(initial=np.inf, where=nonzero != 0)
    # Large exponent spreads can hide a direction or score in a small column.
    if smallest < np.ldexp(largest, -40):
        return _exact_exchange_rank(pooled, origins, masks)
    try:
        axis = _pooled_axis(pooled, origins)
    except OverflowError:
        return _exact_exchange_rank(pooled, origins, masks)
    centered_targets, target_e = _center(pooled, pooled[0])
    axis_e = np.frexp(axis)[1]
    axis = _restore(axis, -axis_e)
    # Align feature score products, keeping the scale of any active direction.
    products = centered_targets * axis
    active = np.any(products != 0, axis=0)
    if not active.any():
        return len(masks), len(masks)
    powers = target_e + axis_e
    active_powers = powers[active]
    if np.ptp(active_powers) > 40:
        return _exact_exchange_rank(pooled, origins, masks)
    score_scale = int(active_powers.max())
    scores = _restore(products, powers - score_scale).sum(axis=1)
    gaps = np.abs((masks * scores).sum(axis=1) - (~masks * scores).sum(axis=1))
    largest = gaps.max()
    return int(np.count_nonzero(gaps >= gaps[0] - largest * 1e-12)), len(masks)


def _paired_unit_range(treated, reference, deleted_references):
    positions = [_paired_point(reduced, treated)["r"] for reduced in deleted_references]
    if len(treated) > 2:
        for i in range(len(treated)):
            positions.append(_paired_point(reference, np.delete(treated, i, axis=0))["r"])
    finite = np.asarray(positions)[np.isfinite(positions)]
    return (float(finite.min()), float(finite.max())) if finite.size else (np.nan, np.nan)


def _feature_deletion_positions(point, reference):
    numerator, ne = _scaled_sum(point["numerator_by_feature"], point["numerator_exponent"], omit_one=True)
    denominator, de = _scaled_sum(
        reference["denominator_by_feature"], 2 * reference["difference_exponent"], omit_one=True,
    )
    return _scaled_ratio(numerator, denominator, ne - de)


def _response_diagnostics(point, reference, features, names, row):
    if len(features) == 1 or not np.isfinite(point["r"]):
        return
    deleted = _feature_deletion_positions(point, reference)
    with np.errstate(over="ignore"):
        shifts = np.abs(deleted - point["r"])
    finite = np.isfinite(shifts)
    if finite.any():
        i = int(np.argmax(np.where(finite, shifts, -np.inf)))
        row.update(response_driver=features[i], response_driver_name=names[i], response_shift=shifts[i])


def _blank_shared(policy):
    return _blank_position(policy) | dict(
        N=np.nan, Vd=np.nan, Vm=np.nan, C=np.nan, n_reference_pairs=0,
        n_treated_pairs=0, estimate_eligible=False, exchange_eligible=False,
    )


def _shared_axis(target, origin, policy):
    if len(target) < 2:
        return None, None, (), {}, "unmeasured", ()
    reference = _paired_reference(target, origin)
    shares, drivers, diagnostics = _reference_shares(reference["axis_d"], policy)
    D, V = reference["D"], reference["V"]
    anchor_power = 2 * reference["exponent"]
    diagnostics.update(
        D=_restore(D, reference["D_exponent"]), V=_restore(V, reference["V_exponent"]),
        Vm=_moment_total(reference["v_origin"], anchor_power),
        C=_moment_total(reference["covariance_by_feature"], anchor_power),
    )
    diagnostics["Vd"] = diagnostics["V"]
    gate_D, gate_V = D, V
    if D > 0 and V > 0:
        D_exponent, V_exponent = reference["D_exponent"], reference["V_exponent"]
        gate_exponent = max(D_exponent, V_exponent)
        gate_D = _restore(D, D_exponent - gate_exponent)
        gate_V = _restore(V, V_exponent - gate_exponent)
    reason = None
    if len(target) < policy.min_units:
        reason = "unmeasured"
    elif not policy.real_axis(gate_D, gate_V):
        reason = "weak_axis"
    deleted = ()
    if reason is None and len(target) > 2:
        deleted = tuple(
            _paired_reference(np.delete(target, i, axis=0), np.delete(origin, i, axis=0))
            for i in range(len(target))
        )
    return reference, shares, drivers, diagnostics, reason, deleted


def _shown_shared(row, r, direction, features, names, shares, drivers, away, band, policy):
    if drivers:
        row.update(
            driver_ids=";".join(str(features[i]) for i in drivers),
            driver_names=";".join(str(names[i]) for i in drivers),
            driver_shares=";".join(str(shares[i]) for i in drivers),
            driver_direction=";".join("higher" if direction[i] > 0 else "lower" for i in drivers),
        )
    response = away and row["response_shift"] > policy.response_shift
    flag, case = _position_flags(bool(drivers), response)
    return row | dict(r=r, band=band, state="drawn", reason=None, flag=flag, flag_case=case)


def _shared_cell(target, origin, compared, features, names, policy, axis):
    treated, paired_target, paired_origin = compared
    reference, shares, drivers, diagnostics, reference_reason, deleted_references = axis
    row = _blank_shared(policy) | diagnostics
    row.update(
        n_features=len(features), n_origin=len(origin), n_target=len(target), n_treated=len(treated),
        n_reference_pairs=len(target), n_treated_pairs=len(paired_target),
        estimate_eligible=min(len(target), len(treated)) >= policy.min_units,
        exchange_eligible=len(target) == len(treated) == len(paired_target) == policy.exchange_units,
    )
    if reference is not None and len(treated) >= 2:
        point = _paired_point(reference, treated)
        row["N"] = _restore(point["N"], point["N_exponent"])
        row.update(r_estimate=point["r"], uncorrected_r=point["uncorrected_r"],
                   distance_ratio=point["distance_ratio"])
        _response_diagnostics(point, reference, features, names, row)
    if not row["estimate_eligible"]:
        return row
    if reference_reason == "weak_axis" or not np.isfinite(point["r"]):
        return row | dict(reason="weak_axis")
    if row["exchange_eligible"]:
        row["exchange_rank"], row["n_splits"] = shared_anchor_exchange_rank(
            target, origin, paired_target, paired_origin,
        )
    row["loo_min"], row["loo_max"] = _paired_unit_range(treated, reference, deleted_references)
    r = point["r"]
    band = POSITION_BANDS.assign(r).item()
    away = band != "b3"
    if away and (row["exchange_rank"] is None or row["exchange_rank"] > policy.max_exchange_rank):
        return row | dict(reason="not_distinguishable")
    if toward_origin(r) and len(features) > 1 and point["distance_ratio"] >= policy.max_distance_ratio:
        return row | dict(reason="off_axis")
    return _shown_shared(row, r, reference["d"], features, names, shares, drivers, away, band, policy)


def _arm_records(subset, arm, unit, features):
    rows = subset.loc[subset["arm"].eq(arm).fillna(False)]
    target, origin = [
        rows.loc[rows["role"].eq(role)].set_index(unit)[list(features)].astype("Float64")
        for role in ("target", "reference")
    ]
    target = target.loc[np.isfinite(target).fillna(False).all(axis=1)]
    origin = origin.loc[np.isfinite(origin).fillna(False).all(axis=1)]
    paired = target.index.intersection(origin.index, sort=False)
    return tuple(
        values.to_numpy(dtype=float) for values in (target, target.loc[paired], origin.loc[paired])
    )


def shared_anchor_positions(frame, *, target, arms, feature_sets, policy, keys=("group",),
                            unit="unit", feature_names=None):
    """Return one corrected position record per group, fixed feature set and arm.

    Rows have group keys, a unit ID, arm, role (target or reference), and feature
    values. Features must be finite across a unit's whole role for that set.
    Reference-group pairs define the axis. Finite treated targets define the
    compared mean. Only complete unit records enter balanced exchange.
    """
    import pandas as pd

    keys, arms = tuple(keys), tuple(arms)
    labels = (target, *arms)
    if not arms or len(set(labels)) != len(labels) or pd.isna(list(labels)).any():
        raise ValueError("provide distinct, nonmissing reference and comparison arms")
    metadata = (*keys, unit, "arm", "role")
    if not frame.columns.is_unique or len(set(metadata)) != len(metadata):
        raise ValueError("group, arm, role and unit columns must be distinct")
    output = ["feature_set", "arm", *_blank_shared(policy), *_summarize_position_row((), None)]
    if set(keys).intersection(output):
        raise ValueError("group columns must be distinct from output columns")
    feature_sets = {name: tuple(features) for name, features in feature_sets.items()}
    if any(not f or len(set(f)) != len(f) or set(metadata).intersection(f) for f in feature_sets.values()):
        raise ValueError("each set requires distinct feature columns separate from metadata")
    features_used = dict.fromkeys(f for features in feature_sets.values() for f in features)
    frame = frame[[*metadata, *features_used]]
    relevant = frame.loc[frame["arm"].isin(labels)]
    if not relevant["role"].isin(("target", "reference")).all():
        raise ValueError("role must be target or reference")
    if relevant[[*keys, unit]].isna().any().any() or relevant.duplicated([*keys, unit, "role"]).any():
        raise ValueError("unit and role must have unique, complete identities within each group")
    if relevant.drop_duplicates([*keys, unit, "arm"]).duplicated([*keys, unit]).any():
        raise ValueError("a unit must belong to one arm within each group")
    names = {} if feature_names is None else feature_names
    records = []
    grouped = frame.groupby(list(keys), dropna=False, sort=False, observed=True) if keys else [((), frame)]
    for group, subset in grouped:
        group = dict(zip(keys, group))
        for name, features in feature_sets.items():
            _, anchor, origin = _arm_records(subset, target, unit, features)
            axis = _shared_axis(anchor, origin, policy)
            display = tuple(names.get(feature, feature) for feature in features)
            cells = [
                group | dict(feature_set=name, arm=arm) |
                _shared_cell(anchor, origin, _arm_records(subset, arm, unit, features),
                             features, display, policy, axis)
                for arm in arms
            ]
            summary = _summarize_position_row(cells, axis[-2])
            records.extend(cell | summary for cell in cells)
    return pd.DataFrame.from_records(records, columns=[*keys, *output])
