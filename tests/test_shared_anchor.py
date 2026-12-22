from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import screju as sr


POLICY = sr.position_policy("2026-12")


def test_hand_calculated_terms():
    target, reference, treated = (np.array(x)[:, None] for x in ([7, 7, 13], [1, 3, 5], [5, 7, 9]))
    point = sr.shared_anchor_position(target, reference, treated)
    for term, expected in dict(C=2, D=104 / 3, V=4 / 3, N=74 / 3, r=74 / 104,
                               distance_ratio=40 / 104).items():
        assert point[term] == pytest.approx(expected)
    np.testing.assert_allclose(point["covariance_by_feature"], [2])


def test_reduction_with_exact_zero_empirical_covariance():
    # Orthogonal, centred observed columns give an exact sample cross-product of zero.
    # Independent populations alone would only give zero population covariance.
    reference = np.array([[1, 3], [1, 1], [3, 3], [3, 1]])
    target = np.array([[9, 10], [11, 10], [9, 12], [11, 12]])
    treated = np.array([[4, 5], [5, 7], [6, 6], [7, 8]])
    point = sr.shared_anchor_position(target, reference, treated)
    np.testing.assert_array_equal(point["covariance_by_feature"], [0, 0])
    independent = sr.corrected_position(reference.copy(), target.copy(), treated.copy())
    for field, expected in independent.items():
        np.testing.assert_allclose(point[field], expected, atol=1e-12, rtol=0)


def test_exchange_all_assignments_and_rescaling():
    targets = np.array([[2, 8], [3, 9], [1, 6], [4, 5], [9, 8], [10, 1], [11, 3], [8, 2]])
    refs = np.array([[1, 1], [0, 2], [0, 1], [3, 2], [3, 0], [2, 1], [2, 2], [5, 1]])
    assignments = list(combinations(range(8), 4))
    scores = targets @ (targets - refs).mean(axis=0)
    gaps = np.array([abs(2 * scores[list(split)].sum() - scores.sum()) for split in assignments])
    for split, gap in zip(assignments, gaps):
        complement = sorted(set(range(8)) - set(split))
        arrays = (targets[list(split)], refs[list(split)], targets[complement], refs[complement])
        expected = (sum(gaps >= gap - gaps.max() * 1e-12), 70)
        assert sr.shared_anchor_exchange_rank(*arrays) == expected
        assert sr.shared_anchor_exchange_rank(*(a * 1e-170 for a in arrays)) == expected
    arrays = (targets[:4], refs[:4], targets[4:])
    point = sr.shared_anchor_position(*arrays)
    scaled = sr.shared_anchor_position(*(a * 37.5 for a in arrays))
    assert scaled["r"] == pytest.approx(point["r"])
    assert scaled["distance_ratio"] == pytest.approx(point["distance_ratio"])


def test_exchange_ties_and_zero_pooled_axis():
    low = np.zeros((4, 1))
    high = np.ones((4, 1))
    assert sr.shared_anchor_exchange_rank(high, low, low, high) == (70, 70)
    assert sr.shared_anchor_exchange_rank(high, low, low, low) == (2, 70)
    mixed = np.array([[0], [0], [0], [1]])
    complementary = 1 - mixed
    assert sr.shared_anchor_exchange_rank(mixed, low, complementary, low) == (34, 70)


def frame(compared=(2, 2), anchor=(10, 2)):
    return pd.DataFrame([
        dict(arm=arm, unit=4 * j + i, role=role, a=value[0], b=value[1])
        for j, (arm, values) in enumerate((("baseline", anchor), ("comparison", compared)))
        for i in range(4)
        for role, value in (("target", values), ("reference", (0, 0)))
    ])


def record(frame, features=("a", "b")):
    return sr.shared_anchor_positions(
        frame, target="baseline", arms=["comparison"], keys=(), policy=POLICY,
        feature_sets={"fixed": features}, feature_names={"a": "First", "b": "Second"},
    ).iloc[0]


def test_missing_pairs_have_separate_eligibility_and_match_unit_identity():
    source = frame().astype({"a": object})
    source.loc[source.unit.eq(0) & source.role.eq("reference"), "a"] = pd.NA
    source.loc[source.unit.eq(0) & source.role.eq("target"), "a"] = 1000
    source.loc[source.unit.eq(4) & source.role.eq("reference"), "a"] = np.nan
    source.loc[source.unit.eq(4) & source.role.eq("target"), "a"] = 6
    row = record(source.sample(frac=1, random_state=13))
    assert (row.n_reference_pairs, row.n_treated, row.n_treated_pairs) == (3, 4, 3)
    assert row.estimate_eligible and not row.exchange_eligible
    assert row.reason == "not_distinguishable" and row.n_splits == 0
    assert row.r_estimate == pytest.approx(34 / 104)
    assert np.isnan(row.r)
    assert row.loo_min == pytest.approx(24 / 104)
    assert row.loo_max == pytest.approx((10 * (10 / 3) + 4) / 104)
    row = record(source.loc[~(source.unit.eq(1) & source.role.eq("reference"))])
    assert row.reason == "unmeasured" and np.isfinite(row.r_estimate)


def test_missing_treated_references_allow_at_target_display():
    source = frame(compared=(10, 2))
    row = record(source.loc[~(source.arm.eq("comparison") & source.role.eq("reference"))])
    assert row.r == 1
    assert row.band == "b3"
    assert row.n_treated_pairs == 0
    assert row.estimate_eligible and not row.exchange_eligible


def test_flags_and_stable_feature_deletions():
    row = record(frame(compared=(2e11, 2), anchor=(1e12, 2)))
    assert row.r == pytest.approx(0.2)
    assert row.exchange_rank == 2
    assert row.flag == "few_genes;one_gene_response"
    assert row.flag_case == "both"
    assert row.driver_ids == "a" and row.driver_names == "First"
    assert row.response_driver == "a"
    assert row.response_shift == pytest.approx(0.8)


def test_unit_deletion_recomputes_covariance_with_both_roles_removed():
    source = frame().astype({"a": float, "b": float})
    source["a"] += (source.unit % 4) * (1 + source.role.eq("target").astype(int))
    source["b"] += (source.unit % 4) * 0.1
    row = record(source)
    deleted = [record(source.loc[~source.unit.eq(unit)]).r_estimate for unit in source.unit.unique()]
    assert row.loo_min == pytest.approx(min(deleted))
    assert row.loo_max == pytest.approx(max(deleted))


def test_distance_gate_follows_exchange():
    row = record(frame(compared=(2, 20)))
    assert row.exchange_rank == 2
    assert row.reason == "off_axis"
    assert row.distance_ratio > 1


@pytest.mark.parametrize("kind", ["duplicate", "cross_arm", "null_unit", "role", "features"])
def test_keyed_identity_validation(kind):
    source = frame()
    features = ("a", "b")
    if kind == "duplicate":
        source = pd.concat([source, source.iloc[:1]], ignore_index=True)
    elif kind == "cross_arm":
        source.loc[1, "arm"] = "comparison"
    elif kind == "null_unit":
        source.loc[0, "unit"] = None
    elif kind == "role":
        source.loc[0, "role"] = "unknown"
    else:
        features = ("a", "a")
    with pytest.raises(ValueError):
        record(source, features)


def test_array_alignment_validation():
    a = np.ones((4, 2))
    with pytest.raises(ValueError, match="paired unit"):
        sr.shared_anchor_position(a, a[:3], a)
    with pytest.raises(ValueError, match="aligned features"):
        sr.shared_anchor_exchange_rank(a, a[:, :1], a, a)


def test_exchange_eligibility_is_separate_from_axis_strength():
    row = record(frame(compared=(10, 2), anchor=(0, 0)))
    assert row.estimate_eligible and row.exchange_eligible
    assert row.reason == "weak_axis"
    assert row.n_splits == 0


def test_exchange_requires_the_same_treated_units_as_the_estimate():
    source = pd.concat([
        frame(),
        pd.DataFrame([dict(arm="comparison", unit=8, role="target", a=2, b=2)]),
    ], ignore_index=True)
    row = record(source)
    assert (row.n_treated, row.n_treated_pairs) == (5, 4)
    assert row.estimate_eligible and not row.exchange_eligible
    assert row.reason == "not_distinguishable"


@pytest.mark.parametrize("exponent", [0, -565, 532])
def test_paired_numerator_survives_cancellation(exponent):
    origin = np.array([-1e9, 1e9, -1e9, 1e9])[:, None]
    target = origin + 1
    origin, target = (np.ldexp(values, exponent) for values in (origin, target))
    point = sr.shared_anchor_position(target, origin, target.copy())
    assert point["r"] == 1
    assert point["distance_ratio"] == pytest.approx(1 - 2 * 1e18 / 3)
    if exponent == 0:
        assert point["D"] == point["N"] == 1
        assert point["C"] == point["v_origin"][0]
    source = frame()
    source["a"] = source.apply(
        lambda row: (target if row.role == "target" else origin)[row.unit % 4, 0], axis=1,
    )
    row = record(source, ("a",))
    assert row.r == row.r_estimate == 1
    assert row.distance_ratio == pytest.approx(point["distance_ratio"])
    assert row.band == "b3" and row.state == "drawn"
    assert row.exchange_rank == 70
    assert row.flag == ""
    if exponent == 0:
        assert row.D == row.N == 1
        assert row.C == row.Vm


@pytest.mark.parametrize("factor, raw_squared", [(1e-170, 0), (1e160, np.inf)])
def test_extreme_rescaling_of_point_and_keyed_row(factor, raw_squared):
    target, origin, treated = (np.array(x)[:, None] for x in ([7, 7, 13], [1, 3, 5], [5, 7, 9]))
    point = sr.shared_anchor_position(target, origin, treated)
    scaled = sr.shared_anchor_position(*(values * factor for values in (target, origin, treated)))
    for name in ("r", "uncorrected_r", "distance_ratio"):
        assert scaled[name] == pytest.approx(point[name])
    for name in ("D", "V", "N", "C"):
        assert scaled[name] == raw_squared
    for compared, anchor in (((2, 2), (10, 2)), ((2, 20), (10, 2)), ((10, 2), (0, 0))):
        source = frame(compared=compared, anchor=anchor)
        baseline = record(source)
        source[["a", "b"]] = source[["a", "b"]] * factor
        row = record(source)
        for name in ("r", "r_estimate", "uncorrected_r", "distance_ratio", "loo_min", "loo_max",
                     "top_share", "top_two_share", "response_shift"):
            assert row[name] == pytest.approx(baseline[name], nan_ok=True)
        for name in ("band", "state", "reason", "exchange_rank", "n_splits", "flag",
                     "flag_case", "driver_ids", "driver_direction", "response_driver",
                     "estimate_eligible", "exchange_eligible", "row_state"):
            assert row[name] == baseline[name]
        if baseline.state == "drawn":
            assert row.D == row.N == raw_squared


@pytest.mark.parametrize(("anchor", "treated", "flag", "case"), [
    ((10, 2), (10, 2), "few_genes", "reference"),
    ((10,) * 5, (10, 10, 10, 10, 50), "one_gene_response", "response"),
    ((10, 2), (2, 2), "few_genes;one_gene_response", "both"),
    ((10,) * 5, (10,) * 5, "", ""),
])
def test_flag_tokens_match_legacy(anchor, treated, flag, case):
    features = [f"f{i}" for i in range(len(anchor))]
    shared = pd.DataFrame([
        dict(arm=arm, unit=4 * j + i, role=role, **dict(zip(features, values)))
        for j, (arm, target_values) in enumerate((("baseline", anchor), ("comparison", treated)))
        for i in range(4)
        for role, values in (("target", target_values), ("reference", (0,) * len(features)))
    ])
    point = record(shared, features)
    legacy = shared.loc[shared.role.eq("target") | shared.arm.eq("baseline")].copy()
    is_origin = legacy.role.eq("reference")
    legacy.loc[is_origin, "unit"] += 8
    legacy.loc[is_origin, "arm"] = "origin"
    previous = sr.corrected_positions(
        legacy.drop(columns="role"), keys=(), origin="origin", target="baseline", arms=["comparison"],
        feature_sets={"fixed": features}, policy=POLICY,
    ).iloc[0]
    for row in (point, previous):
        assert row.state == "drawn"
        assert row.flag == flag and row.flag_case == case
    assert point.band == previous.band


def test_extreme_arm_preserves_one_reusable_axis():
    origin = np.zeros((4, 1))
    target = np.ones((4, 1))
    treated = 1e170 * target
    point = sr.shared_anchor_position(target, origin, treated)
    assert point["D"] == 1
    assert point["V"] == point["C"] == 0
    assert point["N"] == point["r"] == point["uncorrected_r"] == 1e170
    assert point["distance_ratio"] == np.inf

    source = frame(compared=(1, 0), anchor=(1, 0)).astype({"a": float})
    ordinary = source.loc[source.arm.eq("comparison")]
    extreme = ordinary.assign(arm="extreme", unit=ordinary.unit + 4)
    extreme.loc[extreme.role.eq("target"), "a"] = 1e170
    incomplete = extreme.loc[extreme.role.eq("target")].assign(arm="incomplete", unit=lambda f: f.unit + 4)
    rows = sr.shared_anchor_positions(
        pd.concat([source, extreme, incomplete]), keys=(), target="baseline",
        arms=["comparison", "extreme", "incomplete", "absent"],
        feature_sets={"fixed": ["a"]}, policy=POLICY,
    ).set_index("arm")
    np.testing.assert_array_equal(rows.D, 1)
    np.testing.assert_array_equal(rows.V, 0)
    np.testing.assert_array_equal(rows.top_share, 1)
    assert rows.loc["comparison", "band"] == "b3"
    assert rows.loc["extreme", "band"] == "b4"
    assert rows.loc["extreme", "exchange_rank"] == 2
    assert rows.loc["extreme", "loo_min"] == rows.loc["extreme", "loo_max"] == 1e170
    assert rows.loc["incomplete", "reason"] == "not_distinguishable"
    assert rows.loc["incomplete", "r_estimate"] == 1e170
    assert rows.loc["absent", "reason"] == "unmeasured"
    assert rows.flag.eq("").all()


def test_extreme_arm_preserves_both_flags():
    ordinary = record(frame(compared=(20, 2)))
    extreme = record(frame(compared=(1e170, 2)))
    assert extreme.band == ordinary.band == "b4"
    assert extreme.exchange_rank == ordinary.exchange_rank == 2
    assert extreme.flag == ordinary.flag == "few_genes;one_gene_response"
    assert extreme.response_driver == ordinary.response_driver == "a"
    assert extreme.D == ordinary.D == 104
    assert extreme.loo_min == extreme.loo_max == extreme.r
    assert extreme.r == pytest.approx(1e171 / 104)


@pytest.mark.parametrize("offset", [0, 2.0**52])
def test_representable_common_translation_preserves_at_target_position(offset):
    origin = np.array([[0, 0], [1, 0], [0, 0], [1, 0]]) + offset
    target = origin + [1, 2]
    point = sr.shared_anchor_position(target, origin, target.copy())
    np.testing.assert_array_equal(point["d"], [1, 2])
    np.testing.assert_array_equal(point["x"], [1, 2])
    assert point["C"] == point["v_origin"].sum() == pytest.approx(1 / 12)
    assert point["D"] == point["N"] == 5
    assert point["r"] == 1
    assert sr.shared_anchor_position(target[:, :1], origin[:, :1], target[:, :1])["r"] == 1
    assert sr.shared_anchor_exchange_rank(target, origin, target.copy(), origin.copy()) == (70, 70)

    source = frame()
    source[["a", "b"]] = np.where(
        source.role.eq("target").to_numpy()[:, None], target[source.unit % 4], origin[source.unit % 4],
    )
    scalar = record(source, ("a",))
    assert scalar.r == scalar.D == scalar.N == 1
    assert scalar.band == "b3"
    row = record(source)
    assert row.band == "b3" and row.r == 1 and row.exchange_rank == 70
    assert row.flag == "few_genes" and row.driver_ids == "b"
    assert row.response_shift == 0
    assert row.loo_min == pytest.approx(29 / 30)
    assert row.loo_max == pytest.approx(31 / 30)


def test_exchange_preserves_small_paired_axis_beside_extreme_targets():
    target = np.tile([1.0, 0.0], (4, 1))
    origin = np.zeros_like(target)
    treated = np.tile([2.0, 1e170], (4, 1))
    treated_origin = np.tile([1.0, 1e170], (4, 1))
    assert sr.shared_anchor_exchange_rank(target, origin, treated, treated_origin) == (2, 70)


def test_non_tied_exchange_and_flags_survive_featurewise_translation():
    source = frame()
    expected = record(source)
    shifted = source.assign(a=source.a + 2.0**52, b=source.b - 2.0**52)
    actual = record(shifted)
    for column in ("D", "V", "Vm", "C", "N", "r", "distance_ratio", "loo_min", "loo_max",
                   "response_shift", "exchange_rank", "band", "flag", "driver_ids", "response_driver"):
        assert actual[column] == expected[column]
    assert actual.exchange_rank == 2 and actual.flag == "few_genes;one_gene_response"


def test_centering_across_the_float_range():
    origin = np.full((4, 1), -1e308)
    target = -origin
    treated = np.zeros_like(origin)
    point = sr.shared_anchor_position(target, origin, treated)
    assert point["r"] == 0.5 and point["distance_ratio"] == 0.25
    assert np.isinf(point["d"][0]) and np.isinf(point["D"])
    assert sr.shared_anchor_exchange_rank(target, origin, treated, origin) == (2, 70)


def _oracle_exchange(target, reference, treated, treated_reference):
    from fractions import Fraction

    exact = lambda values: [[Fraction(float(x)) for x in row] for row in values]
    targets = exact(np.vstack((target, treated)))
    references = exact(np.vstack((reference, treated_reference)))
    direction = [sum(t) - sum(m) for t, m in zip(zip(*targets), zip(*references))]
    assignments = list(combinations(range(len(targets)), len(target)))
    scores = [sum(value * weight for value, weight in zip(row, direction)) for row in targets]
    gaps = [abs(2 * sum(scores[i] for i in split) - sum(scores)) for split in assignments]
    return sum(gap >= gaps[0] - max(gaps) * Fraction(1e-12) for gap in gaps), len(gaps)


def _oracle_point(target, reference, treated):
    from fractions import Fraction

    def mean(values):
        return sum(values) / len(values)

    def cov_mean(a, b):
        return sum((x - mean(a)) * (y - mean(b)) for x, y in zip(a, b)) / (len(a) * (len(a) - 1))

    D = N = V = C = distance = 0
    for a, m, t in zip(target.T, reference.T, treated.T):
        a, m, t = ([Fraction(float(x)) for x in values] for values in (a, m, t))
        delta = [x - y for x, y in zip(a, m)]
        d, x = mean(delta), mean(t) - mean(m)
        vd = cov_mean(delta, delta)
        D += d**2 - vd
        V += vd
        C += cov_mean(m, a)
        N += x * d + cov_mean(m, delta)
        distance += x**2 - cov_mean(m, m) - cov_mean(t, t)
    return dict(D=D, N=N, V=V, C=C, r=N / D, distance_ratio=distance / D)


def _wide_groups(baseline, **arms):
    groups = {"baseline": baseline, **arms}
    features = [f"f{i}" for i in range(baseline[0].shape[1])]
    rows = [
        dict(arm=arm, unit=f"{arm}-{i}", role=role, **dict(zip(features, vector)))
        for arm, (target, reference) in groups.items()
        for role, values in (("target", target), ("reference", reference))
        for i, vector in enumerate(values)
    ]
    output = sr.shared_anchor_positions(
        pd.DataFrame(rows), target="baseline", arms=list(arms), keys=(),
        feature_sets={"fixed": features}, policy=POLICY,
    )
    return output.set_index("arm")


@pytest.mark.parametrize("offset,mixed", [(0, False), (8, True), (2.0**51, False)])
@pytest.mark.parametrize("residual,rank", [(0, 70), (2, 2)])
def test_exchange_accumulates_signed_operands_before_cancellation(offset, mixed, residual, rank):
    target = np.full((4, 1), 1e16) + offset
    reference = np.ones((4, 1)) + offset
    treated = np.zeros((4, 1)) + offset
    treated_reference = np.array([1e16 - 4 - residual, 1e16, 1e16, 1e16])[:, None] + offset
    if mixed:
        variation = [0, 1e170, 0, 1e170]
        target, reference, treated, treated_reference = (
            np.column_stack((values, variation)) for values in (target, reference, treated, treated_reference)
        )
    arrays = target, reference, treated, treated_reference
    assert _oracle_exchange(*arrays) == (rank, 70)
    assert sr.shared_anchor_exchange_rank(*arrays) == (rank, 70)
    rows = _wide_groups((target, reference), compared=(treated, treated_reference))
    row = rows.loc["compared"]
    assert row.exchange_rank == rank
    assert row.r_estimate == pytest.approx(float(_oracle_point(*arrays[:3])["r"]))
    if residual == 0:
        assert row.reason == "not_distinguishable"
        assert np.isnan(row.r)
    else:
        assert row.band == "b1"


@pytest.mark.parametrize("offset,vary", [(0, False), (2.0**52, True)])
def test_paired_axis_ignores_unrelated_reference_variance(offset, vary):
    reference = np.array([[0, 0], [0, 1e170], [0, 0], [0, 1e170]], dtype=float)
    if vary:
        reference[:, 0] += [0, 1, 0, 1]
    reference[:, 0] += offset
    target = reference + [1, 0]
    at_target = target.copy()
    further = at_target + [2, 0]
    rows = _wide_groups((target, reference), at=(at_target, reference), further=(further, reference))
    for arm, treated in (("at", at_target), ("further", further)):
        expected = _oracle_point(target, reference, treated)
        point = sr.shared_anchor_position(target, reference, treated)
        for key, value in expected.items():
            try:
                value = float(value)
            except OverflowError:
                value = np.inf if value > 0 else -np.inf
            assert point[key] == pytest.approx(value)
            row_key = "r_estimate" if key == "r" else key
            assert rows.loc[arm, row_key] == pytest.approx(value)
        assert rows.loc[arm, "top_share"] == 1
        assert rows.loc[arm, "flag"] == "few_genes"
        assert rows.loc[arm, "driver_ids"] == "f0"
        assert rows.loc[arm, "exchange_rank"] == _oracle_exchange(target, reference, treated, reference)[0]
    assert rows.loc["at", "D"] == rows.loc["at", "N"] == rows.loc["at", "r"] == 1
    assert rows.loc["at", "band"] == "b3"
    assert rows.loc["further", "band"] == "b4"


def test_paired_covariance_products_keep_their_own_scales():
    reference = np.array([[0, 0], [1, 1e170], [0, 0], [1, 1e170]], dtype=float)
    target = reference + [[2, 0], [4, 0], [2, 0], [4, 0]]
    treated = target.copy()
    expected = _oracle_point(target, reference, treated)
    point = sr.shared_anchor_position(target, reference, treated)
    for key in ("D", "N", "V", "r"):
        assert point[key] == pytest.approx(float(expected[key]))
    assert point["covariance_by_feature"][0] == pytest.approx(0.25)
    row = _wide_groups((target, reference), compared=(treated, reference)).loc["compared"]
    assert row.r == pytest.approx(float(expected["r"]))
    assert row.band == "b3"
    assert row.exchange_rank == 70


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_feature_deletion_retains_native_public_contributions_and_both_flags(order):
    from screju.shared_anchor import _feature_deletion_positions, _paired_point, _paired_reference

    target = np.tile([1e100, 1e-70], (4, 1))[:, order]
    reference = np.zeros_like(target)
    treated = np.tile([2.5e99, 1e-70], (4, 1))[:, order]
    dominant, small = order.index(0), order.index(1)
    point = sr.shared_anchor_position(target, reference, treated)
    for field in ("numerator_by_feature", "denominator_by_feature"):
        assert point[field][small] == pytest.approx(1e-140, abs=0)
    anchor = _paired_reference(target, reference)
    deletions = _feature_deletion_positions(_paired_point(anchor, treated), anchor)
    direct = [
        sr.shared_anchor_position(*(np.delete(values, i, axis=1) for values in (target, reference, treated)))["r"]
        for i in range(len(order))
    ]
    np.testing.assert_allclose(deletions, direct, rtol=1e-14, atol=0)
    row = _wide_groups((target, reference), compared=(treated, reference)).loc["compared"]
    assert row.r == 0.25 and row.band == "b2" and row.exchange_rank == 2
    assert row.flag == "few_genes;one_gene_response"
    assert row.response_shift == pytest.approx(0.75)
    assert row.response_driver == f"f{dominant}"


@pytest.mark.parametrize("scales", [
    [1, 2, 4, 8, 16, 32],
    [1e-170, 1e-70, 1, 1e70, 1e100, 1e170],
])
@pytest.mark.parametrize("order", [(0, 1, 2, 3, 4, 5), (4, 0, 5, 1, 3, 2)])
def test_each_deleted_position_matches_direct_recomputation(scales, order):
    from screju.shared_anchor import _feature_deletion_positions, _paired_point, _paired_reference

    scale = np.asarray(scales)
    origin = np.outer([0, 1, 1, 2], scale)[:, order]
    target = origin + scale[list(order)] * np.array([[3], [3], [4], [2]])
    treated = origin + scale[list(order)] * np.array([1, 1.5, 2, 3, 0.5, 4])[list(order)]
    anchor = _paired_reference(target, origin)
    actual = _feature_deletion_positions(_paired_point(anchor, treated), anchor)
    for i, position in enumerate(actual):
        reduced = tuple(np.delete(values, i, axis=1) for values in (target, origin, treated))
        assert position == pytest.approx(sr.shared_anchor_position(*reduced)["r"], abs=1e-14)
        assert position == pytest.approx(float(_oracle_point(*reduced)["r"]), abs=1e-14)


def test_signed_covariance_total_keeps_small_native_term_after_large_cancellation():
    scale = np.ldexp(1.0, 333)
    small = np.ldexp(1.0, -233)
    origin = np.outer([0, 1, 0, 1], [scale, scale, small])
    target = np.column_stack((origin[:, 0], 4 * scale - origin[:, 1], 2 * origin[:, 2] + small))
    treated = target.copy()
    result = sr.shared_anchor_position(target, origin, treated)
    expected = _oracle_point(target, origin, treated)
    assert result["C"] == pytest.approx(float(expected["C"]), abs=0)
    assert result["C"] > 0
    for field in ("v_origin", "v_target", "v_treated", "v_difference", "covariance_by_feature"):
        assert result[field][2] > 0
        reduced = sr.shared_anchor_position(target[:, 2:], origin[:, 2:], treated[:, 2:])
        assert result[field][2] == pytest.approx(reduced[field][0], abs=0)
    row = _wide_groups((target, origin), compared=(treated, origin)).loc["compared"]
    assert row.C == pytest.approx(result["C"], abs=0)
