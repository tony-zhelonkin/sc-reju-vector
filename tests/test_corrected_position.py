import numpy as np
import pandas as pd
import pytest

import screju as sr


POLICY = sr.position_policy("2026-12")


def constant(values, n=4):
    return np.tile(values, (n, 1)).astype(float)


def positions(origin, target, treated):
    features = list("abcdef")[:target.shape[1]]
    matrices = {"old": target, "treatment": treated}
    if origin is not None:
        matrices["young"] = origin
    frame = pd.concat([
        pd.DataFrame(values, columns=features).assign(
            arm=arm, unit=[f"{arm}{i}" for i in range(len(values))], group="one"
        )
        for arm, values in matrices.items()
    ])
    result = sr.corrected_positions(
        frame, origin=None if origin is None else "young", target="old",
        arms=["treatment"], feature_sets={"set": features}, policy=POLICY,
        feature_names={"a": "Gene A"},
    )
    return result.iloc[0]


def test_core_recovers_exact_position_and_additive_pieces():
    origin = constant([2, 10])
    target = constant([10, 2])
    treated = constant([6, 6])
    result = sr.corrected_position(origin, target, treated)
    assert result["r"] == result["uncorrected_r"] == 0.5
    assert result["V"] == 0
    assert result["D"] == 128
    np.testing.assert_array_equal(result["numerator_by_feature"], [32, 32])
    np.testing.assert_array_equal(result["denominator_by_feature"], [64, 64])


def test_noisy_origin_correction_and_paired_zero_origin():
    origin = np.array([[0, 0], [2, 2]])
    target = constant([5, 5])
    treated = constant([3, 3])
    result = sr.corrected_position(origin, target, treated)
    assert result["r"] == 14 / 30
    assert result["V"] == 2
    assert result["uncorrected_r"] == 0.5
    paired = sr.corrected_position(None, target, treated)
    assert paired["r"] == 0.6
    np.testing.assert_array_equal(paired["v_origin"], [0, 0])
    record = positions(None, target, treated)
    assert record.r == 0.6 and record.n_origin == 0
    assert record.distance_ratio == 0.36


def test_null_arm_is_at_target_and_ties_count_against_release():
    y = constant([0, 0, 0])
    o = constant([1, 1, 1])
    result = positions(y, o, o)
    assert (result.r, result.band, result.exchange_rank, result.n_splits) == (1, "b3", 70, 70)
    t = constant([3, 3, 3])
    assert sr.exchange_rank(y, o, t) == (2, 70)
    assert sr.exchange_rank(y, t, o) == (2, 70)
    assert positions(y, o, t).r == 3


def test_single_feature_is_exempt_from_flags_and_distance():
    result = positions(constant([0]), constant([1]), constant([-2]))
    assert result.r == -2 and result.distance_ratio == 4
    assert result.flag == "" and result.exchange_rank == 2


@pytest.mark.parametrize(
    "target, drivers, shares", [
        ([3, 1, 1], "a", [9 / 11]),
        ([2, 2, 1, 1, 1, 1], "a;b", [1 / 3, 1 / 3]),
    ],
)
def test_reference_driver_flags(target, drivers, shares):
    target = constant(target)
    result = positions(np.zeros_like(target), target, target)
    assert result.flag == "few_genes" and result.flag_case == "reference"
    assert result.driver_ids == drivers and result.driver_rule == "2026-12"
    assert result.driver_names.startswith("Gene A")
    np.testing.assert_allclose(list(map(float, result.driver_shares.split(";"))), shares)


@pytest.mark.parametrize(
    "target, treated, flag", [
        ([1, 1, 1, 1, 1], [8, 1, 1, 1, 1], "one_gene_response"),
        ([3, 1, 1], [8, 1, 1], "few_genes;one_gene_response"),
    ],
)
def test_response_driver_flags(target, treated, flag):
    result = positions(constant(np.zeros(len(target))), constant(target), constant(treated))
    assert result.flag == flag
    assert result.flag_case == ("both" if ";" in flag else "response")
    assert result.response_driver == "a" and result.response_driver_name == "Gene A"
    assert result.response_shift > 0.25 and result.row_flag


def test_three_units_keep_at_target_but_cannot_draw_away():
    y, o = constant([0]), constant([1])
    at = positions(y, o, constant([1], 3))
    away = positions(y, o, constant([3], 3))
    small = positions(y, o, constant([3], 2))
    assert at.state == "drawn" and at.n_splits == 0
    assert away.state == "blank" and away.reason == "not_distinguishable"
    assert away.r_estimate == 3 and np.isnan(away.r) and away.band is None
    assert small.reason == "unmeasured" and small.r_estimate == 3
    assert away.row_state == "no_drawn_tile"


def test_gate_precedence_and_off_axis_beyond_origin():
    y, o = constant([0, 0]), constant([1, 1])
    weak = positions(y, y, o)
    assert weak.reason == weak.row_state == "weak_axis"
    outside = positions(y, o, constant([-2, -2]))
    assert outside.reason == "off_axis" and outside.r_estimate == -2
    assert np.isnan(outside.r) and outside.flag == ""
    assert positions(y, o, constant([-2, -2], 3)).reason == "not_distinguishable"


@pytest.mark.parametrize("edge, expected", list(zip(sr.POSITION_EDGES, ("b1", "b2", "b3", "b4"))))
def test_corrected_recipe_assigns_edges_to_the_upper_band(edge, expected):
    row = positions(constant([0]), constant([1]), constant([edge]))
    assert row.r == edge and row.band == expected


def test_group_rows_include_requested_arm_without_units():
    frame = pd.DataFrame({
        "group": ["one"] * 8,
        "unit": list(range(8)),
        "arm": ["old"] * 4 + ["seen"] * 4,
        "a": [1.0] * 8,
    })
    options = dict(
        origin=None, target="old", arms=["seen", "absent"],
        feature_sets={"set": ["a"]}, policy=POLICY,
    )
    result = sr.corrected_positions(frame, **options)
    assert result.arm.tolist() == ["seen", "absent"]
    assert result.row_state.tolist() == ["shown", "shown"]
    assert result.reason.tolist() == [None, "unmeasured"]
    empty = sr.corrected_positions(frame.iloc[:0], **options)
    assert empty.empty and empty.columns.equals(result.columns)


@pytest.mark.parametrize("scale", [1e-7, 1.0, 1e70])
def test_exchange_rank_and_display_are_invariant_to_common_rescaling(scale):
    y, o, t = [constant([value * scale]) for value in (0, 1, 3)]
    assert sr.exchange_rank(y, o, t) == (2, 70)
    result = positions(y, o, t)
    assert result.exchange_rank == 2 and result.state == "drawn"
    assert result.r == pytest.approx(3)


def test_exchange_counts_nonzero_ties_and_all_zero_scores():
    y = constant([0])
    o = np.array([[1], [2], [2], [2]])
    t = np.array([[2], [3], [3], [3]])
    assert sr.exchange_rank(y, o, t) == (8, 70)
    assert sr.exchange_rank(y, o * 1e-7, t * 1e-7) == (8, 70)
    assert sr.exchange_rank(y, y, y) == (70, 70)


def test_dominant_feature_deletion_matches_direct_recomputation():
    y, o, t = [constant(values) for values in ([0, 0], [1e9, 1], [3e9, 1])]
    full = sr.corrected_position(y, o, t)["r"]
    deleted = sr.corrected_position(y[:, 1:], o[:, 1:], t[:, 1:])["r"]
    result = positions(y, o, t)
    assert (full, deleted) == (3, 1)
    assert result.response_driver == "a"
    assert result.response_shift == abs(full - deleted) == 2
    assert result.flag == "few_genes;one_gene_response"


@pytest.mark.parametrize("n_treated", [0, 1, 2])
@pytest.mark.parametrize(
    "target, D, V, share, state",
    [
        ([1, 1, 1, 1], 1, 0, 1, "no_drawn_tile"),
        ([0, 0, 0, 4], 0, 1, 1, "weak_axis"),
        ([0, 0, 0, 0], 0, 0, np.nan, "weak_axis"),
    ],
)
def test_undersized_arm_preserves_reference_diagnostics(n_treated, target, D, V, share, state):
    row = positions(constant([0]), np.array(target)[:, None], constant([1], n_treated))
    assert row.state == "blank" and row.reason == "unmeasured"
    assert row.row_state == state and row.n_treated == n_treated
    assert row.D == D and row.V == V
    np.testing.assert_allclose([row.top_share, row.top_two_share], [share, share])


def test_row_flag_arms_keeps_requested_order_across_multiple_flagged_arms():
    arms = ["zeta", "missing", "alpha"]
    matrices = {"old": [3, 1], "alpha": [3, 1], "zeta": [9, 1]}
    frame = pd.concat([
        pd.DataFrame(constant(values), columns=["a", "b"]).assign(
            arm=arm, unit=[f"{arm}{i}" for i in range(4)]
        )
        for arm, values in matrices.items()
    ])
    result = sr.corrected_positions(
        frame, origin=None, target="old", arms=arms, feature_sets={"set": ["a", "b"]},
        policy=POLICY, keys=(),
    )
    assert result.arm.tolist() == arms
    assert result.flag_case.tolist() == ["both", "", "reference"]
    assert result.row_flag_arms.tolist() == ["zeta;alpha"] * 3
    assert result.row_flag_cases.tolist() == ["reference;response"] * 3


@pytest.mark.parametrize(
    "origin_values, translation",
    [
        (None, 0),
        ([0, 0, 0, 0], 0),
        ([-1, 1, 0, 0], 2**40),
        ([-1, 0, 1], 2**40),
    ],
)
def test_zero_pooled_axis_ties_with_fixed_and_sampled_origins(origin_values, translation):
    target = (np.array([-6., -6., -6., -4.]) + translation)[:, None]
    treated = (np.array([5., 5., 6., 6.]) + translation)[:, None]
    origin = None if origin_values is None else (np.array(origin_values) + translation)[:, None]
    assert sr.exchange_rank(origin, target, treated) == (70, 70)
    row = positions(origin, target, treated)
    assert row.exchange_rank == row.n_splits == 70
    assert row.r_estimate < -0.25 and np.isnan(row.r)
    assert row.state == "blank" and row.reason == "not_distinguishable"


@pytest.mark.parametrize("sampled_origin", [False, True])
def test_balanced_exchange_preserves_tiny_nonzero_axis(sampled_origin):
    tiny = 2.0**-1000
    target = np.array([[-6.], [-6.], [-6.], [-4.]])
    treated = np.array([[5.], [5.], [12.], [tiny]])
    origin = constant([-tiny]) if sampled_origin else None
    assert sr.exchange_rank(origin, target, treated) == (2, 70)


def test_exchange_rank_survives_translation_with_small_nonzero_axis():
    target = np.array([[-6.], [-6.], [-6.], [-4.]])
    treated = np.array([[5.], [5.], [6.], [6. + 2.0**-29]])
    origin = np.array([[-1.], [0.], [1.]])
    assert sr.exchange_rank(origin, target, treated) == (2, 70)
    shift = 2.0**20
    assert sr.exchange_rank(origin + shift, target + shift, treated + shift) == (2, 70)
