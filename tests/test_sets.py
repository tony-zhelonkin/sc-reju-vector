import numpy as np
import pytest

from screju import Axis, SetProjection, project, project_set


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("column", [False, True])
def test_one_member_matches_scalar_projection_bitwise(dtype, column):
    origin = np.array([0, 0, 2, 1, 0, 0], dtype=dtype)
    target = np.array([0.3, 2, 2, 4, 1, np.inf], dtype=dtype)
    point = np.array([0.1, -0.0, 3, 2, 4, 2], dtype=dtype)
    if column:
        origin, target, point = origin[:, None], target[:, None], point[:, None]
    axis = Axis.between(origin, target)
    options = dict(floor=0.4, valid=[True, True, True, True, False, True])
    expected = project(point, axis, **options)
    actual = project_set(point, axis, **options)

    assert isinstance(actual, SetProjection)
    for name in ("r", "cosine", "residual", "residual_norm", "norm", "axis_norm", "foot", "reason"):
        assert getattr(actual, name).tobytes() == getattr(expected, name).tobytes()
    for name, mask in expected.flags.items():
        assert actual.flags[name].tobytes() == mask.tobytes()
    np.testing.assert_array_equal(actual.missing[:, 0], [False, False, False, False, False, True])
    np.testing.assert_array_equal(actual.flags["missing_member"], actual.missing[:, 0])
    assert not actual.flags["weak_member"].any()


def test_weighted_projection_and_residual_coordinates():
    axis = Axis.between([[1.0, 2.0]], [[3.0, 3.0]])
    actual = project_set([[2.0, 5.0]], axis, weights=[3.0, 2.0])
    r = 12 / 14
    residual = [1 - 2 * r, 3 - r]
    np.testing.assert_allclose(actual.r, [r])
    np.testing.assert_allclose(actual.axis_norm, [np.sqrt(14)])
    np.testing.assert_allclose(actual.norm, [np.sqrt(21)])
    np.testing.assert_allclose(actual.cosine, [12 / np.sqrt(14 * 21)])
    np.testing.assert_allclose(actual.residual, [residual])
    np.testing.assert_allclose(actual.residual_norm, [np.sqrt(3 * residual[0] ** 2 + 2 * residual[1] ** 2)])
    np.testing.assert_allclose(actual.foot, [[1 + 2 * r, 2 + r]])


def test_weights_scale_displacement_from_origin():
    origin = [[1e308, 1e308]]
    actual = project_set(origin, Axis.along([[1.0, 2.0]], origin), weights=[4, 4])
    np.testing.assert_array_equal(actual.r, [0.0])
    np.testing.assert_array_equal(actual.residual, [[0.0, 0.0]])
    np.testing.assert_array_equal(actual.foot, origin)


def test_coherent_and_incoherent_sets():
    axis = Axis.along([[1.0, 1.0], [1.0, 1.0]])
    reading = project_set([[3.0, 3.0], [100.0, -98.0]], axis)
    np.testing.assert_allclose(reading.cosine[0], 1.0)
    assert reading.residual_norm[0] == 0
    assert 0 < reading.cosine[1] < 0.02
    assert reading.residual_norm[1] > 100
    assert reading.foot is None


def test_weak_member_stays_in_the_reading():
    axis = Axis.along([[2.0, -0.1, 0.25]])
    point = [[1.0, 4.0, 0.5]]
    flagged = project_set(point, axis, member_floor=0.25)
    np.testing.assert_array_equal(flagged.r, project_set(point, axis).r)
    np.testing.assert_array_equal(flagged.weak, [[False, True, False]])
    assert flagged.reason.tolist() == ["weak_member"]
    assert flagged.flags["weak_member"].tolist() == [True]
    assert flagged.members_used.tolist() == [3]


@pytest.mark.parametrize("source", ["point", "origin", "target"])
def test_missing_coordinate_matches_reduced_set(source):
    inputs = {"origin": [[1.0, 2.0, 0.0]], "target": [[3.0, 2.0, 1.0]], "point": [[2.0, 3.0, 2.0]]}
    inputs[source][0][1] = np.inf
    actual = project_set(inputs["point"], Axis.between(inputs["origin"], inputs["target"]), member_floor=0.5)
    expected = project_set([[2.0, 2.0]], Axis.between([[1.0, 0.0]], [[3.0, 1.0]]))
    for name in ("r", "cosine", "residual_norm"):
        np.testing.assert_allclose(getattr(actual, name), getattr(expected, name))
    np.testing.assert_allclose(actual.residual[:, [0, 2]], expected.residual)
    assert actual.residual[0, 1] == actual.foot[0, 1] == 0
    assert actual.reason.tolist() == ["missing_member"]
    assert actual.members_used.tolist() == [2]
    assert actual.missing.tolist() == [[False, True, False]]
    assert not actual.weak.any()


def test_all_members_missing():
    reading = project_set([[np.nan, 1.0]], Axis.along([[2.0, np.inf]]))
    assert reading.reason.tolist() == ["unmeasured"]
    assert reading.flags["unmeasured"].tolist() == [True]
    assert reading.flags["missing_member"].tolist() == [True]
    assert reading.missing.tolist() == [[True, True]]
    assert reading.members_used.tolist() == [0]
    assert np.isnan(reading.r).all()


def test_zero_weight_matches_missing():
    axis = Axis.along([[2.0, 0.1, 1.0]])
    zero_weight = project_set([[1.0, 90.0, 2.0]], axis, weights=[1, 0, 1], member_floor=0.5)
    missing = project_set([[1.0, np.nan, 2.0]], axis, member_floor=0.5)
    for name, value in vars(zero_weight).items():
        if name == "flags":
            for flag, mask in value.items():
                np.testing.assert_array_equal(mask, missing.flags[flag])
        else:
            np.testing.assert_array_equal(value, getattr(missing, name))


def test_projection_reasons_take_precedence_over_member_reasons():
    axis = Axis.along([[0.1, 1.0], [0.0, 1.0], [0.1, 1.0], [0.1, 1.0]])
    point = [[1.0, np.nan]] * 4
    actual = project_set(point, axis, member_floor=0.2, floor=0.5, magnitude=[1, 1, -0.25, 1],
                         valid=[False, True, True, True])
    assert actual.flags["missing_member"].all()
    assert actual.flags["weak_member"].all()
    assert actual.reason.tolist() == ["unmeasured", "degenerate_axis", "below_floor", "missing_member"]


@pytest.mark.parametrize(("option", "value"), [
    ("weights", [1]), ("weights", [[1, 1]]), ("weights", [1, -1]),
    ("weights", [1, np.inf]), ("weights", [np.nan, 1]), ("weights", [1, 1j]),
    ("member_floor", 0), ("member_floor", -1), ("member_floor", np.inf),
    ("member_floor", np.nan), ("member_floor", [0.5]),
    ("floor", 0), ("magnitude", 1), ("valid", [[True]]),
])
def test_invalid_options(option, value):
    with pytest.raises(ValueError, match=option):
        project_set([[1.0, 2.0]], Axis.along([[2.0, 1.0]]), **{option: value})


def test_point_must_match_axis_shape():
    with pytest.raises(ValueError, match="point must have shape"):
        project_set([1.0, 2.0], Axis.along([[2.0, 1.0]]))
