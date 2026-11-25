import numpy as np
import pytest

from screju import Axis, Projection, project


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scalar_ratios_match_numpy_division_bits(dtype):
    point = np.array([0.1, -3.0, -0.0, 0.0], dtype=dtype)
    direction = np.array([0.3, 4.0, 2.0, -2.0], dtype=dtype)
    expected = point / direction
    if dtype is np.float64:
        assert expected[0] != ((point * direction) / (direction * direction))[0]
    result = project(point, Axis.along(direction))
    assert isinstance(result, Projection)
    assert result.r.tobytes() == expected.tobytes()
    assert result.residual.shape == (4, 1)
    assert result.foot is None
    np.testing.assert_allclose(result.cosine, [1, -1, np.nan, np.nan])


def test_scalar_ratio_uses_numpy_dtype_promotion():
    point = np.array([0.1, 0.2], dtype=np.float32)
    direction = np.array([3, 4], dtype=np.int8)
    result = project(point, Axis.along(direction))
    assert result.r.tobytes() == (point / direction).tobytes()


def test_vector_projection_is_rowwise():
    origin = np.array([[1, 2], [0, -1]])
    axis = Axis.along([[3, 4], [-2, 0]], origin=origin)
    point = [[4, 2], [0, 2]]
    result = project(point, axis)
    v = point - origin
    a = axis.direction
    np.testing.assert_array_equal(result.r, np.sum(v * a, axis=1) / np.sum(a * a, axis=1))
    np.testing.assert_allclose(result.foot, [[2.08, 3.44], [0, -1]])
    np.testing.assert_allclose(result.residual, [[1.92, -1.44], [0, 3]])
    np.testing.assert_allclose(result.residual_norm, [2.4, 3])
    np.testing.assert_allclose(result.norm, [3, 3])
    np.testing.assert_allclose(result.axis_norm, [5, 2])
    np.testing.assert_allclose(result.cosine, [0.6, 0])


def test_single_vector_requires_a_leading_row():
    result = project([[1, 2]], Axis.along([[2, 1]]))
    assert result.r.shape == (1,)
    with pytest.raises(ValueError, match="point"):
        project([1, 2], Axis.along([[2, 1]]))
    with pytest.raises(ValueError, match="point"):
        project([1, 2], Axis.along([[1], [2]]))


def test_independent_flags_and_reason_precedence():
    axis = Axis.between([0, 0, 0, np.nan, 0, 0, 0], [0, 0, 1, 0, np.inf, 2, 3])
    result = project([1, 2, np.nan, 1, 1, 1, 1], axis, floor=0.5,
                     magnitude=[0, 0, 0, 0, 0, -0.25, -0.5],
                     valid=[False, True, True, True, True, True, True])
    assert result.reason.dtype == object
    assert result.reason.tolist() == [
        "unmeasured", "degenerate_axis", "unmeasured", "unmeasured", "unmeasured", "below_floor", None,
    ]
    assert set(result.flags) == {"unmeasured", "degenerate_axis", "below_floor"}
    assert all(mask.dtype == bool for mask in result.flags.values())
    np.testing.assert_array_equal(result.flags["unmeasured"], [1, 0, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(result.flags["degenerate_axis"], [1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(result.flags["below_floor"], [0, 0, 0, 0, 0, 1, 0])
    np.testing.assert_array_equal(result.r, [np.nan] * 5 + [0.5, 1 / 3])


@pytest.mark.parametrize("floor", [0, -1, np.nan, np.inf, -np.inf, [1]])
def test_invalid_floor(floor):
    with pytest.raises(ValueError, match="floor"):
        project([1], Axis.along([1]), floor=floor)


def test_projection_input_validation():
    with pytest.raises(ValueError, match="target"):
        Axis.between([0, 1], [[2, 3]])
    with pytest.raises(ValueError, match="origin"):
        Axis.along([[1, 2]], origin=[0, 0])
    with pytest.raises(ValueError, match="direction"):
        Axis.along(np.empty((2, 0)))
    with pytest.raises(ValueError, match="magnitude"):
        project([1], Axis.along([2]), magnitude=[[0.25]])
    with pytest.raises(ValueError, match="valid"):
        project([1], Axis.along([2]), valid=False)


def test_empty_batch():
    result = project(np.empty((0, 2)), Axis.along(np.empty((0, 2))))
    assert result.r.shape == result.reason.shape == (0,)
    assert result.residual.shape == (0, 2)


def test_nonfinite_ratio_on_nondegenerate_axis_is_unmeasured():
    result = project([1e300, 1, 1], Axis.along([1e-300, 0, 2]), floor=1)
    np.testing.assert_array_equal(result.r, [np.nan, np.nan, 0.5])
    assert result.reason.tolist() == ["unmeasured", "degenerate_axis", None]
    assert result.flags["unmeasured"].tolist() == [True, False, False]
    assert result.flags["degenerate_axis"].tolist() == [False, True, False]
    assert result.flags["below_floor"].tolist() == [False, False, False]
