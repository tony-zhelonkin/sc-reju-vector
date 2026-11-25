import numpy as np
import pytest

from screju import fieller_interval, percentile_interval


def test_percentile_interval_ignores_nonfinite_draws_and_interpolates():
    stats = [[0, np.nan, np.inf], [1, 8, -np.inf], [4, np.inf, np.nan], [9, -np.inf, np.nan]]
    lo, hi, count = percentile_interval(stats, level=0.5)
    np.testing.assert_array_equal(lo, [0.75, 8, np.nan])
    np.testing.assert_array_equal(hi, [5.25, 8, np.nan])
    np.testing.assert_array_equal(count, [4, 1, 0])


def test_percentile_default_level_and_trailing_shape():
    stats = np.arange(24).reshape(4, 2, 3)
    lo, hi, count = percentile_interval(stats)
    np.testing.assert_allclose(lo, stats[0] + 0.45, atol=1e-12)
    np.testing.assert_allclose(hi, stats[-1] - 0.45, atol=1e-12)
    np.testing.assert_array_equal(count, np.full((2, 3), 4))
    lo, hi, count = percentile_interval(np.empty((0, 2)))
    np.testing.assert_array_equal(lo, [np.nan, np.nan])
    np.testing.assert_array_equal(hi, [np.nan, np.nan])
    np.testing.assert_array_equal(count, [0, 0])
    with pytest.raises(ValueError, match="level"):
        percentile_interval([1, 2], level=1.2)


def test_fieller_shapes_and_sorted_roots_with_broadcast_inputs():
    lo, hi, shape = fieller_interval(
        [[2, 2, 0, 1, 2, 2]], 1, [1, 1, 1, 1, 0, 0], [0, 2, 2, 1, 0, 2], 0, 1,
    )
    assert shape.tolist() == [["bounded", "exclusive", "unbounded", "unbounded", "bounded", "exclusive"]]
    np.testing.assert_allclose(lo, [[1, -2 - np.sqrt(7), np.nan, np.nan, 2, -2 - np.sqrt(8)]])
    np.testing.assert_allclose(hi, [[3, -2 + np.sqrt(7), np.nan, np.nan, 2, -2 + np.sqrt(8)]])


def test_fieller_scalar_zero_discriminant_and_nonfinite_input():
    lo, hi, shape = fieller_interval(0, 1, 0, 2, 0, 1)
    assert shape.shape == () and shape.item() == "exclusive"
    assert lo == hi == 0
    lo, hi, shape = fieller_interval(np.nan, 1, 0, 2, 0, 1)
    assert shape.item() == "unbounded" and np.isnan(lo) and np.isnan(hi)
