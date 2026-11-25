import numpy as np
import pytest

from screju import Bands, band_share


@pytest.mark.parametrize("closed, edge_index", [("right", 1), ("left", 0)])
def test_edge_assignment_and_nonfinite_values(closed, edge_index):
    labels = ["lower", "upper"]
    bands = Bands([0.5], labels, closed=closed)
    values = np.array([[-1, 0.5, 1], [np.nan, np.inf, -np.inf]])
    indices = bands.index(values)
    assignments = bands.assign(values)
    assert np.issubdtype(indices.dtype, np.integer)
    assert assignments.dtype == object
    assert indices.tolist() == [[0, edge_index, 1], [-1, -1, -1]]
    assert assignments.tolist() == [["lower", labels[edge_index], "upper"], [None, None, None]]


@pytest.mark.parametrize("edges, labels, closed", [
    ([2, 1], [1, 2, 3], "right"),
    ([1, 1], [1, 2, 3], "right"),
    ([np.nan], [1, 2], "right"),
    ([[1]], [1, 2], "right"),
    ([1], [1], "right"),
    ([1], [1, 2], "other"),
])
def test_invalid_band_definitions(edges, labels, closed):
    with pytest.raises(ValueError):
        Bands(edges, labels, closed=closed)


def test_labels_are_required_and_can_be_objects():
    with pytest.raises(TypeError):
        Bands([])
    label = (1, 2)
    bands = Bands([], [label])
    assert bands.assign(10).item() is label
    assert bands.assign([np.nan, 10]).tolist() == [None, label]


def test_share_uses_all_draws_and_masks_nonfinite_points():
    stats = [[0, 0.5, np.nan, np.inf], [np.nan, 0, 0, -np.inf], [1, 1, 1, np.nan]]
    bands = Bands([0.5], ["lower", "upper"])
    share, n_finite = band_share(stats, [0.25, 0.5, np.inf, 0.5], bands)
    np.testing.assert_array_equal(share, [1 / 3, 2 / 3, np.nan, 0])
    np.testing.assert_array_equal(n_finite, [2, 3, 2, 0])


def test_share_with_scalar_point_empty_draws_and_mismatched_shape():
    bands = Bands([], [1])
    share, count = band_share([1, np.inf, 1], 0, bands)
    assert share.shape == () and share == 2 / 3 and count == 2
    share, count = band_share(np.empty((0, 2)), [1, 2], bands)
    np.testing.assert_array_equal(share, [np.nan, np.nan])
    np.testing.assert_array_equal(count, [0, 0])
    with pytest.raises(ValueError, match="point_r"):
        band_share([[1, 2]], [1], bands)
