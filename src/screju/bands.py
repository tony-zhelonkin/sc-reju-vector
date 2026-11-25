"""Numeric bands and resample agreement."""

import numpy as np


class Bands:
    """Assign one label per interval, with edges assigned to one side."""

    def __init__(self, edges, labels, closed="right"):
        edges = np.array(edges, copy=True)
        if edges.ndim != 1 or np.isnan(edges).any() or not np.all(edges[1:] > edges[:-1]):
            raise ValueError("edges must be a strictly increasing one-dimensional sequence")
        labels = tuple(labels)
        if len(labels) != len(edges) + 1:
            raise ValueError("provide exactly one more label than edge")
        if closed not in ("right", "left"):
            raise ValueError("closed must be 'right' or 'left'")
        self._edges = edges
        self._labels = np.empty(len(labels), dtype=object)
        self._labels[:] = labels
        self._side = closed

    def index(self, r):
        """Return integer band indices with -1 for non-finite values."""
        r = np.asarray(r)
        return np.where(np.isfinite(r), np.searchsorted(self._edges, r, side=self._side), -1)

    def assign(self, r):
        """Return object labels with None for non-finite values."""
        indices = self.index(r)
        assigned = np.full(indices.shape, None, dtype=object)
        finite = indices >= 0
        assigned[finite] = self._labels[indices[finite]]
        return assigned


def band_share(stats_r, point_r, bands):
    """Return the share of all draws in each point band and the finite counts.

    The leading axis of ``stats_r`` is the draw axis. Its remaining shape
    matches ``point_r``. Non-finite points have an undefined share.
    """
    stats_r = np.asarray(stats_r)
    point_r = np.asarray(point_r)
    if stats_r.ndim == 0 or stats_r.shape[1:] != point_r.shape:
        raise ValueError("point_r must match the shape of stats_r after its draw axis")
    stat_indices = bands.index(stats_r)
    point_indices = bands.index(point_r)
    n_finite = np.sum(stat_indices >= 0, axis=0)
    counts = np.sum(stat_indices == point_indices, axis=0)
    share = np.full(point_r.shape, np.nan)
    np.divide(counts, len(stats_r), out=share, where=(point_indices >= 0) & (len(stats_r) > 0))
    return share, n_finite
