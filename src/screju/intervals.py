"""Percentile intervals and Fieller ratio sets."""

import numpy as np


def percentile_interval(stats, level=0.95):
    """Return linear percentile bounds and finite counts over the draw axis."""
    stats = np.asarray(stats, dtype=float)
    level = np.asarray(level, dtype=float)
    if stats.ndim == 0:
        raise ValueError("stats must have a draw axis")
    if level.ndim != 0 or not 0 <= level <= 1:
        raise ValueError("level must be a scalar between zero and one")

    shape = stats.shape[1:]
    columns = stats.reshape(len(stats), np.prod(shape, dtype=int))
    finite = np.isfinite(columns)
    n_finite = finite.sum(axis=0)
    populated = n_finite > 0
    bounds = np.full((2, columns.shape[1]), np.nan)
    if populated.any():
        q = [100 * (1 - level) / 2, 100 * (1 + level) / 2]
        cleaned = np.where(finite[:, populated], columns[:, populated], np.nan)
        bounds[:, populated] = np.nanpercentile(cleaned, q, axis=0, method="linear")
    return bounds[0].reshape(shape), bounds[1].reshape(shape), n_finite.reshape(shape)


def fieller_interval(num, den, var_num, var_den, cov, crit):
    """Return sorted finite roots and the Fieller shape for broadcast inputs.

    Bounds delimit the included segment for ``bounded`` and the two rays for
    ``exclusive``. The ``unbounded`` shape has NaN bounds.
    """
    num, den, var_num, var_den, cov, crit = np.broadcast_arrays(
        *[np.asarray(arg, dtype=float) for arg in (num, den, var_num, var_den, cov, crit)]
    )
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        crit_squared = crit ** 2
        centre = num * den - crit_squared * cov
        lead = den ** 2 - crit_squared * var_den
        disc = centre ** 2 - lead * (num ** 2 - crit_squared * var_num)
        roots = np.isfinite(disc) & np.isfinite(lead) & (disc >= 0) & (lead != 0)
        spread = np.sqrt(disc, where=roots, out=np.full(disc.shape, np.nan))
        first = np.divide(centre - spread, lead, where=roots, out=np.full(disc.shape, np.nan))
        second = np.divide(centre + spread, lead, where=roots, out=np.full(disc.shape, np.nan))
    shape = np.full(disc.shape, "unbounded", dtype=object)
    shape[roots & (lead > 0)] = "bounded"
    shape[roots & (lead < 0)] = "exclusive"
    return np.minimum(first, second), np.maximum(first, second), shape
