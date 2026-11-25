"""Seeded bootstrap and leave-one-out indices."""

from math import comb, prod
from operator import index

import numpy as np


class Resampler:
    """Build draws of indices into units, grouping bootstrap columns by stratum."""

    def __init__(self, units, strata=None, n=1000, *, seed, scheme="bootstrap"):
        n_units = len(tuple(units))
        if n_units < 1:
            raise ValueError("provide at least one unit")
        if seed is None:
            raise ValueError("provide a seed for reproducible draws")
        rng = np.random.Generator(np.random.PCG64(seed))
        self._scheme = scheme
        self._seed = seed

        if scheme == "bootstrap":
            n = index(n)
            if n < 1:
                raise ValueError("n must be positive")
            names = (None,) * n_units if strata is None else tuple(strata)
            if len(names) != n_units:
                raise ValueError("provide one stratum name per unit")
            groups = {}
            for unit, name in enumerate(names):
                groups.setdefault(name, []).append(unit)
            self._sizes = {name: len(group) for name, group in groups.items()}
            self.draws = np.concatenate(
                [rng.choice(group, size=(n, len(group))) for group in groups.values()], axis=1
            )
        elif scheme == "jackknife":
            if strata is not None:
                raise ValueError("jackknife requires units without strata")
            units = np.arange(n_units)
            self.draws = np.broadcast_to(units, (n_units, n_units))[~np.eye(n_units, dtype=bool)]
            self.draws = self.draws.reshape(n_units, n_units - 1)
            self._sizes = {None: n_units}
        else:
            raise ValueError("scheme must be 'bootstrap' or 'jackknife'")

    def record(self):
        """Describe the scheme, seed, realised draws, possible draws, and strata."""
        n = len(self.draws)
        if self._scheme == "jackknife":
            n_distinct = n_possible = n
        else:
            sizes = tuple(self._sizes.values())
            groups = np.split(self.draws, np.cumsum(sizes)[:-1], axis=1)
            canonical = np.concatenate([np.sort(group, axis=1) for group in groups], axis=1)
            n_distinct = len(np.unique(canonical, axis=0))
            n_possible = prod(comb(2 * size - 1, size) for size in sizes)
        return {
            "scheme": self._scheme,
            "seed": self._seed,
            "n_resamples": n,
            "n_distinct_resamples": n_distinct,
            "n_possible_resamples": n_possible,
            "strata": self._sizes.copy(),
        }

    def apply(self, fn):
        """Call fn with each index row and stack the statistic vectors."""
        stats = np.stack([np.atleast_1d(fn(draw)) for draw in self.draws])
        if stats.ndim != 2:
            raise ValueError("fn must return a statistic vector or scalar")
        return stats
