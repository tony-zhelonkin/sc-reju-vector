# Quantifying uncertainty

Choose what you want to vary. Resampling animals measures variation across
animals. Resampling genes tests sensitivity to gene selection. Sampling cells
within animals describes sampling variation within those animals.

The examples hold reference values fixed for each feature. To include
uncertainty in estimated references, resample their independent units too
and rebuild the axis inside each draw.

## Evidence for a replicated position

The [corrected recipe](positions.md) asks one question before it shows a
position away from the target: would this separation appear if the target
and treated units were interchangeable?

With four target and four treated units there are 70 ways to split the eight
into two groups of four. The recipe scores every split along a fixed axis,
from the origin to the pooled mean of the eight, and ranks the observed
split among them. Ties count against the observed split. Under policy
`2026-12` a position outside the target band is shown at rank 1 or 2 of 70.

Read this as evidence for one cell. Across a page of many cells, up to 2 in
70 cells with no effect pass by chance, so compare the number shown away
from the target with that expectation.

A value inside the target band leaves the treatment effect open. The
leave-one-unit-out range in the record shows how far one unit moves the
estimate. The Fieller sets and resampling summaries below serve the
descriptive recipes, `per_unit_position` and `pooled_position`.

## A first bootstrap

```python
import numpy as np
import screju as sr

A = np.array([[0.0, 0.0]])
B = np.array([[2.0, 0.0]])
C = np.array([[1.0, 0.5]])
axis = sr.Axis.between(A, B)
projection = sr.project(C, axis)
bands = sr.Bands(edges=[0.25, 0.75], labels=["near", "mid", "far"])
point_label = bands.assign(projection.r)

units = ["u1", "u2", "u3", "u4"]
observations = np.array([[0.2, 0.2], [0.8, 0.4], [1.2, 0.6], [1.8, 0.8]])
resampler = sr.Resampler(units, n=1000, seed=42)


def statistic(indices):
    return sr.project(observations[indices].mean(axis=0, keepdims=True), axis).r


stats_r = resampler.apply(statistic)
lo, hi, n_finite = sr.percentile_interval(stats_r)
share, n_band_finite = sr.band_share(stats_r, projection.r, bands)
```

## Resampling

Supply a seed for reproducible draws. A bootstrap draws each stratum with
replacement at its original size and groups columns by first appearance of the
strata. With `scheme="jackknife"`, each draw leaves out one unit. Use jackknife
with unstratified units.

`record()` includes the seed, scheme, draw count, and stratum sizes. The realised
count `n_distinct_resamples` counts distinct draws by their sorted indices within
each stratum. The combinatorial count `n_possible_resamples` multiplies
`C(2k - 1, k)` across strata of size `k` for bootstrap. One stratum of four units
has 35 possibilities. For jackknife both counts equal the number of units. The
stratum key for unstratified draws is `None`.

## Resampling recipes

In this example, each observation has coordinates for two cases. The
unit-level estimate gives each unit equal weight after taking the mean of its
observations. The observation-level estimate gives each observation equal
weight. The member-level recipe resamples columns of the unit-level estimate
together with the corresponding axis columns and weights.

```python
import numpy as np
import screju as sr

origin = np.zeros((2, 3))
target = np.array([[1.0, 2.0, 3.0], [2.0, 1.0, 2.0]])
axis = sr.Axis.between(origin, target)
weights = np.array([1.0, 2.0, 1.0])
levels = np.array([0.2, 0.4, 0.5, 0.6, 0.9, 1.0, 1.1])
observations = levels[:, None, None] * target + np.array([0.3, 0.0, -0.2])
observation_unit = np.array([0, 0, 1, 2, 2, 3, 3])
unit_strata = np.array(["a", "a", "b", "b"])
unit_points = np.stack([observations[observation_unit == u].mean(axis=0) for u in range(4)])
point = unit_points.mean(axis=0)
```

### By unit within strata

```python
def by_unit(seed):
    draws = sr.Resampler(range(len(unit_points)), unit_strata, n=100, seed=seed)
    return draws.apply(
        lambda rows: sr.project_set(unit_points[rows].mean(axis=0), axis, weights=weights).r
    )
```

### By member

```python
def by_member(seed):
    draws = sr.Resampler(range(point.shape[1]), n=100, seed=seed)

    def statistic(columns):
        member_axis = sr.Axis.between(origin[:, columns], target[:, columns])
        return sr.project_set(point[:, columns], member_axis, weights=weights[columns]).r

    return draws.apply(statistic)
```

### By observation within strata

Each observation is a resampling unit. The bootstrap stores `draws` as a
`B × number of units` int64 array. The array uses 8 bytes per observation per draw.

```python
def by_observation(seed):
    strata = unit_strata[observation_unit]
    draws = sr.Resampler(range(len(observations)), strata, n=100, seed=seed)
    return draws.apply(
        lambda rows: sr.project_set(observations[rows].mean(axis=0), axis, weights=weights).r
    )
```

Each recipe returns a `(B, m)` array for `B` draws and `m` statistic values.
Pass that array directly to both summary functions. Each band share uses the
point estimate corresponding to the recipe.

```python
unit_r = sr.project_set(point, axis, weights=weights).r
obs_r = sr.project_set(observations.mean(axis=0), axis, weights=weights).r
bands = sr.Bands(edges=[0.5, 0.75], labels=["near", "mid", "far"])

for recipe, point_r in [(by_unit, unit_r), (by_member, unit_r), (by_observation, obs_r)]:
    stats_r = recipe(seed=42)
    lo, hi, n_finite = sr.percentile_interval(stats_r)
    share, n_band_finite = sr.band_share(stats_r, point_r, bands)
```

See the [gene set guide](gene_sets.md) for the Position record.

## Intervals

`percentile_interval` takes linear percentiles of finite draws along the first
axis and returns both bounds and the finite count. An empty column has NaN bounds.

`fieller_interval` returns both bounds of a ratio set and its shape. `bounded`
means the segment between the returned roots. `exclusive` means the two rays
outside the returned roots. `unbounded` carries NaN bounds and covers a negative
discriminant or a zero leading coefficient.
