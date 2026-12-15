# sc-reju-vector

Batch vector projections, numeric bands, resampling, and intervals. The caller
defines the coordinates, band labels, and statistic.

## Example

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

## Axes, projections, and reasons

Shape `(n,)` means `n` scalar cases. Use `(n, d)` for `n` cases in `d` dimensions
and `(1, d)` for one vector. Use `Axis.between` for origins and targets or
`Axis.along` for explicit directions with optional origins. The point and the
axis inputs have the same shape.

For displacement `v` and direction `a`, the projection is `v / a` in one
dimension and `sum(v * a) / sum(a * a)` in higher dimensions. The result includes
the residual vector, displacement, axis and residual norms, and cosine. The foot
is the projected coordinate when an origin is supplied. Residuals and feet have
shape `(n, d)`.

The independent `flags` record all applicable reasons. `reason` takes the first
applicable entry in this order.

1. `unmeasured` for a non-finite coordinate, a false `valid` entry, or a non-finite ratio on a nonzero axis.
2. `degenerate_axis` for a finite axis of zero length.
3. `below_floor` for a finite `r` with absolute `magnitude` below `floor`.

Rows without a reason carry `None`. The first two flags make `r` NaN. Rows with
`below_floor` keep their ratio. The magnitude defaults to the axis norm. Supply
a finite positive scalar floor and one magnitude per case when overriding it.

## Sets

Use one column per member and one row per case. A shape of `(n,)` represents
one member across `n` cases and uses the scalar projection when weights are
omitted. Weights are finite and nonnegative, with one weight per member.
The ratio is the weighted dot product divided by the weighted squared axis norm.
Cosine and norms use the same weighted inner product. The residual vector and
foot use the input coordinates.

A non-finite coordinate or a zero weight marks a member as missing. The
projection uses zeros for that member's coordinates and retains the reading
over the present members. A row with no present members is `unmeasured`.
A finite positive `member_floor` flags present members whose absolute axis
coordinate falls below it. Those members still contribute to the projection.
The result adds `members_used` per row and `missing` and `weak` masks per member.
The `missing_member` and `weak_member` flags follow the three projection flags
in reason precedence.

```python
import numpy as np
import screju as sr

axis = sr.Axis.between([[0.0, 0.0, 0.0]], [[2.0, 1.0, 0.1]])
point = np.array([[1.0, np.nan, 0.2]])
reading = sr.project_set(point, axis, weights=[2, 1, 1], member_floor=0.25)
assert reading.members_used.tolist() == [2]
assert reading.reason.tolist() == ["missing_member"]
assert reading.flags["weak_member"].tolist() == [True]
```

## Bands and band shares

Provide strictly increasing edges and one more label than edge. With the example
bands, `0.25` goes to `"mid"` under `closed="right"`, which uses search side
`"right"`. With `closed="left"`, it goes to `"near"`. Non-finite values have
index `-1` and label `None`.

`band_share` divides the number of draws in the point's band by all draws. It
also reports the finite draw count per column. A non-finite point has a NaN share.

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

See the [consumer contract](docs/consumer_gene_sets.md) for the Position record.

## Scalar arm positions

Pass a long DataFrame with `feature`, `group`, `arm`, and `value` to
`pooled_position` (one value per arm) or `per_unit_position` (one value per
unit and arm). Both return one row per feature, group, and requested arm
with `r = (T − A) / (B − A)`, its band, and a gate reason. The origin A
is 0 and the target B is 1.

The four edges −0.25, 0.25, 0.75, and 1.25 belong to the band above them.
Use `POSITION_BANDS` for the neutral IDs `b0` through `b4`. Pass your axis label
map to `result["band"].map(labels)`, where `labels` maps each ID to its display label.
`toward_origin(r)` tests whether r is below 0.75.
`POSITION_REASONS` lists the codes that can appear in `reason`.

The pooled recipe uses a magnitude floor and carries no interval.
The unit recipe requires three finite values per arm and reports a Fieller
set. It supports a magnitude floor or an anchor interval gate. Supply the
interval side directly, compute it from draws with `interval_side_from_draws`,
or let the recipe compute a Welch interval. To use anchor medians for the
equality check and means for the estimate, pass `zero_effect="median"`.
The `position` installation extra supplies pandas and SciPy.

## Intervals

`percentile_interval` takes linear percentiles of finite draws along the first
axis and returns both bounds and the finite count. An empty column has NaN bounds.

`fieller_interval` returns both bounds of a ratio set and its shape. `bounded`
means the segment between the returned roots. `exclusive` means the two rays
outside the returned roots. `unbounded` carries NaN bounds and covers a negative
discriminant or a zero leading coefficient.
