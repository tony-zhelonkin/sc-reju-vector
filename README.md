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

## Intervals

`percentile_interval` takes linear percentiles of finite draws along the first
axis and returns both bounds and the finite count. An empty column has NaN bounds.

`fieller_interval` returns both bounds of a ratio set and its shape. `bounded`
means the segment between the returned roots. `exclusive` means the two rays
outside the returned roots. `unbounded` carries NaN bounds and covers a negative
discriminant or a zero leading coefficient.
