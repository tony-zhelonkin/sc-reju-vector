# API reference

Import the package with `import screju as sr`.

## Axes and projections

- `Axis.between(origin, target)` sets the two reference points.
- `Axis.along(direction, origin=None)` accepts a direction directly.
- `project(point, axis, floor=None, magnitude=None, valid=None)` returns a
  `Projection`. Supply a Boolean `valid` mask with one entry per case.

Shape `(n,)` means `n` scalar cases. Use `(n, d)` for `n` cases in `d` dimensions
and `(1, d)` for one vector. Use `Axis.between` for origins and targets or
`Axis.along` for explicit directions with optional origins. The point and the
axis inputs have the same shape.

For displacement `v` and direction `a`, the projection is `v / a` in one
dimension and `sum(v * a) / sum(a * a)` in higher dimensions. The result includes
`residual`, displacement length `norm`, `axis_norm`, `residual_norm` and `cosine`. The foot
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

## Member sets

`project_set(point, axis, *, weights=None, member_floor=None, floor=None,
magnitude=None, valid=None)` returns a `SetProjection`. It adds `members_used`
per row and `missing` and `weak` per member. See [gene sets](gene_sets.md)
for weighting and flag precedence.

## Bands and uncertainty

- `Bands(edges, labels, closed="right")` exposes `index(r)` and `assign(r)`.
  See [boundary rules](bands.md).
- `Resampler(units, strata=None, n=1000, *, seed, scheme="bootstrap")`
  provides `draws`, `apply(fn)` and `record()`. See [recipes](uncertainty.md).
- `band_share(stats_r, point_r, bands)` returns shares and finite counts.
- `percentile_interval(stats, level=0.95)` returns lower and upper bounds and finite counts.
- `fieller_interval(num, den, var_num, var_den, cov, crit)` takes numerator,
  denominator, their variances, covariance and critical value. It returns
  lower and upper bounds and the [set shape](uncertainty.md#intervals).

## Scalar positions

Both [table functions](positions.md) take `frame` and keyword arguments
`origin`, `target`, `arms` and `keys=("feature", "group")`.

- `pooled_position` requires `floor` and returns keys, arm, position `r`, band and reason.
- `per_unit_position` adds `lo`, `hi`, `shape` and `one_arm_zero`.
  Options are `gate="interval"`, `floor=0`, `anchor_side=None`,
  `zero_effect="mean"`, `level=0.95` and `min_units=3` (minimum 2).
  Name columns with `unit` for uniqueness, `evaluable` for eligibility
  and `reads` for raw counts. All three default to `None`.
- `interval_side_from_draws(draws, level=0.95)` classifies reference differences
  as `positive`, `negative`, `includes zero` or `unavailable`. To supply the
  classification, pass `anchor_side` with the key columns and a `side` column.
- `POSITION_EDGES` and `POSITION_BANDS` define the [five intervals](bands.md).
  `toward_origin(r)` tests `r < 0.75`.
- `POSITION_REASONS` contains `unmeasured`, `no_axis_effect`, `below_floor`,
  `axis_interval_includes_zero` and `not_estimable_zero_reads`.
