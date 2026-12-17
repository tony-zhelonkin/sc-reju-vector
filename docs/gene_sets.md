# Working with gene sets

Use `project_set` to ask how a whole profile moves along a reference axis.
For example, each row might represent one cell type and each column a gene.
Keep genes in the same order across groups. Weights let you vary their
contributions. With equal weights and complete data, `project_set` and
`project` give the same position.

## Weights and missing genes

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

## Recording a result

Choose the axis, [band labels](bands.md) and [resampling statistic](uncertainty.md)
for your analysis. The following example keeps those choices together with
the estimates.

For each population and contrast, align genes across all three profiles
and supply one row per unit. Pass the reference profiles to `Axis.between`
and the treated profile to `project_set`. Supply one weight per gene or
keep the default equal weights. Use `member_floor` to flag small differences
for individual genes and `floor` to flag a short axis for the whole profile.

For resampling, choose which entries to draw, how to group them into strata
and how to calculate the statistic for each draw.

### Position record

Emit one Position record per `(unit, population, contrast)`. The record carries
the point estimate `r`, interval bounds `r_lo` and `r_hi`, the point's `band`,
its `band_share` across all draws, `cosine`, and `residual` as the residual
norm. The norm uses the projection's member weights. Include the projection's
`reason` and `members_used`, the draw count `n_finite` for that estimate,
and the dictionary returned by `Resampler.record()` for the draw plan.

## Worked example

Two units share an axis in one population and contrast. Each draw samples
observations with replacement within each unit and forms one mean coordinate
vector per unit. The draw columns follow the same order as the records.

```python
import numpy as np
import screju as sr

units = ["u1", "u2"]
population, contrast = "p1", "c1"
origin = [[0.0, 0.0], [0.0, 0.0]]
target = [[2.0, 1.0], [2.0, 1.0]]
axis = sr.Axis.between(origin, target)
options = dict(weights=[2.0, 1.0], member_floor=0.2, floor=0.5)
bands = sr.Bands(edges=[0.25, 0.75], labels=["near", "mid", "far"])

observations = np.array([[0.7, 0.3], [1.1, 0.5], [1.5, 0.8], [1.9, 0.9]])
strata = np.array(["u1", "u1", "u2", "u2"])
resampler = sr.Resampler(range(len(observations)), strata, n=100, seed=42)


def read_positions(indices):
    coordinates = np.stack([
        observations[indices[strata[indices] == unit]].mean(axis=0) for unit in units
    ])
    return sr.project_set(coordinates, axis, **options)


reading = read_positions(np.arange(len(observations)))
stats_r = resampler.apply(lambda indices: read_positions(indices).r)
r_lo, r_hi, n_finite = sr.percentile_interval(stats_r)
band = bands.assign(reading.r)
share, _ = sr.band_share(stats_r, reading.r, bands)
record = resampler.record()
positions = [
    dict(unit=unit, population=population, contrast=contrast,
         r=reading.r[i], r_lo=r_lo[i], r_hi=r_hi[i], band=band[i],
         band_share=share[i], cosine=reading.cosine[i], residual=reading.residual_norm[i],
         reason=reading.reason[i], members_used=reading.members_used[i],
         n_finite=n_finite[i], resampler=record)
    for i, unit in enumerate(units)
]
```
