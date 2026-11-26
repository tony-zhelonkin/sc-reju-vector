# Member-set consumer contract

The consumer owns the axis definition, band edges and labels, and the statistic
used for resampling.

## Inputs

For each population and contrast, the consumer aligns the origin, target and
projected coordinates by member and supplies one row per unit. The consumer
passes the aligned origins and targets to `Axis.between` and the projected
coordinates to `project_set`. It supplies one weight per member, or uses equal
weights by default. It supplies `member_floor` to flag weak member directions
and `floor` to flag rows below the axis magnitude threshold. Both floors are
optional. For resampling the consumer defines which entries are sampled as
units, the stratum for each entry, and how each draw produces the statistic.

## Position record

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
