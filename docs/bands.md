# Defining effect bands

Bands give names to intervals of projected positions. With Young at 0 and
Old at 1, the built-in `POSITION_BANDS` use the following boundaries.
The labels depend on the axis.

| ID | Position | Aging | Paired senescence | Taa rulers |
|---|---|---|---|---|
| `b0` | `r < -0.25` | beyond Young | beyond closed gap | beyond Memory or beyond Naive |
| `b1` | `-0.25 ≤ r < 0.25` | consistent with Young | consistent with a closed gap | consistent with Memory or consistent with Naive |
| `b2` | `0.25 ≤ r < 0.75` | between Young and Old | gap partly closed | between Memory and Old Taa or between Naive and Old Taa |
| `b3` | `0.75 ≤ r < 1.25` | at Old | at Old gap | at Old Taa |
| `b4` | `1.25 ≤ r` | beyond Old | beyond Old gap | beyond Old Taa |

An edge value belongs to the interval above it. The [replicated recipe](positions.md)
assigns a band only after the coverage, axis strength, distinguishability and
distance gates pass. A drawn value is a continuous position along the named
axis. The at-target band leaves the treatment effect unresolved. The
descriptive recipes also use these intervals for their in-sample projections.

## Choosing your own boundaries

```python
import screju as sr

bands = sr.Bands(edges=[0.25, 0.75], labels=["near", "mid", "far"])
print(bands.assign([0.1, 0.25, 0.75]))  # ['near' 'mid' 'far']
```

Provide strictly increasing edges and one more label than edge. With the example
bands, `0.25` goes to `"mid"` under `closed="right"`, which uses search side
`"right"`. With `closed="left"`, it goes to `"near"`. Non-finite values have
index `-1` and label `None`.

## How stable is a label?

`band_share` divides the number of draws in the point's band by all draws. It
also reports the finite draw count per column. A non-finite point has a NaN share.

For example, 80 matching draws, 15 in other bands and five undefined draws
give a share of 0.80 and a finite count of 95. See the [resampling recipes](uncertainty.md).
