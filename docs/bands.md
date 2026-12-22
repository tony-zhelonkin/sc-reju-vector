# Defining effect bands

Bands give names to intervals of projected positions. With Young at 0 and
Old at 1, the built-in `POSITION_BANDS` use the following boundaries.
The display names here are one possible wording.

![Position bands on the aging axis](figures/interpretation_bands.svg)

| ID | Position | Example label |
|---|---|---|
| `b0` | `r < -0.25` | Beyond Young |
| `b1` | `-0.25 ≤ r < 0.25` | Consistent with Young |
| `b2` | `0.25 ≤ r < 0.75` | Between Young and Old |
| `b3` | `0.75 ≤ r < 1.25` | At Old |
| `b4` | `1.25 ≤ r` | Beyond Old |

An edge value belongs to the interval above it, so 0.75 reads "At Old".
Keep the numeric value when comparing nearby estimates.

The names are modest on purpose. "Consistent with Young" says where the
estimate falls and leaves the biology to further evidence. Another axis
takes its own names through a label map on the same IDs, for example
"consistent with a closed gap" on a paired difference.

The [corrected recipe](positions.md) assigns a band only after its four
checks pass. The at-target band `b3` leaves the treatment effect open. The
descriptive recipes use the same intervals for their plain projections.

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
