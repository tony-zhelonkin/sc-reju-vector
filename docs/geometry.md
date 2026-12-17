# Understanding the geometry

Choose two reference states. The first is the origin (Young), and the second
is the target (Old). The line extends past both, so positions can be negative
or greater than one. Swapping the references changes `r` to `1 - r`.

![Projection onto the aging axis](figures/projection.svg)

The projected point (`foot`) is `young + r * (old - young)`. Subtract it
from the treated profile to get the residual. Its length is in the original
coordinate units. A single measured feature has no perpendicular direction.

## Two ways to move

![Two interventions with different positions and residuals](figures/residual.svg)

The treatment response starts at Old. Its component along the axis is
`(r - 1) * (old - young)`. The residual completes the trip to the treated point.

The reported `cosine` uses the displacement **from Young** and the aging vector.
A value of 1 means the two point in the same direction, 0 means they are
perpendicular, and −1 means they point in opposite directions. If either has
zero length the cosine is undefined. To measure alignment of the response
from Old toward Young, use `sr.Axis.between(old, young)` instead.

## Choosing coordinates

Use the same measurement scale and feature order for every group. Features
with large differences can dominate a projection. Decide what a unit of
change means before combining features, or use [member weights](gene_sets.md).
Check [quality flags](api.md) when the reference states are close together.
