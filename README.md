# sc-reju-vector

**Does a treatment reverse the effects of aging, leave them unchanged, or deepen them further?**

## The motivation

I developed this approach while working with a single-cell dataset with three experimental groups.

- **Young** animals received no treatment.
- **Old** animals received no treatment.
- **Old + Treatment** animals received an intervention.

I wanted to know whether the treatments could reverse some of the molecular changes I observed with aging.

The experiment lacked Young + Treatment groups, however, so I couldn't estimate the full age-by-treatment interaction.

Under this constraint, a question I could ask was this.

*Given the changes we observe with aging, where does the treated state fall along that same vector?*

## The geometric idea

Imagine each group as a point. One gene gives us a position on a line, two genes give us a point on a plane, and a whole gene set gives us a point in a higher-dimensional space.

Draw a vector from Young to Old. It captures the direction and size of the difference we observe with aging. Now project Old + Treatment onto that line.

![The treatment moves from Old to a point whose perpendicular projection lands at 0.6 on the Young-to-Old axis.](docs/figures/projection.svg)

The projected position is **r**. Young sits at **0** and Old at **1**. Here, `r = 0.6`, so 60% of the aging difference remains along this axis. The treatment has reversed **40%** of that difference.

| Position | Where the projection falls |
|---|---|
| `r < 0` | Beyond Young |
| `r = 0` | At Young |
| `0 < r < 1` | Between Young and Old |
| `r = 1` | At Old |
| `r > 1` | Beyond Old, further in the direction of aging |

### What if some genes increase with age and others decrease?

| Gene | Young | Old | Old + Treatment | r |
|---|---:|---:|---:|---:|
| A | 2 | 10 | 6 | 0.5 |
| B | 10 | 2 | 6 | 0.5 |

With aging, expression goes up for gene A and down for gene B. Treatment lowers A by four units and raises B by four. Both genes move halfway back toward their young expression levels.

### Giving the positions names

When looking across hundreds of genes or pathways, I find it useful to divide the axis into bands. For example, I might describe a position close to 0 as *consistent with Young* and one close to 1 as *at Old*.

![Five example bands from beyond Young to beyond Old, with boundaries at −0.25, 0.25, 0.75 and 1.25.](docs/figures/interpretation_bands.svg)

These are interpretive choices. You can [choose your own thresholds and labels](docs/bands.md) and keep the exact position alongside each label.

## What happens outside the aging axis?

A treatment can reverse some age-associated changes while introducing changes of its own.

![Treatment A projects to 0.35 with a short residual. Treatment B projects to 0.75 with a much longer residual.](docs/figures/residual.svg)

**Treatment A** reverses 65% of the aging difference and stays close to the axis. **Treatment B** reverses 25% and takes the profile further away from the axis.

The **position** tells us how much of the aging difference remains along the axis. The **residual** is the part of the response perpendicular to it. The length of the dashed line measures its size.

## What does noise do to the position?

So far each group has been a single point. In practice each point is a mean over a few animals, and every mean carries sampling noise.

That noise stays in the projection. Noise in the Old mean makes the aging vector look longer than it is, and the treated group gains nothing along that extra length. Positions get pulled toward the middle of the axis, so a treatment that changes nothing lands short of 1 and reads as a partial reversal.

This is the main reason I revised the estimate. With a handful of animals per group, I wanted a position I could trust to sit at Old when the treatment had left the profile alone.

For replicated data, the package estimates the noise from the spread across animals and removes its expected share from the projection.

$$
r = \frac{(T-Y)\cdot a - V_Y}{a\cdot a - V_Y - V_O}
$$

$V_Y$ and $V_O$ are the sampling variances of the Young and Old means, summed over genes. A treatment that changes nothing now centres on 1.

The same thinking decides when a position is shown at all. Four checks run in order.

| Check | The question it asks |
|---|---|
| Measurable | Are there enough animals in each group to estimate the noise? |
| Real axis | Is the aging difference larger than its own noise? |
| Distinguishable | Does a position away from Old still stand out when Old and treated animals swap places? |
| Nearer to Young | Is the treated profile closer to Young than Old is? |

A position that fails a check is left blank, and the record keeps the reason.

A position shown away from Old means the treated animals separate from the Old animals along the aging axis. A position shown at Old leaves the treatment effect open. The record also flags a position that one or two genes carry.

`corrected_positions` runs the estimate and the checks. The thresholds live in a dated policy, `position_policy("2026-12")`, so a result can name the rules it was read under. See [working with experimental groups](docs/positions.md) for the input table, the checks and the flags.

## Getting started

From the package directory, install with Python 3.11 or later.

```bash
python -m pip install .
```

### A single gene

Try gene A from the table above.

```python
import numpy as np
import screju as sr

young = np.array([2.0])
old = np.array([10.0])
treated = np.array([6.0])

aging = sr.Axis.between(young, old)
result = sr.project(treated, aging)
print(result.r)  # [0.5]
```

### A gene set

Now put both genes in one row. Each column represents the same gene across all three groups.

```python
young = np.array([[2.0, 10.0]])
old = np.array([[10.0, 2.0]])
treated = np.array([[6.0, 6.0]])

aging = sr.Axis.between(young, old)
result = sr.project_set(treated, aging)
print(result.r)              # [0.5]
print(result.residual_norm)  # [0.]
```

The profile lands exactly halfway along the axis. Try changing the treated values to `[[7.0, 7.0]]`. The position stays at 0.5, but now the residual has a positive length.

### Assigning a band

```python
bands = sr.Bands(
    edges=[-0.25, 0.25, 0.75, 1.25],
    labels=["Beyond Young", "Consistent with Young", "Between Young and Old", "At Old", "Beyond Old"],
)
print(bands.assign(result.r))  # ['Between Young and Old']
```

## The mathematics

Let $Y$, $O$ and $T$ be the young, old and treated states. The aging vector is $a = O - Y$. The projected position and the fraction reversed are

$$
r = \frac{(T-Y)\cdot a}{a\cdot a}, \qquad \text{reversal} = 1-r.
$$

For a single gene, this simplifies to $r = (T-Y)/(O-Y)$.

## What can we conclude?

When Young and Old are nearly identical, small changes can produce large swings in position. With replicates, the real-axis check leaves such a position blank. Without them, check the size of the aging difference yourself and [assess uncertainty](docs/uncertainty.md) where you can.

A shift toward Young describes molecular reversal along the measured axis. Establishing biological rejuvenation takes additional evidence. Without a treated young group, we also can't tell whether the response is specific to old animals.

## Beyond aging

The same geometry works whenever you have two reference states and a third state to interpret. You could ask how far a treated sample moves from disease toward health, or how closely a perturbed system returns to baseline during recovery.

## Documentation

- [Understanding the geometry](docs/geometry.md)
- [Working with gene sets](docs/gene_sets.md)
- [Defining effect bands](docs/bands.md)
- [Quantifying uncertainty](docs/uncertainty.md)
- [Working with experimental groups](docs/positions.md)
- [Sharing units between the anchors](docs/positions.md#sharing-units-between-the-anchors)
- [API reference](docs/api.md)
