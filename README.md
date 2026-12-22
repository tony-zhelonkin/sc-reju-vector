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

These are interpretive choices. You can [choose your own thresholds and labels](docs/bands.md) and keep the exact position alongside each label.

## What happens outside the aging axis?

A treatment can reverse some age-associated changes while introducing changes of its own.

![Treatment A projects to 0.35 with a short residual. Treatment B projects to 0.75 with a much longer residual.](docs/figures/residual.svg)

**Treatment A** reverses 65% of the aging difference and stays close to the axis. **Treatment B** reverses 25% and takes the profile further away from the axis.

The **position** tells us how much of the aging difference remains along the axis. The **residual** is the part of the response perpendicular to it. The length of the dashed line measures its size.

## Replicated treatment positions

For replicated data, use `corrected_positions` with `position_policy("2026-12")`.
It subtracts the sampling variance contributions of the reference means from
the position estimate. The recipe checks unit coverage, axis strength,
distinguishability from the target for values outside its band, and proximity
to the origin for multifeature values below the target band.

A drawn value estimates the fraction of the reference difference remaining
along the axis. A value at the target leaves the treatment effect unresolved.
A value drawn away from the target passes a per-cell exchange test. Claims
about changes across features or about biological rejuvenation require
separate evidence. The projections below and the older `pooled_position` and
`per_unit_position` recipes describe the observed geometry.

See [working with experimental groups](docs/positions.md) for the recipe,
blank reasons and sensitivity flags.

## Getting started with descriptive projections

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

### Assigning a custom display label

The legacy example below demonstrates custom labels for a descriptive
projection. Use the [current axis wording](docs/bands.md) for gated positions.

```python
bands = sr.Bands(
    edges=[-0.25, 0.25, 0.75, 1.25],
    labels=["Beyond young", "Young-like", "Partial reversal", "Old-like", "Aging reinforced"],
)
print(bands.assign(result.r))  # ['Partial reversal']
```

## The mathematics

Let $Y$, $O$ and $T$ be the young, old and treated states. The aging vector is $a = O - Y$. The projected position and the fraction reversed are

$$
r = \frac{(T-Y)\cdot a}{a\cdot a}, \qquad \text{reversal} = 1-r.
$$

For a single gene, this simplifies to $r = (T-Y)/(O-Y)$.

## What can we conclude?

When Young and Old are nearly identical, small changes can produce large swings in position. Check the size of the aging difference and use independent biological replicates to [assess uncertainty](docs/uncertainty.md) when available.

A shift toward Young describes molecular reversal along the measured axis. Establishing biological rejuvenation takes additional evidence. Without a treated young group, we also can't tell whether the response is specific to old animals.

## Beyond aging

The same geometry works whenever you have two reference states and a third state to interpret. You could ask how far a treated sample moves from disease toward health, or how closely a perturbed system returns to baseline during recovery.

## Documentation

- [Understanding the geometry](docs/geometry.md)
- [Working with gene sets](docs/gene_sets.md)
- [Defining effect bands](docs/bands.md)
- [Quantifying uncertainty](docs/uncertainty.md)
- [Working with experimental groups](docs/positions.md)
- [API reference](docs/api.md)
