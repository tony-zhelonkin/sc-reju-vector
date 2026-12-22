# Working with experimental groups

Install the optional dependencies from the package directory.

```bash
python -m pip install '.[position]'
```

## Replicated groups

With a few units per group, every group mean carries sampling noise, and the
noise pulls a projected position toward the middle of the axis. The corrected
recipe estimates that noise from the spread across units, removes its
expected share, and shows a position only when the data can carry it.

Supply a wide table with one row per unit and group. The feature columns
hold comparable measurements. Use one prespecified feature list for the
reference and treatment arms.

```python
import pandas as pd
import screju as sr

units = pd.DataFrame({
    "group": ["B cells"] * 12,
    "unit": range(12),
    "arm": ["Young"] * 4 + ["Old"] * 4 + ["Treated"] * 4,
    "A": [2.0] * 4 + [10.0] * 4 + [6.0] * 4,
    "B": [10.0] * 4 + [2.0] * 4 + [6.0] * 4,
})
record = sr.corrected_positions(
    units, origin="Young", target="Old", arms=["Treated"],
    feature_sets={"example": ["A", "B"]},
    policy=sr.position_policy("2026-12"),
)
assert record.loc[0, "r"] == 0.5
```

### The estimate

Let `d = target - origin` and `x = treated - origin`, both from group means.
`V_O`, `V_Y` and `V_T` are the sampling variances of the target, origin and
treated means, summed over features. Each is the variance across units
divided by the group size.

```text
r = (x @ d - V_Y) / D        D = d @ d - V_O - V_Y
```

`D` is the squared reference difference with its noise removed. A treated
group that sits at the target centres on 1.

For a paired axis, compute each unit's difference first, supply the
differences as features and pass `origin=None`. The origin is then zero and
carries no sampling variance.

### The four checks

The checks run in order, and the first one that fails sets the blank reason.

| Check | Policy `2026-12` | Blank reason |
|---|---|---|
| Measurable | At least three eligible units in every measured arm | `unmeasured` |
| Real axis | `D` is positive and at least as large as `V_O + V_Y` | `weak_axis` |
| Distinguishable | A value outside `b3` needs four target and four treated units, and an exchange rank of 1 or 2 of 70 | `not_distinguishable` |
| Nearer to the origin | A multifeature value below `b3` needs `(x @ x - V_T - V_Y) / D < 1` | `off_axis` |

The exchange rank swaps target and treated units in every balanced way and
counts the splits that separate at least as far as the observed one. See
[quantifying uncertainty](uncertainty.md#evidence-for-a-replicated-position).

### Reading a shown value

A shown value estimates how much of the reference difference remains along
the axis: 0 is the origin and 1 is the target. A value in the at-target band
leaves open whether the treatment changed the group. A value outside it has
passed the exchange check for that one cell.

A position summarizes movement along one axis. Use the direct
treated-minus-target contrast for changes in individual features. Treat a
position as exploratory when its features were chosen on the same contrast,
unless the choice is repeated inside every exchange.

### Flags and the record

`r` and `band` are empty on blank rows, and `r_estimate` keeps the number
wherever it can be computed. Two flags mark shown multifeature values that
rest on very few features.

- `few_genes`: one feature, or the top two together, carry at least half of
  the squared reference difference.
- `one_gene_response`: outside the target band, removing one feature shifts
  the estimate by more than 0.25.

Both can apply to one cell. The record names the driver features with their
shares and directions, the largest single-feature shift, and the
leave-one-unit-out range. See the [API reference](api.md) for the columns
and [bands](bands.md) for the intervals.

## Descriptive pooled and per-unit recipes

The two recipes below report the plain projection `r = (T − A) / (B − A)`
for one feature at a time. They describe the observed geometry and apply no
noise correction.

## One value per group

```python
import pandas as pd
import screju as sr

frame = pd.DataFrame({
    "feature": ["A"] * 3,
    "group": ["B cells"] * 3,
    "arm": ["Young", "Old", "Treated"],
    "value": [2.0, 10.0, 6.0],
})
arms = dict(origin="Young", target="Old", arms=["Treated"])
result = sr.pooled_position(frame, **arms, floor=0.1)
assert result.loc[0, "r"] == 0.5
```

## Independent biological replicates

```python
replicates = pd.concat([
    frame.assign(mouse=[f"{arm}-{i}" for arm in frame.arm], value=frame.value + offset)
    for i, offset in enumerate([-0.2, 0.0, 0.2])
], ignore_index=True)
estimates = sr.per_unit_position(replicates, **arms, unit="mouse")
print(estimates[["r", "lo", "hi", "shape", "reason"]])
```

## Reading the output

Pass a long DataFrame with `feature`, `group`, `arm`, and `value` to
`pooled_position` (one value per arm) or `per_unit_position` (one value per
unit and arm). Both return one row per feature, group, and requested arm
with `r = (T − A) / (B − A)`, its band, and a gate reason. The origin A
is 0 and the target B is 1.

See [bands](bands.md) for the interval convention. Use `POSITION_BANDS`
for the neutral IDs `b0` through `b4`. Pass your axis label map to
`result["band"].map(labels)`.
`toward_origin(r)` tests whether r is below 0.75.
`POSITION_REASONS` lists the codes that can appear in `reason`.

The pooled recipe uses a magnitude floor and carries no interval.
The unit recipe defaults to a minimum of three finite values per arm and reports a Fieller
set. It supports a magnitude floor or an anchor interval gate. Supply the
interval side directly, compute it from draws with `interval_side_from_draws`,
or let the recipe compute a Welch interval. To use anchor medians for the
equality check and means for the estimate, pass `zero_effect="median"`.
The `position` installation extra supplies pandas and SciPy.

Check `shape` before interpreting [Fieller bounds](uncertainty.md#intervals).
The interval uses independent arms and accounts for the shared origin in the
numerator and denominator. A floor or an anchor interval spanning zero flags
the estimate for review. Tied reference means leave the position undefined.
