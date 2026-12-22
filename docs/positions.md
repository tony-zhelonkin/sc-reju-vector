# Working with experimental groups

Install the optional dependencies from the package directory.

```bash
python -m pip install '.[position]'
```

## Replicated groups

Supply a wide table with one row per unit and group after applying the cell
floor. The feature columns must hold comparable measurements. Use the same
prespecified feature list across the reference and treatment arms.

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

For group means, let `d = target - origin` and `x = treated - origin`.
Let `V_O`, `V_Y` and `V_T` be the summed sampling variances of their
respective target, origin and treated means. Each uses the sample variance
across units divided by the group size. The estimate is
`r = (x @ d - V_Y) / D` with `D = d @ d - V_O - V_Y`.
For a paired axis, compute each unit's difference before calling the recipe.
Supply those differences as features and pass `origin=None` to fix the
origin and its sampling variance at zero.

The first failing gate sets the blank reason.

| Gate | Policy `2026-12` | Blank reason |
|---|---|---|
| Measurable | At least three eligible units per measured arm | `unmeasured` |
| Real axis | Positive `D` at least as large as `V_O + V_Y` | `weak_axis` |
| Distinguishable | Outside `b3`, the target and treatment each have four units and the exchange rank is at most two of 70 | `not_distinguishable` |
| Nearer to the origin | Below `b3`, multifeature sets require `(x @ x - V_T - V_Y) / D < 1` | `off_axis` |

Drawn values estimate how much of the reference difference remains along the
axis. Zero is the origin and one is the target. A value in the at-target
band leaves open whether treatment changed the group. Values outside that
band pass a per-cell exchange test. The direct treated-minus-target contrast
addresses changes across individual features. Interpret positions for features
chosen on the same contrast as exploratory unless that selection is repeated
inside every exchange.

The display `r` and `band` are empty on blank rows. The supplementary
`r_estimate` retains the number wherever estimable. A drawn multifeature cell
carries `few_genes` when one feature or the top pair accounts for at least half
the uncorrected squared reference difference. A drawn multifeature cell outside
the target band carries `one_gene_response` when removing a feature shifts
the estimate by more than 0.25. One-feature deletion diagnostics use positive
remaining denominators. Both flags may apply to the same cell. The record also
contains driver names, IDs, directions and shares, the largest computable
single-feature shift and the finite leave-one-unit-out range. See the
[API reference](api.md) for column names and [bands](bands.md) for interval
labels and boundaries.

## Descriptive pooled and per-unit recipes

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
