# Working with experimental groups

Install the optional dependencies from the package directory.

```bash
python -m pip install '.[position]'
```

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

The four edges −0.25, 0.25, 0.75, and 1.25 belong to the band above them.
Use `POSITION_BANDS` for the neutral IDs `b0` through `b4`. Pass your axis label
map to `result["band"].map(labels)`, where `labels` maps each ID to its display label.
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
