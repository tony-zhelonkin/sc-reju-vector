"""Generate the numeric reference cases using scalar arithmetic."""

import argparse
import csv
import io
import json
import math
import sys
from bisect import bisect_left, bisect_right
from pathlib import Path


PROJECTION_CASES = (
    ("projection_01", (0,), (0.3,), (0.1,), None, None, True),
    ("projection_02", (2,), (-2,), (-1,), 4, None, True),
    ("projection_03", (1, 2), (4, 6), (4, 2), None, None, True),
    ("projection_04", (0, 1, 2), (2, 0, 4), (3, 2, 3), None, None, True),
    ("projection_05", (1, 2), (1, 2), (2, 3), 1, None, True),
    ("projection_06", (0,), (0.25,), (0.5,), 0.5, None, True),
    ("projection_07", (0,), (2,), (1,), 0.5, -0.25, True),
    ("projection_08", (0,), (math.inf,), (1,), None, None, True),
    ("projection_09", (math.nan,), (2,), (1,), None, None, True),
    ("projection_10", (1,), (1,), (math.inf,), 1, None, True),
    ("projection_11", (1,), (1,), (2,), 1, None, False),
    ("projection_12", (0,), (1e-300,), (1e300,), 1, None, True),
)

FIELLER_CASES = (
    ("fieller_01", 2, 2, 1, 0.25, 0.125, 1),
    ("fieller_02", 2, 1, 1, 2, 0.25, 1),
    ("fieller_03", 0, 1, 1, 2, 0, 1),
)

SET_CASES = (
    ("set_scalar", (0,), (0.3,), (0.1,), None, None),
    ("set_coherent", (1, 2), (3, 6), (2, 4), None, None),
    ("set_incoherent", (0, 0), (1, 1), (100, -98), None, None),
    ("set_weak", (0, 0, 0), (2, 0.1, 1), (1, 3, 2), None, 0.25),
    ("set_missing", (1, 2, 0), (3, math.nan, 1), (2, 3, 2), None, None),
    ("set_weighted", (1, 2), (3, 3), (2, 5), (3, 2), None),
)

VECTOR_FIELDS = ("origin", "target", "point", "residual", "foot")
PROJECTION_FIELDS = (
    "d", "floor", "magnitude", "valid", "r", "residual_norm", "norm", "axis_norm", "cosine",
    "reason", "unmeasured", "degenerate_axis", "below_floor",
)
FIELLER_FIELDS = ("num", "den", "var_num", "var_den", "cov", "crit")
FIELDS = (
    "case_id", *PROJECTION_FIELDS,
    *(f"{name}_{i}" for name in VECTOR_FIELDS for i in range(1, 4)),
    "edge", "side", "lower_label", "upper_label", "band_index", "band_label",
    *FIELLER_FIELDS, "lo", "hi", "shape",
)


def projection_row(case_id, origin, target, point, floor, magnitude, valid):
    d = len(origin)
    direction = [b - a for a, b in zip(origin, target)]
    displacement = [c - a for a, c in zip(origin, point)]
    axis_norm = math.hypot(*direction)
    norm = math.hypot(*displacement)
    dot = sum(v * a for v, a in zip(displacement, direction))
    finite_axis = all(map(math.isfinite, origin + target))
    unmeasured = not (finite_axis and valid and all(map(math.isfinite, point)))
    degenerate = finite_axis and axis_norm == 0
    r = cosine = math.nan
    if not (unmeasured or degenerate):
        r = displacement[0] / direction[0] if d == 1 else dot / sum(a * a for a in direction)
        if not math.isfinite(r):
            unmeasured = True
            r = math.nan
        elif norm:
            cosine = dot / (norm * axis_norm)
    below = (
        floor is not None and math.isfinite(r)
        and (axis_norm if magnitude is None else abs(magnitude)) < floor
    )
    flags = {"unmeasured": unmeasured, "degenerate_axis": degenerate, "below_floor": below}
    offset = [r * a for a in direction]
    residual = [v - x for v, x in zip(displacement, offset)]
    foot = [a + x for a, x in zip(origin, offset)]
    row = dict(
        case_id=case_id, d=d, floor=floor, magnitude=magnitude, valid=int(valid), r=r,
        residual_norm=math.hypot(*residual), norm=norm, axis_norm=axis_norm, cosine=cosine,
        reason=next((name for name, set_flag in flags.items() if set_flag), ""),
        **{name: int(set_flag) for name, set_flag in flags.items()},
    )
    for name, vector in zip(VECTOR_FIELDS, (origin, target, point, residual, foot)):
        row.update({f"{name}_{i}": value for i, value in enumerate(vector, 1)})
    return row


def fieller_row(case_id, num, den, var_num, var_den, cov, crit):
    centre = num * den - crit ** 2 * cov
    lead = den ** 2 - crit ** 2 * var_den
    disc = centre ** 2 - lead * (num ** 2 - crit ** 2 * var_num)
    if disc < 0 or lead == 0:
        lo = hi = math.nan
        shape = "unbounded"
    else:
        spread = math.sqrt(disc)
        lo, hi = sorted(((centre - spread) / lead, (centre + spread) / lead))
        shape = "bounded" if lead > 0 else "exclusive"
    inputs = dict(zip(FIELLER_FIELDS, (num, den, var_num, var_den, cov, crit)))
    return dict(case_id=case_id, **inputs, lo=lo, hi=hi, shape=shape)


def set_row(case_id, origin, target, point, weights, member_floor):
    """Compute a reference row for a set with a finite reading."""
    d = len(origin)
    effective_weights = (1,) * d if weights is None else weights
    missing = [
        w == 0 or not all(map(math.isfinite, (a, b, c)))
        for a, b, c, w in zip(origin, target, point, effective_weights)
    ]
    direction = [0 if skip else b - a for a, b, skip in zip(origin, target, missing)]
    displacement = [0 if skip else c - a for a, c, skip in zip(origin, point, missing)]
    weak = [
        not skip and member_floor is not None and abs(a) < member_floor
        for a, skip in zip(direction, missing)
    ]
    axis_squared = sum(w * a * a for w, a in zip(effective_weights, direction))
    norm = math.sqrt(sum(w * v * v for w, v in zip(effective_weights, displacement)))
    axis_norm = math.sqrt(axis_squared)
    dot = sum(w * a * v for w, a, v in zip(effective_weights, direction, displacement))
    r = displacement[0] / direction[0] if d == 1 and weights is None else dot / axis_squared
    cosine = dot / (norm * axis_norm)
    residual = [v - r * a for v, a in zip(displacement, direction)]
    foot = [0 if skip else o + r * a for o, a, skip in zip(origin, direction, missing)]
    residual_norm = math.sqrt(sum(w * x * x for w, x in zip(effective_weights, residual)))
    reason = next((name for name, mask in (("missing_member", missing), ("weak_member", weak))
                   if any(mask)), "")
    # Store set metadata in the existing schema to preserve the table prefix.
    shape = json.dumps(dict(weights=weights, member_floor=member_floor, missing=missing, weak=weak,
                            members_used=d - sum(missing)), separators=(",", ":"))
    row = dict(case_id=case_id, d=d, valid=1, r=r, residual_norm=residual_norm, norm=norm,
               axis_norm=axis_norm, cosine=cosine, reason=reason, unmeasured=0,
               degenerate_axis=0, below_floor=0, shape=shape)
    for name, vector in zip(VECTOR_FIELDS, (origin, target, point, residual, foot)):
        row.update({f"{name}_{i}": value for i, value in enumerate(vector, 1)})
    return row


def golden_bytes():
    stream = io.StringIO(newline="")
    table = csv.DictWriter(stream, FIELDS, lineterminator="\n")
    table.writeheader()
    table.writerows(projection_row(*case) for case in PROJECTION_CASES)
    edge = r = 0.5
    labels = (10, 20)
    for side, locate in enumerate((bisect_left, bisect_right)):
        index = locate([edge], r)
        table.writerow(dict(
            case_id=f"band_{side + 1:02}", edge=edge, r=r, side=side,
            lower_label=labels[0], upper_label=labels[1], band_index=index, band_label=labels[index],
        ))
    table.writerows(fieller_row(*case) for case in FIELLER_CASES)
    table.writerows(set_row(*case) for case in SET_CASES)
    return stream.getvalue().encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stdout", action="store_true", help="emit the table without writing a file")
    args = parser.parse_args()
    contents = golden_bytes()
    if args.stdout:
        sys.stdout.buffer.write(contents)
    else:
        output = Path(__file__).resolve().parents[1] / "src" / "screju" / "golden" / "cases.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(contents)


if __name__ == "__main__":
    main()
