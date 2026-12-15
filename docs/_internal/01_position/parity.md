# Phase 01 position parity

The pooled recipe projects scalar arm values through `Axis`. A consumer with
`aging = B − A` and `removal = B − T` can supply 0, `aging`, and
`aging − removal` as the three arm values. A floor marks a row for display
and keeps a finite ratio and band. Stage 67 supplies quantity-specific floors.

Use `gate="floor", floor=0, zero_effect="median"` for the stage 66 gate.
Use finite eligible unit values, which the stage 66 input tables supply.
The package groups by arm size for the mean reduction to preserve the per-arm
summation order. The three NK-cell `trp53_detected` ratios exposed a relative
error of about 1.2e-12 with the pandas group mean because the anchor means
are close. After the change, the live helper and the published stage 66
table both match all 1,311 rows at relative tolerance 1e-12. There are 645
evaluable and 666 insufficient-unit rows. The Fieller shapes and normalized
reasons agree on every row.

`tests/position_fieller.tsv` holds the R oracle outputs. Columns `a`, `b`
and `t` are semicolon-delimited unit values. Read `r` relative to the
origin at 0 and target at 1. The bounds enclose the set for `interval`
and delimit two exterior rays for `exclusive`. `whole_line` carries no
finite bounds. The fixed-denominator row checks the zero-variance case.
The zero-denominator row checks R's missing result and the package's
`no_axis_effect` reason. The six oracle cases match at relative tolerance
1e-9 after translating `interval` to `bounded` and `whole_line` to
`unbounded`. The regeneration script in `tests/test_position.py` sources
the consumer's R function. It uses independent-arm moments. The TE model
itself supplies fitted contrast covariance and moderated degrees of freedom.

Differences to carry into consumer migration:

- With a zero anchor difference and a missing treated value, TE pseudobulk
  reports `unmeasured` and stage 67 reports `no_aging_effect`. This recipe
  follows TE pseudobulk's missing-value precedence.
- TE pseudobulk assigns an extreme band when a finite pair overflows on
  division. Stage 67 and the package report `unmeasured` through `project`.
  Stage 67 requires positive floors. This recipe accepts zero, which lets
  the stage 66 compatibility call use a median gate with no magnitude cutoff.
- Stage 66 gates on anchor medians and `below_mouse_floor`, writes the ratio
  on means, and has no bands. Its ratio assertion can fail when unequal
  medians accompany equal means and the numerator is nonzero. The package
  reports `unmeasured` for too few units and `no_axis_effect` for a zero
  mean axis in either mode. The recipe counts finite eligible observations.
  The stage 66 helper counts evaluable rows and then uses pandas summaries
  that skip NaN values.
- The R Fieller routine rejects a half-line when the leading coefficient is
  exactly zero and the discriminant is nonnegative. It clamps a negative
  discriminant to zero for a positive leading coefficient. Even constant
  decimal arms can hit that clamp through roundoff. The shared Python helper
  returns `unbounded` with NaN bounds for these cases.
- `senescence_te.stats.fieller` omits all nonbounded bounds and clamps
  negative discriminants for positive leading coefficients. It serves a
  decomposition statistic. The position recipe carries the full Fieller
  shape and keeps the bounds of exclusive sets. The concordance reader's
  three-band membership rule corresponds to `toward_origin` for finite r.
- The interval gate accepts a supplied side or computes a Welch interval.
  It retains the ratio, band and Fieller set on a zero-crossing row and
  supplies the reason for display. The block 57 consumer suppresses its
  displayed position when that gate fails and uses a Hodges–Lehmann side.
  Pass its side to preserve the interval decision. The raw-read check
  compares target with the requested arm. This recipe marks two zero-read
  arms as non-estimable and retains the estimate for one zero-read arm
  when the other prerequisites hold. Block 57 preserves earlier reasons
  and moves computed two-zero positions into audit fields.

## Reason names for consumer migration

| Legacy name | Package reason |
| --- | --- |
| `evaluable` | `None` |
| `unmeasured`, `below_mouse_floor` | `unmeasured` |
| `no_aging_effect` | `no_axis_effect` |
| `below_floor` | `below_floor` |
| `aging_interval_includes_zero` | `axis_interval_includes_zero` |
| `not_estimable_zero_reads` | `not_estimable_zero_reads` |

`one_arm_zero` remains a separate flag. Consumers own the display labels
for `b0` through `b4`. The parity tests keep the legacy labels and translate
legacy reasons at the comparison boundary. The package vocabulary check
also scans each underscore-separated part of an identifier.
