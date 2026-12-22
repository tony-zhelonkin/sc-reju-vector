# Changelog

## 0.4.0

- Add `shared_anchor_position` and `shared_anchor_positions` for target
  and reference values measured on the same unit. The paired difference
  supplies the axis variance and the paired covariance contributes to the
  numerator correction.
- Add `shared_anchor_exchange_rank` to exchange complete unit records
  along a direction pooled across both groups.

## 0.3.0

- Add `corrected_positions` for replicated groups. It removes the sampling
  noise of the reference means from the projection and shows a position
  after four checks: measurable, real axis, distinguishable, nearer to the
  origin.
- Add `corrected_position`, `exchange_rank` and the dated
  `position_policy("2026-12")`, which holds every threshold.
- Flag shown positions that one or two features carry, and record their
  drivers.
- Band labels in the guides read "Consistent with Young" and "At Old"; an
  edge value belongs to the interval above it.
- Every 0.2.0 function is unchanged.

## 0.2.0

- Add member-set projections with optional weights and per-member diagnostics.
- Document three resampling recipes and the consumer Position record.
- Add scalar reference cases for set projections.

## 0.1.0

- Add batched axes and projections, bands, bootstrap and jackknife resampling,
  percentile and Fieller intervals, and band shares.
- Ship a reproducible table of numeric reference cases.
