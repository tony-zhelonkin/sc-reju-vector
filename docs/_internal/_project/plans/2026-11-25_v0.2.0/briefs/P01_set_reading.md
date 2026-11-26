# P01_set_reading: screju 0.2.0, the member-set reading, resampling recipes and the consumer contract

You are a worker: do this brief yourself and spawn nothing. Name any sub-task worth handing off in your report.

Repo: `/workspaces/Meta-Aging/01_modules/sc-reju-vector`, branch `main`, HEAD `9965113`, tree clean. Read whole, one file
per command: `README.md`, `src/screju/axis.py`, `src/screju/resample.py`, `src/screju/bands.py`,
`src/screju/intervals.py`, `tools/build_golden.py`, `tests/test_golden.py`, `tests/test_vocabulary.py`.

The package stays agnostic: the caller names the coordinates, the axis and the statistic. The vocabulary test keeps
passing, and you extend it to cover `docs/*.md` (not `docs/_internal/`).

## Decisions already made (do not reopen)

1. **A set is a projection whose dimensions are its members.** Add `project_set(point, axis, *, weights=None,
   member_floor=None, floor=None, magnitude=None, valid=None)` in a new module `src/screju/sets.py`, exported from
   `screju`. Shapes are those of `project` with `d` = number of members: `point` and the axis are `(n, d)`; `(n,)` is
   one member over `n` cases.
   - r = Σ wᵢ aᵢ vᵢ / Σ wᵢ aᵢ², cosine and residual on the same weighted inner product. Implement it by scaling the
     columns by √wᵢ and calling `project`, so one formula serves both. Residuals come back in the caller's
     (unscaled) coordinates. `weights` is `(d,)`, finite and nonnegative; a zero weight means the member does not
     count, and it is reported like a missing member. `weights=None` means equal weights, with no scaling at all.
   - **Missing members.** A member is missing on a row when its axis or point coordinate is not finite. It is set to 0
     in both, so it adds nothing to any sum, and the row keeps a reading over the members present. A row with every
     member missing is `unmeasured`.
   - **Weak members.** With `member_floor` (a finite positive scalar), a present member with |aᵢ| < `member_floor`
     stays in the sums and is flagged. It is never dropped.
   - **Return** a `SetProjection`: every `Projection` field, plus `members_used (n,)`, `missing (n, d) bool` and
     `weak (n, d) bool`. `flags` gains `missing_member` (any missing on the row) and `weak_member` (any weak on the
     row). `reason` precedence is `unmeasured`, `degenerate_axis`, `below_floor`, `missing_member`, `weak_member`.
     The first three keep their 0.1.0 meaning.
   - **One member equals the scalar reading exactly.** With d = 1 and no weights, `project_set` must reach `project`'s
     one-dimensional branch with the caller's arrays unchanged. Bitwise-equal `r`, `cosine`, `residual`, `reason` and
     flags is a test.
2. **`project` does not change.** Its signature, outputs and golden rows stay byte-identical.
3. **The resampling recipes are documentation and tests**, built on the existing `Resampler`. Add no new resampling
   class unless one of the three recipes cannot be written in under 15 lines. If that happens, stop and report.
   - by unit within strata;
   - by member (columns drawn with replacement);
   - by observation within strata.

   Each yields a `(B, m)` statistic array that `percentile_interval` and `band_share` consume unchanged. State in the
   README the memory cost of `draws` (B × number of units, int64) for observation-level resampling.

## Task

A. `src/screju/sets.py` and `tests/test_sets.py`:
   - the one-member equality;
   - weighted against hand-computed;
   - coherent set (cosine ≈ 1);
   - incoherent set with low cosine and a large residual norm;
   - a weak member flagged with r unchanged against the same call without `member_floor`;
   - a missing member reported and the reading equal to the set without that member;
   - all members missing gives `unmeasured`;
   - zero weight equals missing;
   - input validation errors.

B. `tests/test_recipes.py`: each of the three recipes runs end to end, produces finite intervals, and is reproducible
   by seed. The README "Sets" and "Resampling recipes" sections show the same code, and a test executes the README's
   fenced Python blocks so that docs and tests cannot drift.

C. `docs/consumer_gene_sets.md` (agnostic words only). This is the adapter contract a consumer module follows.
   - **What the consumer passes:** per-member coordinates per population for the origin, target and projected
     points; the member weights; `member_floor` and `floor`; the resampling unit and strata.
   - **What it gets back:** one Position record per (unit, population, contrast) with `r, r_lo, r_hi, band,
     band_share, cosine, residual` (residual as the residual norm), plus `reason`, `members_used`, `n_finite` and
     the `Resampler.record()` dict.
   - A worked example in code.
   - State that the consumer owns the axis definition and the band edges.

D. Golden: extend `tools/build_golden.py` with set cases computed by scalar arithmetic (one member, coherent,
   incoherent with low cosine, a weak member, a missing member, weighted), and add them to `src/screju/golden/cases.csv` (sha256 at HEAD `c7177f4d…`).
   - The existing rows stay byte-identical.
   - `tests/test_golden.py` checks the new rows.
   - Running the builder twice gives the same bytes.

E. Version `0.2.0` in `pyproject.toml` and `__init__.py`, with a `CHANGELOG.md` entry (create it if absent).

## Boundaries

- Edit only inside the repo: `src/`, `tests/`, `tools/`, `README.md`, `CHANGELOG.md`, `pyproject.toml`,
  `docs/consumer_gene_sets.md`.
- No git writes, no installs, no network. numpy is the only dependency.

## Acceptance (the owner of this repo re-runs these)

1. `cd /workspaces/Meta-Aging/01_modules/sc-reju-vector && PYTHONPATH=src /opt/venvs/base/bin/python -m pytest -q`
   passes. At HEAD it is 61 passed; report the new count.
2. `PYTHONPATH=src /opt/venvs/base/bin/python tools/build_golden.py --stdout | cmp - src/screju/golden/cases.csv`
   is silent, and `git diff src/screju/golden/cases.csv` only adds rows.
3. `git diff --stat -- src/screju/axis.py` is empty.

## Reply

At most 30 lines: files changed, test counts before and after, the golden sha256 before and after, the
`project_set` signature, and any deviation from the decisions.
