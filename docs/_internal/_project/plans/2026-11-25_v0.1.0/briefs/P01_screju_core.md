# P01_screju_core: the screju v0.1.0 package

You are a worker: do this brief yourself, and name any sub-task worth handing off in your report.

Read with `rg` and `sed -n` ranges, one file per command. The required reading is
`/workspaces/Meta-Aging/01_modules/sc-reju-vector/docs/_internal/_project/plans/2026-11-25_v0.1.0/00_INDEX.md`, which you
read whole. It holds the API sketch and the review amendments, and it is the specification. Where this brief and the
index differ, the amendments in the index win.

## Task

Build the Python package `sc-reju-vector` (import name `screju`), version 0.1.0, in
`/workspaces/Meta-Aging/01_modules/sc-reju-vector`. It is a small numeric library: vectors, axes, projections,
bands, resampling, intervals and band shares. It carries no domain knowledge. No default reference, no default
labels, no colours.

Mirror the packaging of `/workspaces/Meta-Aging/01_modules/sc-senescence`: read its `pyproject.toml`, the LICENSE
header and the first 30 lines of its README for style. Do not copy anything else from it.

Deliverables, all inside the repo:
- `pyproject.toml`: setuptools, src layout, `requires-python = ">=3.11"`, `dependencies = ["numpy"]`, optional `test = ["pytest"]`, package data for `screju/golden/*.csv`.
- `LICENSE` (MIT, Copyright (c) 2026 Anton Zhelonkin), `CHANGELOG.md` (one `## 0.1.0` entry), `README.md`.
- `src/screju/__init__.py` exporting `Axis`, `project`, `Projection`, `Bands`, `Resampler`, `percentile_interval`, `fieller_interval`, `band_share`, `__version__ = "0.1.0"`.
  Split the modules by concern, for example `axis.py`, `bands.py`, `resample.py`, `intervals.py`.
- `src/screju/golden/cases.csv` and `tools/build_golden.py`, which regenerates it.
- `tests/` covering every contract below.

## Contracts

Projection (`project(point, axis, floor=None, magnitude=None, valid=None)`):
- Inputs of shape (n,) are n one-dimensional cases; (n, d) are n cases in d dimensions; one case of shape (d,) is
  accepted through `Axis`/`project` as a batch of one only when the caller passes (1, d). Say which in the docstring.
- For d = 1, r is computed as `v / a` exactly (the bitwise result of numpy division). For d > 1,
  r = `np.sum(v * a, axis=1) / np.sum(a * a, axis=1)`.
- `Projection` fields: `r`, `residual`, `residual_norm`, `norm`, `axis_norm`, `cosine`, `foot` (None without an
  origin), `reason` (object array), `flags` (dict of boolean masks keyed `unmeasured`, `degenerate_axis`,
  `below_floor`).
- `flags` masks are independent, so a row may set several. `reason` applies the package precedence:
  unmeasured first, then degenerate_axis, then below_floor; None when none applies.
- unmeasured: any non-finite coordinate in origin, target or point, or `valid` False. degenerate_axis: |a| == 0 on a measured axis.
  below_floor: `abs(magnitude) < floor`, with `magnitude` defaulting to |a|, on rows with a finite r.
- r stays finite on below_floor rows. r is NaN on unmeasured and degenerate_axis rows.
- Refuse: shape mismatch, non-finite or non-positive floor, magnitude of the wrong shape.

Bands (`Bands(edges, labels, closed="right")`):
- `edges` strictly increasing, `len(labels) == len(edges) + 1`, else ValueError.
- `closed="right"` means `np.searchsorted(edges, r, side="right")`, so a value equal to an edge goes to the label
  above it. `closed="left"` uses `side="left"`, so it goes to the label below. The README states this with one example.
- `assign(r)` returns an object array of labels, None where r is not finite. `index(r)` returns ints, -1 where r is
  not finite.

Resampler (`Resampler(units, strata=None, n=1000, seed=..., scheme="bootstrap")`):
- `seed` is required, with no default. The RNG is `np.random.Generator(np.random.PCG64(seed))`.
- Bootstrap: each stratum is drawn independently, with replacement, at its own size. `draws` is a (B, n_units) int
  array of indices into `units`, columns grouped by stratum in first-appearance order.
- Jackknife: leave one unit out, B = n_units. Refuse strata.
- `record()` returns a dict with `scheme`, `seed`, `n_resamples`, `n_distinct_resamples`, `n_possible_resamples` and
  `strata` (name to size). A draw is distinct as a tuple of per-stratum sorted multisets.
  `n_possible_resamples` is the product over strata of C(2k-1, k).
- `apply(fn)` calls `fn(index_array)` per draw and stacks the results into (B, m).
- Two Resamplers with the same arguments give byte-identical `draws`.

Intervals:
- `percentile_interval(stats, level=0.95)` returns lo, hi, n_finite over axis 0. It ignores non-finite values and
  uses `np.nanpercentile` at `100 * (1 - level) / 2` and `100 * (1 + level) / 2`, with method `linear`.
  lo and hi are NaN where n_finite == 0.
- `fieller_interval(num, den, var_num, var_den, cov, crit)`, vectorised, for the ratio num/den:
  `disc = (num*den - crit**2*cov)**2 - (den**2 - crit**2*var_den)*(num**2 - crit**2*var_num)`,
  `lead = den**2 - crit**2*var_den`.
  - `bounded` when lead > 0 and disc >= 0, with lo, hi = (centre ∓ sqrt(disc)) / lead, where centre = num*den - crit**2*cov.
  - `exclusive` when lead < 0 and disc >= 0. lo and hi are the two finite roots, sorted, and the interval is the
    two rays outside them.
  - `unbounded` when disc < 0 or lead == 0, with lo and hi NaN.
  The function returns lo, hi and the shape array.
- `band_share(stats_r, point_r, bands)`: for each column, the count of resamples whose band index equals the band
  index of `point_r`, divided by B (the row count). It returns share and n_finite. share is NaN where `point_r` is not finite.

## Vocabulary test

`tests/test_vocabulary.py` reads every file under `src/` and `README.md`, case-insensitively. It fails on:
- the whole words `young`, `old`, `age`, `aged`, `metr`, `rapa`, `rapamycin`;
- any word starting with `aging`, `rejuven`, `treatment`, `control`, `senescen`, `methionin`.

The test prints the file, line and word. `threshold`, `metric` and `image` must pass. Include a self-test of the
matcher on those words and on `older`, `controlled` and `Aged`.

## Golden table

`cases.csv` holds numbers and neutral case ids alone. Required rows:
- 1-D exact-ratio cases, including one where `v / a` differs from `(v * a) / (a * a)` in the last bit;
- 2-D and 3-D projections;
- zero-axis, below-floor (with r kept) and non-finite rows, and a `valid=False` row;
- band assignment on an edge under both `closed` values;
- one Fieller case per shape.

The test recomputes every column within 1e-12, and checks the reason strings exactly. `tools/build_golden.py` is
deterministic: two runs give identical bytes, and the test checks that too.

## README

The README teaches the API in one example with origin "A", target "B" and point "C": an axis, a projection, bands
with labels the example invents (for example "near", "mid", "far"), a bootstrap over units with a seed, a percentile
interval and a band share. Then a short section per contract: precedence, `closed`, the two resample counts and the
Fieller shapes. Prose follows `/workspaces/Meta-Aging/AGENTS.md`, section "Prose": no em dashes and no middle dots.
Comments state intent in one line, with no banners.

## Boundaries

- Write only inside `/workspaces/Meta-Aging/01_modules/sc-reju-vector`, and do not touch `docs/`.
- No git commands that write (no add, commit, init, checkout or stash). No network, no pip install.
- Run tests with `cd /workspaces/Meta-Aging/01_modules/sc-reju-vector && PYTHONPATH=src /opt/venvs/base/bin/python -m pytest -q`.

## Acceptance (the orchestrator re-runs these)

1. `PYTHONPATH=src /opt/venvs/base/bin/python -m pytest -q` passes, with no skips.
2. `/opt/venvs/base/bin/python tools/build_golden.py` run twice leaves `cases.csv` unchanged (sha256 equal).
3. `rg -n -i -w 'young|old|age|aged|metr|rapa|rapamycin' src README.md` prints nothing, and
   `rg -n -i '\b(aging|rejuven|treatment|control|senescen|methionin)' src README.md` prints nothing.
4. `PYTHONPATH=src python -c "import screju; print(screju.__version__)"` prints 0.1.0.

## Reply

At most 40 lines: files created, test count, the golden row count by kind, any choice you made beyond this brief,
and any deviation.
