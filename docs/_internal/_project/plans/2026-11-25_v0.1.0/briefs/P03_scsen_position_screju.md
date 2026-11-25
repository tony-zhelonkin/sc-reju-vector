# P03_scsen_position_screju: sc-senescence computes position and Fieller bounds through screju

You are a worker: do this brief yourself, and name any sub-task worth handing off in your report.

Read with `rg` and `sed -n` ranges, one file per command. Read these whole:
- `/workspaces/Meta-Aging/01_modules/sc-reju-vector/README.md`;
- `/workspaces/Meta-Aging/01_modules/sc-senescence/src/scsen/atlas_model.py`.

## Task

Move the position arithmetic of `scsen.atlas_model` onto screju. screju is importable with
`PYTHONPATH=/workspaces/Meta-Aging/01_modules/sc-reju-vector/src`. sc-senescence is installed editable in
`/opt/venvs/base`.

- `_fieller(a, b, vaa, vbb, vab, crit)` calls `screju.fieller_interval(a, b, vaa, vbb, vab, crit)`.
  - `bounded` keeps lo and hi.
  - screju's `exclusive` and `unbounded` both become scsen's `unbounded`, with lo and hi NaN, as today.
  - The scalar call shape and return tuple of `_fieller` stay as they are.
- `position_master` computes r through `screju.project` on a one-dimensional axis: the axis is the aging estimate,
  the point is `aging - treatment`, and the floor is `opts.position_floor_t` with `magnitude` set to the aging
  t statistic (estimate over se).
  - The band comes from `screju.Bands(opts.band_edges, opts.bands)`.
  - Reasons map `unmeasured` to `unmeasured`, `degenerate_axis` to `no_aging_effect` and `below_floor` to
    `below_floor`.
  - Today's precedence (`np.select` order: unmeasured, no_aging_effect, below_floor) is screju's package order, so
    `Projection.reason` renamed is enough.
  - Check one subtle case and state it: today `below_floor` applies whenever |t| < floor on a measured row with
    nonzero aging. screju applies it only where r is finite. The two agree unless r overflows, which screju
    reports as `unmeasured`.
- Keep every output column, dtype and order of `position_master`, and every public name.
- The viz stages of 14616 (stage 24) and 14782 (stage 62) refuse to run when config `senescence.scsen_version` differs
  from `scsen.__version__`. The orchestrator bumps both dataset configs. Do not edit any dataset repo.
- Add `screju` (as `sc-reju-vector`) to `dependencies` in `pyproject.toml`. Add a `CHANGELOG.md` entry under
  `## 0.6.0` and set `version = "0.6.0"`.

If screju lacks something, stop and report it. Do not edit screju.

## Parity grader

meta-aging-78 supplies the parity grader and the list of callers (stage 24 in 14616-DM, stage 62 in 14782-DM).
The grader is `/workspaces/Meta-Aging/01_modules/sc-reju-vector/docs/_internal/_project/plans/2026-11-25_v0.1.0/grader/p03_parity.py`. It runs in about 11 s, reads saved tables only, and prints PARITY OK on today's tree. It calls `atlas_model.position_master(fits, AtlasOptions(quantities={}))`, `atlas_model.fit_unit(block)` and `atlas_model._fieller(a, b, vaa, vbb, vab, crit)`. Keep those three signatures. Layer C compares `_fieller` with the frozen d77e5bb source on 6,704 cases and is a hard gate: both lead <= 0 and disc < 0 must return `(nan, nan, "unbounded")`. The grader compares against the saved masters:
- `14616-DM/03_results/24_senescence_atlas/tables/24_treatment_position_master.parquet`;
- `14782-DM/03_results/60_senescence/62_senescence_atlas/tables/62_treatment_position_master.parquet`.

It prints `PARITY OK` when every non-float column is equal, NaN patterns match, and every float column agrees within 1e-9.

## Boundaries

- Edit only `src/scsen/atlas_model.py`, `src/scsen/__init__.py` (the version string), `pyproject.toml`, `CHANGELOG.md` and new tests under `tests/` in
  `/workspaces/Meta-Aging/01_modules/sc-senescence`.
- No git writes in any repo. No installs, no network. No bootstrap or resampling compute. Write nothing under any
  `03_results/`.

## Acceptance (the orchestrator re-runs these)

1. `cd /workspaces/Meta-Aging/01_modules/sc-senescence && PYTHONPATH=/workspaces/Meta-Aging/01_modules/sc-reju-vector/src /opt/venvs/base/bin/python -m pytest -q`
   passes with today's test count plus yours. Before your change it is 86 passed.
2. The grader prints `PARITY OK` with the same `PYTHONPATH`.
3. `rg -n "searchsorted|np.sqrt\(disc|disc =" src/scsen/atlas_model.py` prints nothing.

## Reply

At most 30 lines: the diff summary, the test count, the parity output, and any deviation.
