# P02_14761_stage67_adapter: 14761-DM stage 67 computes position through screju

You are a worker: do this brief yourself, and name any sub-task worth handing off in your report.

Read with `rg` and `sed -n` ranges, one file per command. Required reading, whole:
- `/workspaces/Meta-Aging/14761-DM/02_analysis/helpers/footprint_physics/position.py`;
- `/workspaces/Meta-Aging/14761-DM/02_analysis/helpers/tests/test_footprint_physics_position.py`;
- `/workspaces/Meta-Aging/01_modules/sc-reju-vector/README.md`.

## Task

The arithmetic of `compute_treatment_position` and `compute_plane_position` moves onto screju. Stage 67 runs under
`/opt/venvs/base`, which is root-owned, so screju is not installed there yet. Every command in this brief sets
`PYTHONPATH=/workspaces/Meta-Aging/01_modules/sc-reju-vector/src`, and `position.py` imports `screju` as an installed
package. Do not add `sys.path` edits for it. The 14761 side becomes a thin adapter that
carries what only 14761 knows:
- the axis is aging, with Young as origin and Old as target;
- treatment arrives as Old minus T, so the displacement from Young is `v = aging - treatment`;
- the band edges and labels come from `footprint_physics.position` in config, and the function defaults stay as today;
- the reason vocabulary renames `degenerate_axis` to `no_aging_effect`;
- the reason precedence is 14761's own. It starts from `below_floor`, then `unmeasured` overwrites it, then
  `no_aging_effect` overwrites that. Compose it from `Projection.flags`, keeping today's exact semantics. Today's
  `no_aging_effect` requires a finite, valid aging. `unmeasured` covers every row without a finite r.
- the plane transform `(plane_scale * log10(U), D)`, with `U <= 0` unmeasured, stays in 14761.
  - `aging` on plane rows is `|A|`, which is `Projection.axis_norm`.
  - `treatment` is `|Old - T|`, computed in the adapter.
  - `offline_distance` is `|T - foot|`, which is `Projection.residual_norm`.
  - The `below_floor` check on the plane is against `|A|`.
- A screju row whose r overflows is `unmeasured` with r NaN, which matches today's `~finite_r`.

Keep every public name, signature and return shape in `position.py`. The builders (`build_*_positions`,
`load_position_spec`, `publish_treatment_positions`) stay unchanged apart from what the two compute functions need.
Remove the arithmetic that screju now does. Do not leave a second implementation behind a flag.

If screju lacks something the adapter needs, stop and report it. Do not edit screju.

## Boundaries

- Edit only `02_analysis/helpers/footprint_physics/position.py`, plus new tests in
  `02_analysis/helpers/tests/test_footprint_physics_position_screju.py`. Leave existing tests unchanged.
- No git writes in any repo. No installs, no network. Do not run stage 67's `publish_treatment_positions`, and write
  nothing under `03_results/`.
- Working directory: `/workspaces/Meta-Aging/14761-DM`.

## Acceptance (the orchestrator re-runs these)

1. `cd /workspaces/Meta-Aging/14761-DM && PYTHONPATH=/workspaces/Meta-Aging/01_modules/sc-reju-vector/src /opt/venvs/base/bin/python -m pytest -q 02_analysis/helpers/tests/test_footprint_physics_position.py 02_analysis/helpers/tests/test_footprint_physics_position_screju.py`
   passes.
2. With the same `PYTHONPATH`, the parity script `/tmp/claude-788715489/-workspaces-Meta-Aging/84115531-8583-4f78-8a9a-eac86c53b7a9/scratchpad/parity67.py`
   prints `PARITY OK`. It rebuilds all 7,737,754 rows in memory, about 60 s. It compares against today's build,
   saved before your change: every non-float column must be equal, every float column must match NaN for NaN, and
   every float column must agree within 1e-9. Bitwise equality is expected for `position_r` on scalar rows. Plane
   norms may differ in the last bit when screju computes them by another formula; report the max difference per column.
3. `rg -n "searchsorted|np.divide|/ a\b" 02_analysis/helpers/footprint_physics/position.py` shows no remaining
   projection or band arithmetic.

## Reply

At most 30 lines: the diff summary (lines removed and added), the parity output and any deviation.
