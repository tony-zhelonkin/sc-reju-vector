# sc-reju-vector v0.2.0: the member-set reading

Orchestration: umbrella `docs/_internal/_project/plans/2026-11-25_taa-programme/00_INDEX.md`, checkpoint C4. The set
reading feeds Taa step 76 (gate G5). screju stays agnostic; the vocabulary test now also covers `docs/*.md`.

| phase | unit | implementer | acceptance |
|-------|------|-------------|------------|
| 01 | `project_set`, resampling recipes, consumer contract, set golden cases, version 0.2.0 | codex gpt-6.2-sol, medium (`briefs/P01_set_reading.md`) | tests green; one member equals the scalar reading bitwise; golden adds rows only and rebuilds byte-stable; `axis.py` unchanged |

## Decisions

- **`project_set` is a function, not documentation alone.** `project` treats any non-finite coordinate as an
  unmeasured row, and it has no per-member floor. A set reading needs both: a missing member leaves the sums and is
  reported, and a weak member stays in the sums and is flagged.
- **Weights scale the columns by their square root and call `project`**, so one formula serves weighted and
  unweighted sets. Norms and cosine are then on the weighted inner product, while residual vectors stay in the
  caller's coordinates.
- **Reason precedence:** `unmeasured`, `degenerate_axis`, `below_floor`, `missing_member`, `weak_member`. The first
  three keep their 0.1.0 meaning.
- **Resampling by unit, by member and by observation are recipes on `Resampler`**, shown in the README and executed
  by `tests/test_recipes.py`. No new class was needed.

## Run record, 25 November

Accepted from disk by re-running:
- `pytest -q`: 61 passed at 9965113, 94 passed after.
- The golden builder `--stdout` equals `src/screju/golden/cases.csv`. Six rows were added and none were changed.
  sha256 went from `c7177f4d…` to `73602d7c5c13a7339c9b8a6ecc6ec75ea0bed4a302c007e14e7c91d004da842f`.
- `git diff -- src/screju/axis.py` is empty.
- The worked example in `docs/consumer_gene_sets.md` runs and is tested.

Consumers on 0.2.0, with `PYTHONPATH` pointing at this tree:
- **14761 stage 67:** the in-memory rebuild against the pre-screju baseline prints PARITY OK. `position_r` is
  bitwise-equal. `aging` and `offline_distance` differ by at most 2.2e-16, the same as on 0.1.0.
- **sc-senescence P03 grader:** PARITY OK, with Fieller layer C exact on 6,704 cases.
- **sc-senescence suite:** 98 passed, including the hallmark draft tests.
- **14616 atlas viz guard:** 3 passed.
- **14782 pin:** config `scsen_version` 0.6.1 equals the live scsen.

Owner step, root install into the base venv (from the host):

```bash
docker exec -u root <container> /opt/venvs/base/bin/pip install -e /workspaces/Meta-Aging/01_modules/sc-reju-vector polars
```
