"""P03 parity: scsen positions against the saved spleen (stage 24) and lung (stage 62) position masters.

Prints PARITY OK when every layer holds within TOL with NaN and label patterns matched, else PARITY FAIL.
Layers:
  A  position_master over every row of both masters, from fits rebuilt out of the saved values masters
     (position_low, position_high and interval_status pass through from the saved master)
  B  fit_unit (estimates and Fieller) refit from the saved mouse summaries, for sen_score_mean and
     sen_score_frac_high at label_parent and label_fine
  C  _fieller against its frozen d77e5bb implementation on a grid that covers bounded, unbounded and
     degenerate cases
Reads saved tables only and writes nothing. Run with PYTHONPATH pointing at the sc-reju-vector src if needed.
"""
import itertools
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd

ROOT = '/workspaces/Meta-Aging/'
SCSEN = ROOT + '01_modules/sc-senescence'
sys.path.insert(0, SCSEN + '/src')
from scsen import atlas_model  # noqa: E402

TOL = 1e-9
BASELINE = 'd77e5bb'
KEY = ['readout', 'unit_id', 'label_level', 'label', 'contrast']
DATASETS = {
    '14616': dict(
        position='14616-DM/03_results/24_senescence_atlas/tables/24_treatment_position_master.parquet',
        values='14616-DM/03_results/24_senescence_atlas/tables/24_atlas_values_master.parquet',
        mice='14616-DM/03_results/21_senescence_mouse_level/tables/_overview/21_{level}_unit_summaries.tsv'),
    '14782': dict(
        position='14782-DM/03_results/60_senescence/62_senescence_atlas/tables/62_treatment_position_master.parquet',
        values='14782-DM/03_results/60_senescence/62_senescence_atlas/tables/62_atlas_values_master.parquet',
        mice='14782-DM/03_results/60_senescence/61_senescence_mouse_level/tables/_overview/61_{level}_unit_summaries.tsv'),
}
SCORE_READOUTS = {'sen_score_mean': 'mean', 'sen_score_frac_high': 'frac_high'}
failures = []


def check(label, new, old, numeric=True):
    new, old = np.asarray(new), np.asarray(old)
    if numeric:
        new, old = new.astype(float), old.astype(float)
        nan_bad = int((np.isnan(new) != np.isnan(old)).sum())
        both = ~np.isnan(new) & ~np.isnan(old)
        diff = float(np.max(np.abs(new[both] - old[both]))) if both.any() else 0.0
        ok = nan_bad == 0 and diff <= TOL
        print(f'  {label:<44} n={len(new):>6} max|diff|={diff:.2e} nan_mismatch={nan_bad} {"ok" if ok else "FAIL"}')
    else:
        norm = lambda x: np.array([None if v is None or (isinstance(v, float) and np.isnan(v)) else v for v in x], dtype=object)
        bad = int((norm(new) != norm(old)).sum())
        ok = bad == 0
        print(f'  {label:<44} n={len(new):>6} mismatch={bad} {"ok" if ok else "FAIL"}')
    if not ok:
        failures.append(label)


def layer_a(ds, cfg):
    saved = pd.read_parquet(ROOT + cfg['position'])
    v = pd.read_parquet(ROOT + cfg['values'])
    v = v[v['mode'].eq('delta')].copy()
    # values carry the fit on its standardized scale: the floor reads value/se, and r is scale-free;
    # aggregate display rows carry a value but no se, so they rebuild as unmeasured
    v['estimate'] = v['value'].where(np.isfinite(v['se']))
    passthrough = saved.set_index(KEY)[['position_low', 'position_high', 'interval_status']]
    fits = v[['readout', 'unit', 'unit_id', 'label_level', 'label', 'column', 'estimate', 'se']].assign(mode='delta')
    fits = fits.join(passthrough, on=['readout', 'unit_id', 'label_level', 'label', 'column'])
    keep = fits['column'].eq('aging') | fits.set_index(['readout', 'unit_id', 'label_level', 'label', 'column']).index.isin(passthrough.index)
    new = atlas_model.position_master(fits[keep].reset_index(drop=True), atlas_model.AtlasOptions(quantities={}))
    new = new.set_index(KEY).reindex(saved.set_index(KEY).index)
    old = saved.set_index(KEY)
    print(f'{ds} layer A: position_master over {len(old):,} rows ({int(new["position_r"].index.duplicated().sum())} duplicate keys)')
    check(f'{ds} A position_r', new['position_r'], old['position_r'])
    for column in ('position_band', 'position_reason', 'position_floor_unit', 'interval_status'):
        check(f'{ds} A {column}', new[column], old[column], numeric=False)
    for column in ('position_floor', 'position_low', 'position_high'):
        check(f'{ds} A {column}', new[column], old[column])


def layer_b(ds, cfg):
    saved = pd.read_parquet(ROOT + cfg['position']).set_index(KEY)
    rows = []
    for level in ('label_parent', 'label_fine'):
        mice = pd.read_csv(ROOT + cfg['mice'].format(level=level), sep='\t')
        for readout, column in SCORE_READOUTS.items():
            units = set(saved.xs((readout, level), level=('readout', 'label_level')).index.get_level_values('unit_id'))
            block_all = mice[mice['score'].isin(units)].rename(columns={column: 'value'})
            for (unit, label), block in block_all.groupby(['score', 'cell_type']):
                fit = atlas_model.fit_unit(block[['mouse', 'condition', 'pool', 'value']].dropna(subset=['value']))
                a = fit['columns'].get('aging', {}).get('estimate', np.nan)
                for contrast in ('metr', 'rapa', 'rapa_metr'):
                    key = (readout, unit, level, label, contrast)
                    if key not in saved.index:
                        continue
                    col = fit['columns'].get(contrast, {})
                    t = col.get('estimate', np.nan)
                    r = (a - t) / a if np.isfinite(a) and np.isfinite(t) and a != 0 else np.nan
                    rows.append(dict(zip(KEY, key), r=r, low=col.get('position_low', np.nan),
                                     high=col.get('position_high', np.nan), status=col.get('interval_status')))
    new = pd.DataFrame(rows).set_index(KEY)
    old = saved.loc[new.index]
    print(f'{ds} layer B: fit_unit refit of {len(new):,} score rows')
    check(f'{ds} B position_r', new['r'], old['position_r'])
    check(f'{ds} B position_low', new['low'], old['position_low'])
    check(f'{ds} B position_high', new['high'], old['position_high'])
    check(f'{ds} B interval_status', new['status'], old['interval_status'], numeric=False)


def frozen_fieller():
    source = subprocess.run(['git', '-C', SCSEN, 'show', f'{BASELINE}:src/scsen/atlas_model.py'],
                            capture_output=True, text=True, check=True).stdout
    start = source.index('def _fieller(')
    end = source.index('\ndef ', start + 1)
    namespace = {'np': np}
    exec(textwrap.dedent(source[start:end]), namespace)
    return namespace['_fieller']


def layer_c():
    old_fieller = frozen_fieller()
    grid = [-3.0, -1.0, -1e-3, 0.0, 1e-3, 0.5, 2.0]
    variances = [0.0, 1e-4, 0.25, 4.0]
    covariances = [-0.5, 0.0, 0.5]
    rng = np.random.default_rng(3)
    cases = list(itertools.product(grid, grid, variances, variances, covariances, [1.959963984540054, 2.776445105197799]))
    cases += [tuple(x) for x in np.column_stack([rng.normal(size=(2000, 2)), rng.gamma(1.0, 0.3, size=(2000, 2)),
                                                 rng.normal(0, 0.1, size=2000), np.full(2000, 2.0)])]
    new = [atlas_model._fieller(*c) for c in cases]
    old = [old_fieller(*c) for c in cases]
    print(f'layer C: _fieller against {BASELINE} on {len(cases):,} cases')
    check('C low', [n[0] for n in new], [o[0] for o in old])
    check('C high', [n[1] for n in new], [o[1] for o in old])
    check('C status', [n[2] for n in new], [o[2] for o in old], numeric=False)


def main():
    for ds, cfg in DATASETS.items():
        layer_a(ds, cfg)
        layer_b(ds, cfg)
    layer_c()
    print('PARITY OK' if not failures else f'PARITY FAIL: {", ".join(failures)}')
    sys.exit(0 if not failures else 1)


if __name__ == '__main__':
    main()
