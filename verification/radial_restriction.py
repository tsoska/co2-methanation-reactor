r"""offline conservative restriction of saved Stage 10I reactor grids.

No BDF/kinetics rerun: reads the paired JSON and NPZ outputs of Stage 10I.

PowerShell example (run from the methanation_reactor root):
  uv run python run_transient_stage10m.py --inputs `
    "results\radial_stretched\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" `
    "results\radial_stretched_10_12\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" `
    --output-dir results\radial_restriction

This compares FV *volume means*. A restricted-grid difference is not an exact
continuum error; high-frequency/subcell differences can be averaged away.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.models.reactor_2d.solvers.transient.conservative_restriction import (
    restricted_field_errors,
)


FIELDS = {
    'Ts_K': 'Ts_final_K',
    'Tg_K': 'Tg_final_K',
    'C_CO2_mol_m3': 'C_CO2_final_mol_m3',
    'C_H2_mol_m3': 'C_H2_final_mol_m3',
    'C_CH4_mol_m3': 'C_CH4_final_mol_m3',
    'C_H2O_mol_m3': 'C_H2O_final_mol_m3',
    'C_N2_mol_m3': 'C_N2_final_mol_m3',
}


def _z_faces_from_centres(z_centres):
    """Stage 10I uses uniform axial FV cells; recover their exact faces."""
    z = np.asarray(z_centres, dtype=float)
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all() or z[0] <= 0:
        raise ValueError('Invalid saved axial FV cell centres')
    dz = 2. * z[0]
    expected = (np.arange(len(z)) + .5) * dz
    if not np.allclose(z, expected, atol=1e-10, rtol=1e-10):
        raise ValueError('Saved axial mesh is not uniform cell-centred; cannot infer faces')
    return np.linspace(0., len(z)*dz, len(z)+1)


def _read_cases(path):
    npz_path = Path(path)
    if npz_path.suffix.lower() != '.npz':
        raise ValueError('--inputs expects Stage 10I .npz files')
    json_path = npz_path.with_suffix('.json')
    metadata = json.loads(json_path.read_text(encoding='utf8'))
    if 'reactor' not in metadata.get('studies', {}):
        raise ValueError(f'No reactor-grid study in {json_path}')
    selected = metadata['studies']['reactor']['levels']
    with np.load(npz_path, allow_pickle=False) as arrays:
        result = []
        for row in selected:
            case_id = row['case_id']
            settings = metadata['runs'][case_id]
            def required(suffix):
                key = f'{case_id}_{suffix}'
                if key not in arrays:
                    raise ValueError(f'{npz_path} is missing {key}; use Stage 10L NPZ output')
                return np.asarray(arrays[key], dtype=float).copy()
            z = _z_faces_from_centres(required('z_m'))
            r = required('r_edges_m')
            values = {field: required(suffix) for field, suffix in FIELDS.items()}
            nz, nr = int(settings['Nz']), int(settings['Nr'])
            if any(x.shape != (nz, nr) or not np.isfinite(x).all()
                   for x in values.values()):
                raise ValueError(f'{case_id} has invalid final field shapes or values')
            if r.shape != (nr+1,) or not np.isfinite(r).all():
                raise ValueError(f'{case_id} has invalid saved radial FV edges')
            times = required('time_s')
            if times.ndim != 1 or not len(times):
                raise ValueError('Invalid saved physical times')
            result.append({
                'label': f'{nz}x{nr}', 'Nz': nz, 'Nr': nr,
                'source_npz': str(npz_path), 'case_id': case_id,
                'settings': settings, 'metadata': metadata,
                'time_s': float(times[-1]),
                'z_faces': z, 'r_faces': r, 'fields': values,
            })
    return result


def _verify_common_conditions(a, b):
    from copy import deepcopy
    ca = a['metadata'].get('base_configuration')
    cb = b['metadata'].get('base_configuration')
    if (ca is None) != (cb is None):
        raise ValueError('Cannot combine historical and configured convergence archives')
    if ca is not None:
        # Separate studies may start on different grids. But their physical
        # and non-varied temporal inputs must be identical to compare cases.
        ca, cb = deepcopy(ca), deepcopy(cb)
        for cfg in (ca, cb):
            cfg.pop('output', None)
            cfg['reactor'].pop('Nz', None)
            cfg['reactor'].pop('Nr', None)
            cfg['pellet'].pop('shells', None)
        if ca != cb:
            raise ValueError('Cannot compare different physical/temporal configurations')
    for key in ('film', 'inlet_flow_mode', 'radial_stretch_power', 't_end_s',
                'max_step_s', 'outlet_pressure_bar_override'):
        if a['metadata'].get(key) != b['metadata'].get(key):
            raise ValueError(f'Cannot compare mismatched Stage 10I settings: {key}')
    for key in ('pellet_shells', 'rtol', 'atol'):
        if a['settings'][key] != b['settings'][key]:
            raise ValueError(f'Cannot compare mismatched run settings: {key}')
    if not np.isclose(a['time_s'], b['time_s'], atol=1e-12, rtol=0):
        raise ValueError('The fields are not saved at the same physical time')
    for coord in ('z_faces', 'r_faces'):
        if not np.isclose(a[coord][-1], b[coord][-1], rtol=0, atol=1e-10):
            raise ValueError(f'Mismatched reactor geometry: {coord}')


def _compare(coarse, fine):
    _verify_common_conditions(coarse, fine)
    kwargs = {
        'coarse_z_faces': coarse['z_faces'],
        'coarse_r_faces': coarse['r_faces'],
        'fine_z_faces': fine['z_faces'],
        'fine_r_faces': fine['r_faces'],
    }
    return {field: restricted_field_errors(coarse['fields'][field],
                                           fine['fields'][field], **kwargs)
            for field in FIELDS}


def _distinct_cases(inputs):
    all_cases = [case for source in inputs for case in _read_cases(source)]
    if len(all_cases) < 2:
        raise ValueError('Need at least two distinct reactor grids')
    first = all_cases[0]
    unique = {}
    duplicate_checks = []
    for case in all_cases:
        _verify_common_conditions(first, case)
        key = case['Nz'], case['Nr']
        if key not in unique:
            unique[key] = case
            continue
        old = unique[key]
        _verify_common_conditions(old, case)
        errors = {name: float(np.max(np.abs(old['fields'][name] - case['fields'][name])))
                  for name in FIELDS}
        if max(errors.values()) > 1e-6:
            raise ValueError(f'Inconsistent repeated {case["label"]} case: {errors}')
        duplicate_checks.append({'level': case['label'],
                                 'max_abs_field_differences': errors})
    ordered = sorted(unique.values(), key=lambda a: (a['Nz']*a['Nr'], a['Nr']))
    if any(a['Nz'] != ordered[0]['Nz'] for a in ordered):
        raise ValueError('Stage 10M radial sweep requires fixed Nz in all inputs')
    return ordered, duplicate_checks


def _plot(output_path, comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    x = np.arange(len(comparisons))
    labels = [r['pair'] for r in comparisons]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, field, unit in ((axes[0], 'Ts_K', 'K'),
                            (axes[1], 'C_CO2_mol_m3', 'mol/m³')):
        for norm, style in (('L1', 'o-'), ('L2', 's-'), ('Linf', '^-')):
            y = [r['restricted_field_norms'][field][norm] for r in comparisons]
            ax.plot(x, y, style, label=norm)
        ax.set(xticks=x, xticklabels=labels,
               xlabel='Coarse → finer mesh', ylabel=f'Volume-weighted error ({unit})',
               title=f'Conservative FV restriction: {field}')
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle('Stage 10M | Final physical time | No interpolation')
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run_stage10m(*, inputs, output_dir='results/radial_restriction', plots=True):
    cases, repeated = _distinct_cases(inputs)
    comparisons = []
    for coarse, fine in zip(cases, cases[1:]):
        norms = _compare(coarse, fine)
        comparisons.append({
            'pair': f'{coarse["label"]} -> {fine["label"]}',
            'coarse_level': coarse['label'], 'finer_level': fine['label'],
            'restricted_field_norms': norms,
        })
        print(f'{coarse["label"]} -> {fine["label"]}: '
              f'L2 Ts={norms["Ts_K"]["L2"]:.8g} K; '
              f'L2 CO2={norms["C_CO2_mol_m3"]["L2"]:.8g} mol/m3', flush=True)
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    output = {
        'model': 'radial_restriction_conservative_fv_restriction',
        'input_npz_files': [str(Path(s)) for s in inputs],
        'physical_time_s': cases[0]['time_s'],
        'reactor_length_m': float(cases[0]['z_faces'][-1]),
        'reactor_radius_m': float(cases[0]['r_faces'][-1]),
        'radial_stretch_power': cases[0]['metadata']['radial_stretch_power'],
        'levels': [case['label'] for case in cases],
        'repeated_case_consistency': repeated,
        'comparisons': comparisons,
        'interpretation': (
            'Finer FV control-volume means are conservatively volume-averaged '
            'over each coarser cylindrical cell using exact axial and annular '
            'overlap volumes (pi*r^2 measure). L1/L2/Linf compare projected fine '
            'means to native coarse means, with cylindrical coarse-cell weighting. '
            'Not a continuum discretization error, not a temporal convergence '
            'study, and not a wall-flux or Robin-boundary validation. '
            'Restriction can hide subcell gradients; use with Stage 10J profiles '
            'and analytical Stage 10L benchmark.'),
    }
    (folder/'radial_convergence.json').write_text(
        json.dumps(output, indent=2, allow_nan=False), encoding='utf8')
    with (folder/'radial_convergence.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['coarse', 'finer', 'field', 'L1', 'L2', 'Linf',
                         'projection_integral_defect_without_pi'])
        for row in comparisons:
            for field, stats in row['restricted_field_norms'].items():
                writer.writerow([row['coarse_level'], row['finer_level'], field,
                                 stats['L1'], stats['L2'], stats['Linf'],
                                 stats['projection_integral_defect_without_pi']])
    if plots:
        _plot(folder/'radial_convergence.png', comparisons)
    print('Saved radial-convergence results to:', folder, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', required=True,
                        help='One or more saved Stage 10I .npz files; paired .json required')
    parser.add_argument('--output-dir', default='results/radial_restriction')
    parser.add_argument('--no-plots', action='store_true')
    options = parser.parse_args()
    run_stage10m(inputs=options.inputs, output_dir=options.output_dir,
                 plots=not options.no_plots)


if __name__ == '__main__':
    main()
