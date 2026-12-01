r"""Stage 10O: offline axial FVM convergence at fixed Nr and radial stretching.

Loads one or more saved Stage 10I NPZ+JSON files.  Reuses an existing 3x12
from the radial study and adds independently computed 4x12,6x12,8x12 runs.
Does not rerun the reactor. Unlike Stage 10M's radial-only runner, this
postprocessor deliberately allows different Nz, but requires identical Nr.

PowerShell (from methanation_reactor, one line):
 uv run python run_transient_stage10o.py --inputs "results\radial_stretched_10_12\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" "results\axial_refined\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" --nr 12 --output-dir "results\axial_convergence"
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from archive.legacy_scripts.run_transient_stage10m import FIELDS, _read_cases, _verify_common_conditions
from archive.legacy_scripts.run_transient_stage10n import _operator_from_saved_run
from src.models.reactor_2d.solvers.transient.conservative_restriction import (
    restricted_field_errors,
)
from src.models.reactor_2d.solvers.transient.wall_flux_diagnostics import (
    wall_flux_snapshot,
)
from src.models.reactor_2d.solvers.transient.axial_restriction import (
    axial_wall_flux_errors, radially_volume_averaged_axial_profile,
)


def _axial_cases(inputs, nr):
    """Collect one Nr across several Stage 10I studies; verify all conditions."""
    cases = [case for path in inputs for case in _read_cases(path)
             if case['Nr'] == nr]
    if len(cases) < 2:
        raise ValueError(f'Need at least two reactor grids with Nr={nr} in --inputs')
    first = cases[0]
    found = {}
    duplicates = []
    for case in cases:
        _verify_common_conditions(first, case)
        if not np.allclose(case['r_faces'], first['r_faces'], rtol=0, atol=1e-12):
            raise ValueError('An axial study must use the exact same radial FV faces')
        key = case['Nz']
        if key not in found:
            found[key] = case
            continue
        earlier = found[key]
        _verify_common_conditions(earlier, case)
        differences = {field: float(np.max(np.abs(earlier['fields'][field]
                                                  - case['fields'][field])))
                       for field in FIELDS}
        if max(differences.values()) > 1e-6:
            raise ValueError(f'Inconsistent repeated {case["label"]}: {differences}')
        duplicates.append({'level': case['label'],
                           'max_abs_field_differences': differences})
    unique = [found[nz] for nz in sorted(found)]
    if len(unique) < 2:
        raise ValueError(f'Need at least two distinct Nz levels with Nr={nr}')
    return unique, duplicates


def _conservative_comparison(coarse, fine, wall_coarse, wall_fine):
    projection = {
        'coarse_z_faces': coarse['z_faces'],
        'coarse_r_faces': coarse['r_faces'],
        'fine_z_faces': fine['z_faces'],
        'fine_r_faces': fine['r_faces'],
    }
    fields = {name: restricted_field_errors(coarse['fields'][name],
                                            fine['fields'][name], **projection)
              for name in FIELDS}
    wall_flux = axial_wall_flux_errors(
        wall_coarse['outward_heat_flux_W_m2'],
        wall_fine['outward_heat_flux_W_m2'],
        coarse_z_faces=coarse['z_faces'], fine_z_faces=fine['z_faces'],
        radius_m=float(coarse['r_faces'][-1]),
    )
    return {'fields': fields, 'wall_flux': wall_flux}


def _plot(directory, levels, comparisons, physical_time_s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    points = np.arange(len(comparisons))
    labels = [c['pair'] for c in comparisons]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), constrained_layout=True)
    for ax, field, unit in ((axes[0, 0], 'Ts_K', 'K'),
                            (axes[0, 1], 'C_CO2_mol_m3', 'mol/m³')):
        for norm, marker in (('L1', 'o-'), ('L2', 's-'), ('Linf', '^-')):
            y = [c['comparison']['fields'][field][norm] for c in comparisons]
            ax.plot(points, y, marker, label=norm)
        ax.set(xticks=points, xticklabels=labels, xlabel='Coarse -> finer Nz',
               ylabel=f'Volume-weighted error ({unit})',
               title=f'Conservative axial FV restriction: {field}')
        ax.legend()
    n_z = [x['Nz'] for x in levels]
    q = [x['wall']['wall_heat_loss_W'] for x in levels]
    axes[1, 0].plot(n_z, q, 'o-', color='tab:red')
    axes[1, 0].set(xlabel='Nz', ylabel='Integrated wall heat loss (W)',
                   title='Wall heat-transfer convergence')
    deficit = [x['endpoint'].get('CO2_fvm_boundary_deficit', np.nan) for x in levels]
    axes[1, 1].plot(n_z, deficit, 'o-', color='tab:purple')
    axes[1, 1].set(xlabel='Nz', ylabel='Instantaneous CO2 boundary deficit',
                   title='CO2 boundary deficit (not transient conversion)')
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle(f'Stage 10O | Axial convergence | t={physical_time_s:g} s')
    fig.savefig(directory/'stage10o_axial_convergence.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), constrained_layout=True)
    for row in levels:
        z = row['wall']['axial_z_m']
        axes[0].plot(z, row['Ts_radially_averaged_axial_K'], 'o-', label=row['level'])
        axes[1].plot(z, row['wall']['outward_heat_flux_W_m2'], 'o-', label=row['level'])
    axes[0].set(xlabel='z (m)', ylabel='Annulus-weighted Ts mean (K)',
                title='Native axial FV means (no reconstruction)')
    axes[1].set(xlabel='z (m)', ylabel='Outward wall heat flux (W/m²)',
                title='Native wall segment means (no reconstruction)')
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle(f'Stage 10O | Axial cell averages | t={physical_time_s:g} s')
    fig.savefig(directory/'stage10o_axial_profiles.png', dpi=160)
    plt.close(fig)


def run_stage10o(*, inputs, nr=12, output_dir='results/axial_convergence', plots=True):
    if type(nr) is not int or nr <= 1:
        raise ValueError('Require integer --nr >= 2')
    cases, duplicate_checks = _axial_cases(inputs, nr)
    levels = []
    for case in cases:
        wall = wall_flux_snapshot(case['fields']['Ts_K'],
                                  _operator_from_saved_run(case))
        if (wall['discrete_wall_energy_defect_W'] > 1e-9
                or wall['conduction_vs_robin_max_defect_W_m2'] > 1e-7):
            raise ArithmeticError(f'Wall energy inconsistency at {case["label"]}')
        levels.append({
            'level': case['label'], 'Nz': case['Nz'], 'Nr': case['Nr'],
            'source_npz': case['source_npz'], 'case_id': case['case_id'],
            'endpoint': case['settings'].get('endpoint', {}),
            'wall': wall,
            'Ts_radially_averaged_axial_K': [float(t) for t in
                radially_volume_averaged_axial_profile(case['fields']['Ts_K'],
                                                        case['r_faces'])],
        })
        print(f'{case["label"]}: wall heat loss={wall["wall_heat_loss_W"]:.6g} W; '
              f'Ts max={np.max(case["fields"]["Ts_K"]):.6f} K', flush=True)
    comparisons = []
    for i in range(len(cases)-1):
        cmp = _conservative_comparison(cases[i], cases[i+1],
                                       levels[i]['wall'], levels[i+1]['wall'])
        comparisons.append({'pair': f'{cases[i]["label"]} -> {cases[i+1]["label"]}',
                            'comparison': cmp})
        print(f'{cases[i]["label"]} -> {cases[i+1]["label"]}: '
              f'L2 Ts={cmp["fields"]["Ts_K"]["L2"]:.7g} K; '
              f'wall Q change={cmp["wall_flux"]["wall_power_absolute_difference_W"]:.7g} W',
              flush=True)
    response = {
        'model': 'stage10o_axial_fv_convergence',
        'physical_time_s': cases[0]['time_s'],
        'fixed_Nr': nr,
        'radial_stretch_power': cases[0]['metadata']['radial_stretch_power'],
        'sources': [str(path) for path in inputs],
        'reference_level': levels[-1]['level'],
        'repeated_case_consistency': duplicate_checks,
        'levels': levels, 'consecutive_comparisons': comparisons,
        'interpretation': (
            'Fixed Nr/radial faces, changing axial Nz. Finer FVM cell means '
            'are conservatively volume-averaged onto coarser axial control '
            'volumes; wall heat fluxes are independently projected with '
            'cylindrical wall-area weighting. No interpolation/extrapolation. '
            'Results are spatial differences at final physical time, not '
            'exact continuum errors. The instantaneous CO2 boundary deficit '
            'is not reaction conversion in a transient reactor.'),
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'stage10o_axial_convergence.json').write_text(
        json.dumps(response, indent=2, allow_nan=False), encoding='utf8')
    with (directory/'stage10o_axial_convergence.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['coarse', 'finer', 'field', 'L1', 'L2', 'Linf',
                         'projection_integral_defect_without_pi',
                         'wall_power_absolute_difference_W',
                         'wall_power_relative_difference', 'wall_flux_axial_L2_W_m2'])
        for entry in comparisons:
            cmp = entry['comparison']
            wc = cmp['wall_flux']
            for field, norms in cmp['fields'].items():
                writer.writerow([entry['pair'].split(' -> ')[0],
                                 entry['pair'].split(' -> ')[1], field,
                                 norms['L1'], norms['L2'], norms['Linf'],
                                 norms['projection_integral_defect_without_pi'],
                                 wc['wall_power_absolute_difference_W'],
                                 wc['wall_power_relative_difference'],
                                 wc['L2_W_m2']])
    if plots:
        _plot(directory, levels, comparisons, cases[0]['time_s'])
    print('Saved Stage 10O results to:', directory, flush=True)
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', required=True,
                        help='One or more saved Stage 10I NPZ files with paired JSON')
    parser.add_argument('--nr', type=int, default=12,
                        help='Fixed number of radial FV cells; default 12')
    parser.add_argument('--output-dir', default='results/axial_convergence')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    run_stage10o(inputs=args.inputs, nr=args.nr,
                 output_dir=args.output_dir, plots=not args.no_plots)


if __name__ == '__main__':
    main()
