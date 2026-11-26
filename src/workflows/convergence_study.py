"""Independent spatial, pellet and time tolerance numerical convergence studies.

No new reactor physics. One baseline run is cached across three sweeps.
Individual axes can be run to limit runtime, and grids may be non-square.

PowerShell examples (from methanation_reactor root):
  uv run python run_transient_stage10i.py --film --t-end 0.1
  uv run python run_transient_stage10i.py --film --t-end 1 --outputs 61
  uv run python run_transient_stage10i.py --studies reactor --reactor-grids 3x3,4x3,5x3
  uv run python run_transient_stage10i.py --studies reactor --reactor-grids 3x3,3x4,3x5
  uv run python run_transient_stage10i.py --studies pellet,time --film

Important: a finest-grid *surrogate reference* is not an exact continuum
solution. Small differences do not independently validate the physics.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.workflows.transient_simulation import _run
from src.models.reactor_2d.solvers.transient.grid_error_metrics import (
    endpoint_reactor_metrics, solution_field_errors,
)


_MEASURES = (
    'Tg_max_K', 'Ts_max_K', 'rate_max_mol_m3cat_s',
    'CO2_fvm_boundary_deficit', 'CO2_reaction_fraction',
    'CO2_inventory_fraction', 'CO2_outlet_fvm_mol_s',
    'CO2_inventory_mol', 'inlet_pressure_bar',
)


def _parse_grids(value):
    if isinstance(value, str):
        pieces = [p.strip().lower() for p in value.split(',')]
        try:
            grids = [tuple(int(v) for v in p.split('x')) for p in pieces]
        except ValueError as exc:
            raise ValueError('Use --reactor-grids 3x3,4x4,5x5') from exc
    else:
        grids = [tuple(pair) for pair in value]
    if not grids or any(len(pair) != 2 or any(type(n) is not int or not 2 <= n <= 64
                                              for n in pair) for pair in grids):
        raise ValueError('Each reactor grid must be a pair of integers 2..64')
    sizes = [z*r for z, r in grids]
    if any(b <= a for a, b in zip(sizes, sizes[1:])):
        raise ValueError('Supply reactor grids in increasing cell-count order')
    return grids


def _parse_shells(value):
    shells = ([int(v.strip()) for v in value.split(',')] if isinstance(value, str)
              else list(value))
    if (not shells or any(type(n) is not int or not 2 <= n <= 40 for n in shells)
            or any(b <= a for a, b in zip(shells, shells[1:]))):
        raise ValueError('Pellet shells must increase strictly and lie between 2 and 40')
    return shells


def _parse_factors(value):
    factors = ([float(v.strip()) for v in value.split(',')]
               if isinstance(value, str) else [float(x) for x in value])
    if (not factors or not np.isclose(factors[0], 1., rtol=0., atol=1e-12)
            or any(not np.isfinite(x) or not 0.000001 <= x <= 1 for x in factors)
            or any(b >= a for a, b in zip(factors, factors[1:]))):
        raise ValueError('Tolerance factors must start at 1 and decrease: 1,0.3,0.1')
    return factors


def _parse_studies(value):
    studies = ([s.strip().lower() for s in value.split(',')]
               if isinstance(value, str) else list(value))
    if studies == ['all']:
        studies = ['reactor', 'pellet', 'time']
    if not studies or any(study not in ('reactor', 'pellet', 'time') for study in studies):
        raise ValueError('Studies must be reactor,pellet,time or all')
    if len(studies) != len(set(studies)):
        raise ValueError('Repeated study is not allowed')
    return studies


def _scalar_differences(a, b):
    """Signed endpoint changes and absolute errors; b is finer reference."""
    return {key: {'signed': float(a[key] - b[key]),
                  'abs': float(abs(a[key] - b[key]))}
            for key in _MEASURES}


def _compare(case_a, case_b):
    ma, ra = case_a['model'], case_a['result']
    mb, rb = case_b['model'], case_b['result']
    return {
        'endpoint': _scalar_differences(case_a['metrics'], case_b['metrics']),
        'field_volume_weighted_norms': solution_field_errors(ma, ra, mb, rb),
    }


def _save_plots(stem, studies):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    filenames = []
    for study, info in studies.items():
        levels = info['levels']
        if len(levels) < 2:
            continue
        x = np.arange(len(levels))
        labels = [row['label'] for row in levels]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        chart_data = (
            ('Ts_max_K', 'Maximum solid temperature (K)'),
            ('CO2_fvm_boundary_deficit', 'Instantaneous CO2 FV boundary deficit'),
            ('rate_max_mol_m3cat_s', 'Maximum pellet rate (mol/m3cat/s)'),
        )
        for ax, (key, title) in zip(axes.flat, chart_data):
            y = [row['endpoint'][key] for row in levels]
            ax.plot(x, y, 'o-', linewidth=1.5)
            ax.set(ylabel=title)
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
        ax = axes[1, 1]
        ts_error = [row['difference_to_finest']['field_volume_weighted_norms']['Ts_K']['L2']
                    if row['difference_to_finest'] is not None else np.nan
                    for row in levels]
        c_error = [row['difference_to_finest']['field_volume_weighted_norms']['C_CO2_mol_m3']['L2']
                   if row['difference_to_finest'] is not None else np.nan
                   for row in levels]
        ax.semilogy(x, ts_error, 'o-', color='tab:blue')
        ax.set(ylabel='Ts volume L2 (K)')
        other_axis = ax.twinx()
        other_axis.semilogy(x, c_error, 's--', color='tab:orange')
        other_axis.set(ylabel='CO2 volume L2 (mol/m3)', xticks=x, xticklabels=labels)
        for axis in axes.flat:
            axis.set(xlabel='Refinement level', xticks=x, xticklabels=labels)
            axis.grid(alpha=.2)
        fig.suptitle(f'Numerical convergence: {study} refinement (other controls held fixed)')
        path = str(stem) + f'_{study}_convergence.png'
        fig.savefig(path, dpi=160)
        plt.close(fig)
        filenames.append(path)
    return filenames


def run_stage10i(*, reactor_grids='3x3,4x4,5x5', pellet_shells='4,6,8',
                 tolerance_factors='1,0.3,0.1', studies='all',
                 film=False, inlet_flow_mode='fixed_molar_flow',
                 t_end=.1, outputs=31, rtol=1e-5, atol=1e-7,
                 max_step=None, outlet_pressure_bar=None,
                 output_dir='results', plots=True, radial_stretch_power=1.0):
    grids = _parse_grids(reactor_grids)
    shells = _parse_shells(pellet_shells)
    factors = _parse_factors(tolerance_factors)
    selected = _parse_studies(studies)
    if inlet_flow_mode not in ('fixed_molar_flow', 'fixed_pressure'):
        raise ValueError('Unknown inlet_flow_mode')
    if not np.isfinite(radial_stretch_power) or not 1 <= radial_stretch_power <= 4:
        raise ValueError('radial_stretch_power must lie in [1,4]')
    if not (np.isfinite(t_end) and t_end > 0 and outputs >= 2 and
            np.isfinite(rtol) and 0 < rtol < 1 and np.isfinite(atol) and atol > 0):
        raise ValueError('Need positive physical time and valid BDF tolerances/outputs')
    if max_step is not None and not (np.isfinite(max_step) and max_step > 0):
        raise ValueError('max_step must be positive or None')
    if outlet_pressure_bar is not None and not (np.isfinite(outlet_pressure_bar)
                                                 and 0 < outlet_pressure_bar < 20):
        raise ValueError('Require outlet_pressure_bar between 0 and 20')
    # Single-level studies are also valid for a standalone transient run.
    # No cross-grid errors/plots are generated in that case; output arrays
    # and endpoint diagnostics are still exported to JSON/CSV/NPZ.

    # Cache the common baseline, including costly converged transient histories.
    # A case uses exactly the same time outputs and inlet/outlet BC assumptions.
    baseline = (grids[0][0], grids[0][1], shells[0], float(rtol), float(atol))
    store = {}
    case_number = 0
    def get_case(spec):
        nonlocal case_number
        if spec in store:
            return store[spec]
        nz, nr, n_pellet, current_rtol, current_atol = spec
        name = f'case_{case_number:03d}'
        case_number += 1
        print(f'[{name}] BDF: {nz}x{nr}, pellet={n_pellet}, film={film}, '
              f'rtol={current_rtol:.3g}, atol={current_atol:.3g}, '
              f'physical time={t_end:g}s', flush=True)
        model, result, elapsed = _run(
            grid=nz, nz=nz, nr=nr, nr_pellet=n_pellet, film=film,
            fast_kinetics=True, fast_jacobian=True, warm_start=True,
            inlet_flow_mode=inlet_flow_mode,
            radial_stretch_power=float(radial_stretch_power),
            outlet_pressure_Pa=(None if outlet_pressure_bar is None else
                                float(outlet_pressure_bar * 1e5)),
            t_end_s=float(t_end), n_time_outputs=int(outputs),
            max_step_s=max_step, time_rtol=current_rtol, time_atol=current_atol)
        metrics = endpoint_reactor_metrics(model, result)
        record = {
            'case_id': name, 'spec': spec, 'model': model, 'result': result,
            'wall_seconds': float(elapsed), 'nfev': int(result.nfev),
            'metrics': metrics,
        }
        store[spec] = record
        print(f'[{name}] completed: wall={elapsed:.2f}s, nfev={result.nfev}, '
              f'Ts_max={metrics["Ts_max_K"]:.6f}K, '
              f'CO2 boundary deficit={metrics["CO2_fvm_boundary_deficit"]:.6f}, '
              f'species defect={metrics["species_budget_max_defect_mol_s"]:.2e}mol/s',
              flush=True)
        return record

    get_case(baseline)
    groups = {}
    for study in selected:
        if study == 'reactor':
            cases = [get_case((z, r, shells[0], float(rtol), float(atol)))
                     for z, r in grids]
            labels = [f'{z}x{r}' for z, r in grids]
        elif study == 'pellet':
            cases = [get_case((grids[0][0], grids[0][1], p, float(rtol), float(atol)))
                     for p in shells]
            labels = [str(p) for p in shells]
        else:
            cases = [get_case((grids[0][0], grids[0][1], shells[0],
                               float(rtol * factor), float(atol * factor)))
                     for factor in factors]
            labels = [f'{factor:g}x' for factor in factors]
        finest = cases[-1]
        levels = []
        for index, (label, case) in enumerate(zip(labels, cases)):
            levels.append({
                'label': label, 'case_id': case['case_id'],
                'endpoint': case['metrics'],
                'difference_to_finest': (_compare(case, finest)
                                         if index != len(cases)-1 else None),
                'difference_to_next_finer': (_compare(case, cases[index+1])
                                             if index < len(cases)-1 else None),
            })
        groups[study] = {
            'reference_case_id': finest['case_id'],
            'reference_interpretation': 'Finest *tested* level, not an exact solution',
            'levels': levels,
        }

    runs = {}
    arrays = {}
    for case in store.values():
        name = case['case_id']
        nz, nr, n_shell, r, a = case['spec']
        result = case['result']
        runs[name] = {
            'Nz': nz, 'Nr': nr, 'pellet_shells': n_shell,
            'rtol': r, 'atol': a,
            'wall_seconds': case['wall_seconds'], 'BDF_nfev': case['nfev'],
            'endpoint': case['metrics'],
        }
        arrays[f'{name}_time_s'] = result.t_s
        arrays[f'{name}_z_m'] = result.z_m
        arrays[f'{name}_r_m'] = result.r_m
        arrays[f'{name}_r_edges_m'] = case['model'].radial_grid.edges
        arrays[f'{name}_Tg_max_K'] = np.max(result.temperature_K, axis=(1,2))
        arrays[f'{name}_Ts_max_K'] = np.max(result.solid_temperature_K, axis=(1,2))
        arrays[f'{name}_Tg_final_K'] = result.temperature_K[-1]
        arrays[f'{name}_Ts_final_K'] = result.solid_temperature_K[-1]
        for species in case['model'].species_order:
            arrays[f'{name}_C_{species}_final_mol_m3'] = result.concentration_mol_m3[species][-1]

    response = {
        'model': 'stage10i_numerical_convergence',
        'inlet_flow_mode': inlet_flow_mode,
        'radial_stretch_power': float(radial_stretch_power),
        'film': bool(film), 't_end_s': float(t_end),
        'outputs': int(outputs), 'max_step_s': max_step,
        'outlet_pressure_bar_override': outlet_pressure_bar,
        'baseline_case_id': store[baseline]['case_id'],
        'studies': groups, 'runs': runs,
        'interpretation': (
            'Distances to the finest *tested* level are NOT certified discretization '
            'errors. Cross-grid field norms integrate piecewise-constant fields '
            'with cylindrical cell-volume weighting on a common face refinement. '
            'Output count controls saved times, NOT internal adaptive BDF steps. '
            'The three sweeps change one resolution mechanism at a time.'),
        'limitations': (
            'No experimental kinetics validation, no rigorous asymptotic-order '
            'estimate, and no guarantee that the finest level is close to the '
            'continuum limit. Transient pellets remain quasi-steady/isothermal; '
            'bed flow uses quasi-steady Ergun and radially averaged EOS. '
            'Check differences between successive levels and increase refinements.'),
    }
    tag = f'{t_end:g}'.replace('.', 'p').replace('+', '').replace('-', 'm')
    stem = Path(output_dir) / (
        f'convergence_{"film" if film else "nofilm"}_{inlet_flow_mode}_t{tag}s'
        + ('' if radial_stretch_power == 1.0 else f'_radial_p{radial_stretch_power:g}'.replace('.', 'p')))
    stem.parent.mkdir(parents=True, exist_ok=True)
    Path(str(stem) + '.json').write_text(json.dumps(response, indent=2, allow_nan=False),
                                        encoding='utf8')
    np.savez_compressed(str(stem) + '.npz', **arrays)

    with Path(str(stem) + '.csv').open('w', newline='', encoding='utf8') as handle:
        keys = ['study', 'level', 'case_id', 'Nz', 'Nr', 'pellet_shells', 'rtol', 'atol',
                'wall_seconds', 'BDF_nfev', 'Ts_max_K', 'Tg_max_K',
                'CO2_fvm_boundary_deficit', 'rate_max_mol_m3cat_s',
                'species_budget_max_defect_mol_s', 'energy_budget_defect_W',
                'abs_dTs_max_to_finest_K', 'abs_dCO2_deficit_to_finest',
                'Ts_field_L2_to_finest_K', 'CO2_field_L2_to_finest_mol_m3']
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for study, info in groups.items():
            for level in info['levels']:
                run = runs[level['case_id']]
                metric = level['endpoint']
                diff = level['difference_to_finest']
                row = {
                    'study': study, 'level': level['label'], 'case_id': level['case_id'],
                    'Nz': run['Nz'], 'Nr': run['Nr'],
                    'pellet_shells': run['pellet_shells'],
                    'rtol': run['rtol'], 'atol': run['atol'],
                    'wall_seconds': run['wall_seconds'], 'BDF_nfev': run['BDF_nfev'],
                    'Ts_max_K': metric['Ts_max_K'], 'Tg_max_K': metric['Tg_max_K'],
                    'CO2_fvm_boundary_deficit': metric['CO2_fvm_boundary_deficit'],
                    'rate_max_mol_m3cat_s': metric['rate_max_mol_m3cat_s'],
                    'species_budget_max_defect_mol_s': metric['species_budget_max_defect_mol_s'],
                    'energy_budget_defect_W': metric['energy_budget_defect_W'],
                }
                if diff is not None:
                    row.update({
                        'abs_dTs_max_to_finest_K': diff['endpoint']['Ts_max_K']['abs'],
                        'abs_dCO2_deficit_to_finest':
                            diff['endpoint']['CO2_fvm_boundary_deficit']['abs'],
                        'Ts_field_L2_to_finest_K':
                            diff['field_volume_weighted_norms']['Ts_K']['L2'],
                        'CO2_field_L2_to_finest_mol_m3':
                            diff['field_volume_weighted_norms']['C_CO2_mol_m3']['L2'],
                    })
                writer.writerow(row)
    from src.postprocessing.excel_export import write_csv_workbook
    study_xlsx = write_csv_workbook(str(stem) + '.csv')
    png_files = _save_plots(stem, groups) if plots else []
    print('Saved:', str(stem) + '.json', str(stem) + '.csv',
          str(stem) + '.npz', str(study_xlsx), flush=True)
    if plots:
        print('Plots:', *png_files, flush=True)
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reactor-grids', default='3x3,4x4,5x5',
                        help='Increasing grids; for axial only: 3x3,4x3,5x3')
    parser.add_argument('--pellet-shells', default='4,6,8')
    parser.add_argument('--tolerance-factors', default='1,0.3,0.1',
                        help='Multipliers applied to both baseline rtol and atol')
    parser.add_argument('--studies', default='all',
                        help='all, reactor, pellet, time, or a comma-separated subset')
    parser.add_argument('--film', action='store_true')
    parser.add_argument('--inlet-flow-mode', default='fixed_molar_flow',
                        choices=['fixed_molar_flow', 'fixed_pressure'])
    parser.add_argument('--t-end', type=float, default=.1)
    parser.add_argument('--outputs', type=int, default=31)
    parser.add_argument('--rtol', type=float, default=1e-5)
    parser.add_argument('--atol', type=float, default=1e-7)
    parser.add_argument('--max-step', type=float, default=None)
    parser.add_argument('--outlet-pressure-bar', type=float, default=None)
    parser.add_argument('--radial-stretch-power', type=float, default=1.0,
                        help='Stage 10L: 1=uniform; >1 clusters FV cells near wall')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--no-plots', action='store_true')
    arguments = parser.parse_args()
    run_stage10i(reactor_grids=arguments.reactor_grids,
                 pellet_shells=arguments.pellet_shells,
                 tolerance_factors=arguments.tolerance_factors,
                 studies=arguments.studies, film=arguments.film,
                 inlet_flow_mode=arguments.inlet_flow_mode, t_end=arguments.t_end,
                 outputs=arguments.outputs, rtol=arguments.rtol, atol=arguments.atol,
                 max_step=arguments.max_step,
                 outlet_pressure_bar=arguments.outlet_pressure_bar,
                 radial_stretch_power=arguments.radial_stretch_power,
                 output_dir=arguments.output_dir, plots=not arguments.no_plots)


if __name__ == '__main__':
    main()
