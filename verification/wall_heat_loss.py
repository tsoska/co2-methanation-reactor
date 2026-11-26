r"""wall-heat-flux convergence from previously saved Stage 10I runs.

No BDF reactor reruns. Rebuilds the cheap production FV operator to use the
same wall Robin coefficient as the full two-temperature simulation.

PowerShell (one line):
  uv run python run_transient_stage10n.py --inputs "results\radial_stretched\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" "results\radial_stretched_10_12\stage10i_film_fixed_molar_flow_t0p1s_radial_p2.npz" --output-dir results\wall_flux_convergence
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.workflows.reactor_factory import build_reactor as build, options_from_config
from verification.radial_restriction import _distinct_cases
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import (
    TwoTemperatureErgunEOSSpatialRHS,
)
from src.models.reactor_2d.solvers.transient.wall_flux_diagnostics import (
    compare_wall_flux, wall_flux_snapshot,
)


_ORIGINAL_WALL_BASELINE = {'h_wall_W_m2_K': 350.,
                           'wall_temperature_K': 500.,
                           'radial_solid_conductivity_W_m_K': .55}


def _operator_from_saved_run(case):
    """Reconstruct the wall operator, never calling model.solve()."""
    spec = case['settings']
    meta = case['metadata']
    pressure_bar = meta.get('outlet_pressure_bar_override')
    if meta.get('workflow') == 'configured_convergence_v1':
        # New archives store the full physical configuration of every case.
        model = build(**options_from_config(spec['configuration']))
    else:
        # Historical Stage 10I archives have no physical-parameter snapshot.
        model = build(
            nz=case['Nz'], nr=case['Nr'], nr_pellet=int(spec['pellet_shells']),
            film=bool(meta['film']), inlet_flow_mode=meta['inlet_flow_mode'],
            radial_stretch_power=float(meta['radial_stretch_power']),
            outlet_pressure_Pa=(None if pressure_bar is None else float(pressure_bar)*1e5),
            t_end_s=float(meta['t_end_s']),
            n_time_outputs=int(meta.get('outputs', 2)),
            time_rtol=float(spec['rtol']), time_atol=float(spec['atol']),
            max_step_s=meta.get('max_step_s'),
            fast_kinetics=True, fast_jacobian=True, warm_start=True,
        )
    op = TwoTemperatureErgunEOSSpatialRHS(model)
    if (not np.allclose(op.r_edges, case['r_faces'], rtol=0, atol=1e-12)
            or not np.allclose(op.z, .5*(case['z_faces'][1:]+case['z_faces'][:-1]),
                               rtol=0, atol=1e-10)):
        raise ValueError(f'Saved {case["label"]} grid differs from current FV operator')
    if meta.get('workflow') != 'configured_convergence_v1':
        # Keep the original, strict safety guard for historical archives.
        # Crucial: Stage 10I saved the geometry and state but NOT the wall h/k/Tw.
        # Guard against silently applying revised/current physics to old results.
        actual = {'h_wall_W_m2_K': op.hwall,
                  'wall_temperature_K': op.twall,
                  'radial_solid_conductivity_W_m_K': op.lr}
        for name, expected in _ORIGINAL_WALL_BASELINE.items():
            if not np.isclose(actual[name], expected, rtol=0, atol=1e-12):
                raise ValueError(f'Stage 10I wall parameter {name} changed from '
                                 f'the original baseline ({expected}); cannot '
                                 'safely reconstruct historical wall flux')
    return op


def _plot(path, levels, comparisons, physical_time_s):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    nrs = [row['Nr'] for row in levels]
    flux_mean = [row['wall']['mean_outward_heat_flux_W_m2'] for row in levels]
    q_total = [row['wall']['wall_heat_loss_W'] for row in levels]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), constrained_layout=True)
    axes[0, 0].plot(nrs, flux_mean, 'o-', color='tab:blue')
    axes[0, 0].set(ylabel='Average outward wall flux (W/m²)', xlabel='Nr',
                   title='Area-averaged wall heat flux')
    axes[0, 1].plot(nrs, q_total, 'o-', color='tab:red')
    axes[0, 1].set(ylabel='Total wall heat loss (W)', xlabel='Nr',
                   title='Integrated wall heat transfer')
    for row in levels:
        wall = row['wall']
        axes[1, 0].plot(wall['axial_z_m'], wall['outward_heat_flux_W_m2'],
                        'o-', label=row['level'])
    axes[1, 0].set(xlabel='z (m)', ylabel='Outward wall flux (W/m²)',
                   title='Axial FV wall-flux values (points are cell centres)')
    axes[1, 0].legend()

    pairs = [r['pair'] for r in comparisons]
    relative = [100*r['difference']['wall_heat_loss_relative_difference']
                if r['difference']['wall_heat_loss_relative_difference'] is not None
                else np.nan for r in comparisons]
    axes[1, 1].plot(np.arange(len(pairs)), relative, 's-', color='tab:green')
    axes[1, 1].set(xticks=np.arange(len(pairs)), xticklabels=pairs,
                   xlabel='Coarse -> finer', ylabel='|ΔQwall|/|Qfine| (%)',
                   title='Consecutive-grid wall heat-loss differences')
    for ax in axes.flat:
        ax.grid(alpha=.25)
    fig.suptitle(f'Stage 10N | Production FV wall Robin flux | t={physical_time_s:g} s')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_stage10n(*, inputs, output_dir='results/wall_flux_convergence', plots=True):
    cases, duplicate_checks = _distinct_cases(inputs)
    levels = []
    for case in cases:
        operator = _operator_from_saved_run(case)
        wall = wall_flux_snapshot(case['fields']['Ts_K'], operator)
        if (wall['discrete_wall_energy_defect_W'] > 1e-9
                or wall['conduction_vs_robin_max_defect_W_m2'] > 1e-7):
            raise ArithmeticError(f'Wall flux/source inconsistency at {case["label"]}')
        levels.append({'level': case['label'], 'Nz': case['Nz'], 'Nr': case['Nr'],
                       'case_id': case['case_id'], 'source_npz': case['source_npz'],
                       'wall': wall})
        print(f'{case["label"]}: mean q_out={wall["mean_outward_heat_flux_W_m2"]:.6f} '
              f'W/m2; Q_out={wall["wall_heat_loss_W"]:.6f} W; '
              f'h_eff={wall["h_effective_W_m2_K"]:.6f} W/m2/K', flush=True)

    comparisons = []
    for a, b in zip(levels, levels[1:]):
        comparisons.append({'pair': f'{a["level"]} -> {b["level"]}',
                            'difference': compare_wall_flux(a['wall'], b['wall'])})
    reference = levels[-1]
    for row in levels:
        row['difference_to_finest'] = (compare_wall_flux(row['wall'], reference['wall'])
                                      if row is not reference else None)

    response = {
        'model': 'wall_heat_flux_convergence',
        'physical_time_s': cases[0]['time_s'],
        'source_npz_files': [str(s) for s in inputs],
        'radial_stretch_power': float(cases[0]['metadata']['radial_stretch_power']),
        'reference_level': reference['level'],
        'repeated_case_consistency': duplicate_checks,
        'levels': levels, 'consecutive_comparisons': comparisons,
        'method': (
            'Discrete outward solid wall flux: q_out = h_eff*(Ts_last_cell - Tw), '
            'where h_eff = 1/(1/h_wall + (R-r_last_cell_center)/lambda_r). '
            'Total wall loss Q_out = sum_z 2*pi*R*dz*q_out(z). '
            'Surface T = Tw + q_out/h_wall, unlike plot-edge extrapolation. '
            'The wall source integrated over last FV annuli equals -Q_out. '
            'Comparison is on same axial FV cells; no reconstruction.'),
        'limitations': (
            'Historical Stage 10I JSON lacks h_wall, Tw, lambda_r, so the original '
            'Stage 10B/10I baseline values are explicitly guarded; rerun with '
            'a new physical-parameter-aware archive if these changed. New configured studies '
            'store full physics and reconstruct the operator from these values. '
            'time; Nr=12 and Nz=3 are not continuum-convergence certificates.'),
    }
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'wall_heat_flux.json').write_text(
        json.dumps(response, indent=2, allow_nan=False), encoding='utf8')
    with (directory/'wall_heat_flux_summary.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['level', 'Nz', 'Nr', 'mean_q_out_W_m2', 'Q_out_W',
                         'max_q_out_W_m2', 'h_eff_W_m2_K', 'wall_energy_defect_W',
                         'abs_delta_Q_to_finest_W', 'rel_delta_Q_to_finest'])
        for row in levels:
            wall = row['wall']
            diff = row['difference_to_finest']
            writer.writerow([row['level'], row['Nz'], row['Nr'],
                             wall['mean_outward_heat_flux_W_m2'], wall['wall_heat_loss_W'],
                             wall['max_outward_heat_flux_W_m2'],
                             wall['h_effective_W_m2_K'],
                             wall['discrete_wall_energy_defect_W'],
                             diff['wall_heat_loss_absolute_difference_W'] if diff else 0.,
                             diff['wall_heat_loss_relative_difference'] if diff else 0.])
    with (directory/'wall_heat_flux_profiles.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['level', 'z_m', 'q_out_W_m2', 'solid_surface_T_K'])
        for row in levels:
            wall = row['wall']
            for z, q, t in zip(wall['axial_z_m'],
                               wall['outward_heat_flux_W_m2'],
                               wall['solid_wall_surface_temperature_K']):
                writer.writerow([row['level'], z, q, t])
    if plots:
        _plot(directory/'wall_heat_flux.png', levels, comparisons,
              cases[0]['time_s'])
    print('Saved wall-heat-flux results to:', directory, flush=True)
    return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', required=True,
                        help='One or more Stage 10I .npz inputs (each with its paired .json)')
    parser.add_argument('--output-dir', default='results/wall_flux_convergence')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    run_stage10n(inputs=args.inputs, output_dir=args.output_dir,
                 plots=not args.no_plots)


if __name__ == '__main__':
    main()
