"""Stage 10L: wall-stretched radial FV geometry vs independent Robin cylinder.

This tests the ACTUAL production radial divergence + wall heat transfer against
the analytical Bessel-series solution, with physical time integration isolated
via sparse matrix exponential. The separately coupled reacting reactor can be
smoke-tested with --coupled-smoke.

Example: uv run python run_transient_stage10l.py --t-end 0.1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from archive.legacy_scripts.run_transient_stage10b import build
from archive.legacy_scripts.run_transient_stage10k import (AnalyticalCylinder, make_production_operator,
                                    solve_radial_only, weighted_errors)
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import (
    TwoTemperatureErgunEOSSpatialRHS,
)
from src.models.reactor_2d.solvers.transient._two_temperature_verification import (
    audit_two_temperature_snapshot,
)


def _positive_counts(value):
    try:
        values = tuple(int(x.strip()) for x in value.split(','))
    except ValueError as error:
        raise ValueError('Use radial counts 6,8,10,12,16') from error
    if (len(values) < 2 or any(not 2 <= n <= 256 for n in values)
            or any(b <= a for a, b in zip(values, values[1:]))):
        raise ValueError('Need >=2 strictly increasing Nr values in [2,256]')
    return values


def _powers(value):
    try:
        powers = tuple(float(x.strip()) for x in value.split(','))
    except ValueError as error:
        raise ValueError('Use powers 1,1.5,2,2.5') from error
    if (len(powers) < 2 or not np.isclose(powers[0], 1.0)
            or any(not np.isfinite(p) or p < 1 or p > 4 for p in powers)
            or any(b <= a for a, b in zip(powers, powers[1:]))):
        raise ValueError('Powers must begin with 1 (uniform) then strictly increase <=4')
    return powers


def _plots(stem, rows, traces, exact, powers, counts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.7), constrained_layout=True)
    for power in powers:
        data = [r for r in rows if r['stretch_power'] == power]
        ax[0].plot([r['Nr'] for r in data], [r['L2_K'] for r in data], 'o-', label=f'p={power:g}')
        ax[1].plot([r['Nr'] for r in data], [100*r['wall_flux_relative_error'] for r in data],
                   'o-', label=f'p={power:g}')
    ax[0].set(ylabel='Volume-weighted L2 cell-mean error (K)', xlabel='Radial cells Nr', yscale='log')
    ax[1].set(ylabel='Absolute wall heat-flux error (%)', xlabel='Radial cells Nr', yscale='log')
    for axis in ax:
        axis.grid(alpha=0.25)
        axis.legend()
    fig.suptitle('Stage 10L | cylindrical Robin benchmark: wall clustering')
    fig.savefig(str(stem) + '_convergence.png', dpi=160)
    plt.close(fig)

    selected = counts[len(counts)//2]
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    r = np.linspace(0, exact.radius, 500)
    ax.plot(r/exact.radius, exact.temperature(r), 'k-', lw=2, label='Exact temperature')
    for power in powers:
        case = traces[(selected, power)]
        ax.plot(case['centers']/exact.radius, case['temperature'], '.-', ms=5,
                label=f'FV cells Nr={selected}, p={power:g}')
    ax.set(xlabel='r/R', ylabel='Solid temperature (K)',
           title=f'FV cell averages vs exact point profile at t={exact.time_s:g}s')
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(str(stem) + '_profiles.png', dpi=160)
    plt.close(fig)


def run_stage10l(*, grids='6,8,10,12,16', powers='1,1.5,2,2.5', time_s=0.1,
                 output_dir='results/stage10l', plots=True):
    counts = _positive_counts(grids)
    stretch_powers = _powers(powers)
    if not np.isfinite(time_s) or time_s <= 0:
        raise ValueError('Physical time must be strictly positive')
    first = make_production_operator(counts[0])
    exact = AnalyticalCylinder(radius=float(first.r_edges[-1]), k=float(first.lr),
                               rho_cp=float(first.solid_rho_cp), h=float(first.hwall),
                               initial_temperature=550.0, coolant_temperature=float(first.twall),
                               time_s=float(time_s))
    rows, traces = [], {}
    for count in counts:
        for power in stretch_powers:
            op = make_production_operator(count, power)
            fv, matrix = solve_radial_only(op, initial_temperature=exact.initial_temperature,
                                           time_s=exact.time_s)
            means = exact.annular_means(op.r_edges)
            err = weighted_errors(fv, means, op.r_edges)
            flux = float(op.wall_h_eff * (fv[-1] - op.twall))
            area = np.pi * op.radial_denominator
            rate_per_length = float(op.solid_rho_cp * area @ (matrix @ (fv - op.twall)))
            cooling_per_length = 2*np.pi*exact.radius*flux
            defect = float(abs(rate_per_length + cooling_per_length)
                           / max(1., abs(cooling_per_length)))
            row = {
                'Nr': count, 'stretch_power': power,
                'innermost_dr_mm': float(op.radial_cell_widths[0]*1000),
                'outermost_dr_mm': float(op.radial_cell_widths[-1]*1000),
                'wall_center_distance_mm': float(op.wall_center_distance*1000),
                'wall_h_eff_W_m2_K': float(op.wall_h_eff),
                **err,
                'wall_flux_W_m2': flux,
                'exact_wall_flux_W_m2': float(exact.outward_wall_flux),
                'wall_flux_relative_error': float(abs(flux - exact.outward_wall_flux)
                                                  / abs(exact.outward_wall_flux)),
                'wall_surface_T_K': float(op.twall + flux / op.hwall),
                'relative_energy_balance_defect': defect,
            }
            rows.append(row)
            traces[(count, power)] = {'centers': op.r.copy(), 'temperature': fv.copy()}
            print(f'Nr={count:3d}, p={power:3g}: outer dr={row["outermost_dr_mm"]:.4f} mm | '
                  f'L2={err["L2_K"]:.6g} K | wall flux err={100*row["wall_flux_relative_error"]:.3f}% '
                  f'| energy defect={defect:.2e}', flush=True)
            if defect > 2e-11:
                raise AssertionError('The spatial FV operator failed global energy conservation')

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / 'stage10l_wall_stretched'
    with stem.with_suffix('.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        'benchmark': 'Actual transient radial FV spatial operator versus analytical cylindrical Robin Bessel solution',
        'physical_time_s': float(time_s), 'radius_m': float(exact.radius),
        'thermal_penetration_mm': float(np.sqrt(exact.alpha*time_s)*1000),
        'biot': float(exact.biot), 'fourier': float(exact.fourier),
        'reference': 'Exact annular FV means and exact physical wall heat flux',
        'important': 'The analytical cylinder isolates solid radial conduction and Robin wall cooling; it is not a full reacting two-temperature benchmark.',
        'cases': rows,
    }
    stem.with_suffix('.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    if plots:
        _plots(stem, rows, traces, exact, stretch_powers, counts)
    print('Saved:', stem.with_suffix('.csv'), 'and', stem.with_suffix('.json'), flush=True)
    return summary


def run_coupled_smoke(*, radial_cells=6, stretch_power=2.0, time_s=0.0002):
    """Optional genuine two-temperature, reacting/film/pellet MOL smoke run."""
    model = build(nz=2, nr=radial_cells, radial_stretch_power=stretch_power,
                  nr_pellet=4, pellet='spherical_fvm', film=True,
                  fast_kinetics=True, fast_jacobian=True, warm_start=True,
                  inlet_flow_mode='fixed_molar_flow',
                  t_end_s=time_s, n_time_outputs=2, max_step_s=time_s)
    start = perf_counter()
    result = model.solve()
    duration = perf_counter() - start
    op = TwoTemperatureErgunEOSSpatialRHS(model)
    concentrations = np.stack([result.concentration_mol_m3[name][-1]
                               for name in model.species_order])
    audit = audit_two_temperature_snapshot(op, concentrations,
                                          result.temperature_K[-1], result.solid_temperature_K[-1])
    data = {
        'Nz': 2, 'Nr': radial_cells, 'stretch_power': stretch_power,
        'elapsed_seconds': float(duration), 'BDF_nfev': int(result.nfev),
        'Ts_max_K': float(np.max(result.solid_temperature_K[-1])),
        'max_species_budget_defect_mol_s': float(np.max(np.abs(audit.species_balance_rate_error_mol_s))),
        'energy_budget_defect_W': float(abs(audit.total_energy_balance_rate_error_W)),
    }
    print('Coupled smoke:', json.dumps(data, indent=2), flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grids', default='6,8,10,12,16')
    parser.add_argument('--powers', default='1,1.5,2,2.5')
    parser.add_argument('--t-end', type=float, default=0.1)
    parser.add_argument('--output-dir', default='results/stage10l')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--coupled-smoke', action='store_true')
    args = parser.parse_args()
    run_stage10l(grids=args.grids, powers=args.powers, time_s=args.t_end,
                 output_dir=args.output_dir, plots=not args.no_plots)
    if args.coupled_smoke:
        run_coupled_smoke(time_s=min(args.t_end, 0.0002))


if __name__ == '__main__':
    main()
