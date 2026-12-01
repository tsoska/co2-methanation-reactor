"""Patch 10G: longer warm-start transients and physically closed CO2 budgets.

Examples (Windows PowerShell, from the methanation_reactor project root):
  uv run python run_transient_stage10g.py --grid 3 --film --t-end 0.1
  uv run python run_transient_stage10g.py --grid 3 --film --t-end 1 --outputs 61
  uv run python run_transient_stage10g.py --grid 3 --film --t-end 1 --cold-check

The default performs ONE warm-start BDF integration; comparisons are opt-in.
The reaction attribution is local and path-dependent, not causal proof.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from archive.legacy_scripts.run_transient_stage10f import _difference_summary, _run
from src.models.reactor_2d.solvers.transient.transient_history import (
    compare_histories, history_from_result, kinetic_and_budget_samples,
)
from src.models.reactor_2d.solvers.transient.co2_balance import (
    co2_balance_history, rate_attribution_history,
)


def _finite_or_none(value):
    v = float(value)
    return v if np.isfinite(v) else None


def _plots(stem, history, balance, attribution, comparison=None, tolerance=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    t = balance['time_s']
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    axes[0, 0].plot(t, history['Ts_max_K'], label='Maximum solid T')
    axes[0, 0].plot(t, history['Tg_max_K'], label='Maximum gas T')
    axes[0, 0].set(ylabel='Temperature (K)', title='Reactor thermal history')
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(t, balance['CO2_X_fvm_boundary'], label='Boundary flow deficit (FVM)')
    axes[0, 1].plot(t, balance['CO2_X_reaction'], label='Consumption / F_in,FVM')
    axes[0, 1].plot(t, balance['CO2_X_inventory'], label='Storage rate / F_in,FVM')
    axes[0, 1].plot(t, balance['CO2_X_nominal_flow_ratio'], '--',
                    label='Outlet / nominal inlet (10F-style)', alpha=.8)
    axes[0, 1].set(ylabel='Dimensionless ratio', title='CO2: boundary = reaction + storage')
    axes[0, 1].legend(fontsize=7)

    axes[1, 0].plot(t, balance['CO2_inlet_fvm_mol_s'], label='Inlet FVM')
    axes[1, 0].plot(t, balance['CO2_outlet_fvm_mol_s'], label='Outlet FVM')
    axes[1, 0].plot(t, balance['CO2_reaction_consumption_mol_s'], label='Reaction consumption')
    axes[1, 0].plot(t, balance['CO2_inventory_rate_rhs_mol_s'], label='Inventory derivative (RHS)')
    axes[1, 0].plot(t, balance['CO2_inlet_nominal_mol_s'], '--', label='Nominal inlet')
    axes[1, 0].set(xlabel='Physical time (s)', ylabel='mol/s', title='FVM CO2 molar-flow balance')
    axes[1, 0].legend(fontsize=7)

    axes[1, 1].plot(t, balance['CO2_inventory_mol'], label='Inventory from saved C')
    axes[1, 1].plot(t, balance['CO2_inventory_from_integrated_fluxes_mol'], '--',
                    label='Trapezoid integral of net flux', alpha=.9)
    axes[1, 1].set(xlabel='Physical time (s)', ylabel='mol', title='Accumulation cross-check')
    axes[1, 1].legend(fontsize=8)
    for ax in axes.flat: ax.grid(alpha=.2)
    fig.savefig(str(stem) + '_co2_balance.png', dpi=160)
    plt.close(fig)

    tt = attribution['time_s']
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    axes[0, 0].plot(tt, attribution['rate_actual_mol_m3cat_s'], label='Actual rate')
    axes[0, 0].plot(tt, attribution['rate_hold_solid_T_mol_m3cat_s'], '--',
                    label='Hold Ts at initial value')
    axes[0, 0].plot(tt, attribution['rate_max_mol_m3cat_s'], ':', label='Maximum rate in reactor')
    axes[0, 0].set(ylabel='mol/(m3 catalyst s)', title='Rate at the initial peak-rate cell')
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(tt, attribution['rate_effect_temperature_mol_m3cat_s'],
                    label='Solid-temperature effect')
    axes[0, 1].plot(tt, attribution['rate_effect_composition_pressure_mol_m3cat_s'],
                    label='Gas composition + EOS pressure')
    axes[0, 1].axhline(0, color='0.4', linewidth=.8)
    axes[0, 1].set(ylabel='Rate change from t=0 (mol/(m3cat s))',
                   title='Finite-change attribution (path-dependent)')
    axes[0, 1].legend(fontsize=8)

    for sp in ('CO2', 'H2', 'CH4', 'H2O'):
        vals = attribution[f'{sp}_at_cell_mol_m3']
        axes[1, 0].plot(tt, vals-vals[0], label=sp)
    axes[1, 0].set(xlabel='Physical time (s)', ylabel='C_i(t) - C_i(0) (mol/m3)',
                   title='Local concentration changes, initial peak-rate cell')
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(tt, attribution['Ts_at_cell_K'], color='tab:red', label='Local solid T')
    axes[1, 1].set(xlabel='Physical time (s)', ylabel='Solid temperature (K)',
                   title='Thermodynamic state at initial peak-rate cell')
    ax2 = axes[1, 1].twinx()
    ax2.plot(tt, attribution['pressure_at_cell_bar'], color='tab:purple', label='Local pressure')
    ax2.set(ylabel='Axial EOS pressure (bar)')
    axes[1, 1].legend(loc='upper left', fontsize=8)
    ax2.legend(loc='lower right', fontsize=8)
    for ax in axes.flat: ax.grid(alpha=.2)
    fig.savefig(str(stem) + '_rate_attribution.png', dpi=160)
    plt.close(fig)

    if comparison is not None or tolerance is not None:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
        for name, values in [('Cold vs warm', comparison), ('Base vs tighter', tolerance)]:
            if values is not None:
                axes[0].semilogy(t, np.maximum(values['Tg_max_abs_difference_by_time_K'], 1e-15), label=name)
                axes[1].semilogy(t, np.maximum(values['C_max_abs_difference_by_time_mol_m3'], 1e-15), label=name)
        axes[0].set(ylabel='Max |Delta Tg| (K)', title='Optional global-solver comparisons')
        axes[1].set(xlabel='Physical time (s)', ylabel='Max |Delta C| (mol/m3)')
        for ax in axes:
            ax.legend()
            ax.grid(alpha=.2)
        fig.savefig(str(stem) + '_solver_comparison.png', dpi=160)
        plt.close(fig)


def run_stage10g(*, grid=3, film=False, t_end=0.1, outputs=31,
                 rtol=1e-5, atol=1e-7, max_step=None, pellet_shells=4,
                 rate_samples=15, audit_samples=3,
                 cold_check=False, tight_reference=False, plots=True,
                 output_dir='results'):
    if not (2 <= grid <= 5 and outputs >= 2 and pellet_shells >= 2
            and rate_samples >= 2 and audit_samples >= 0):
        raise ValueError('Need 2<=grid<=5, outputs>=2, pellet shells>=2, '
                         'rate samples>=2 and audit samples>=0')
    if not (np.isfinite(t_end) and t_end > 0 and np.isfinite(rtol) and rtol > 0
            and np.isfinite(atol) and atol > 0):
        raise ValueError('Physical duration and BDF tolerances must be positive and finite')
    if max_step is not None and not (np.isfinite(max_step) and max_step > 0):
        raise ValueError('Maximum step must be positive and finite')
    common = dict(grid=grid, film=film, nr_pellet=pellet_shells,
                  fast_kinetics=True, fast_jacobian=True,
                  t_end_s=float(t_end), n_time_outputs=outputs,
                  max_step_s=max_step, time_rtol=rtol, time_atol=atol)
    print(f'Warm BDF: {grid}x{grid}, film={film}, t_end={t_end:g}s', flush=True)
    model, warm, elapsed = _run(**common, warm_start=True)
    print(f'Warm finished: wall={elapsed:.3f}s, BDF_nfev={warm.nfev}', flush=True)

    cold = None
    cold_elapsed = None
    cold_diff = None
    if cold_check:
        print('Optional cold-start comparison...', flush=True)
        _, cold, cold_elapsed = _run(**common, warm_start=False)
        cold_diff = compare_histories(model, cold, warm)
        print(f'Cold finished: wall={cold_elapsed:.3f}s', flush=True)

    tight_diff = None
    tighter_elapsed = None
    tighter_nfev = None
    if tight_reference:
        tightened = dict(common, time_rtol=rtol/10., time_atol=atol/10.,
                         max_step_s=None if max_step is None else max_step/2.)
        print('Optional 10x tighter BDF comparison...', flush=True)
        _, tighter, tighter_elapsed = _run(**tightened, warm_start=True)
        tighter_nfev = int(tighter.nfev)
        tight_diff = compare_histories(model, warm, tighter)
        print(f'Tighter finished: wall={tighter_elapsed:.3f}s', flush=True)

    print('Evaluating FVM boundary fluxes, accumulation and pellet attribution...', flush=True)
    history = history_from_result(model, warm)
    balance = co2_balance_history(model, warm)
    attribution = rate_attribution_history(model, warm, samples=rate_samples)
    conservation = kinetic_and_budget_samples(model, warm,
                        rate_samples=2, audit_samples=audit_samples) if audit_samples else None

    ix_last = -1
    defect = float(np.max(np.abs(balance['CO2_balance_defect_mol_s'])))
    integrated_defect = float(np.max(np.abs(balance['CO2_integrated_inventory_defect_mol'])))
    ratios = balance['CO2_inlet_fvm_over_nominal']
    summary = {
        'model': 'stage10g_diagnostics', 'grid': [grid, grid], 'film': bool(film),
        'pellet_shells': pellet_shells, 't_end_s': float(t_end), 'outputs': outputs,
        'rtol': rtol, 'atol': atol, 'max_step_s': max_step,
        'wall_warm_s': elapsed, 'BDF_nfev_warm': int(warm.nfev),
        'wall_cold_s': cold_elapsed,
        'speedup_cold_over_warm': (None if cold_elapsed is None else cold_elapsed/elapsed),
        'cold_warm_comparison': _difference_summary(cold_diff),
        'tighter_BDF_reference': (None if tight_diff is None else {
            'rtol': rtol/10., 'atol': atol/10.,
            'wall_seconds': tighter_elapsed, 'nfev': tighter_nfev,
            'comparison_to_base_warm': _difference_summary(tight_diff),
        }),
        'Tg_max_final_K': float(history['Tg_max_K'][ix_last]),
        'Ts_max_final_K': float(history['Ts_max_K'][ix_last]),
        'CO2_nominal_outlet_ratio_final': _finite_or_none(balance['CO2_X_nominal_flow_ratio'][ix_last]),
        'CO2_fvm_boundary_deficit_final': _finite_or_none(balance['CO2_X_fvm_boundary'][ix_last]),
        'CO2_reaction_consumption_fraction_final': _finite_or_none(balance['CO2_X_reaction'][ix_last]),
        'CO2_inventory_change_fraction_final': _finite_or_none(balance['CO2_X_inventory'][ix_last]),
        'CO2_nominal_inlet_mol_s': float(balance['CO2_inlet_nominal_mol_s'][0]),
        'CO2_actual_inlet_fvm_initial_mol_s': float(balance['CO2_inlet_fvm_mol_s'][0]),
        'CO2_actual_inlet_fvm_final_mol_s': float(balance['CO2_inlet_fvm_mol_s'][ix_last]),
        'CO2_max_abs_inlet_fvm_to_nominal_ratio_deviation':
            _finite_or_none(np.max(np.abs(ratios-1.))) if np.isfinite(ratios).all() else None,
        'CO2_max_abs_semidiscrete_budget_defect_mol_s': defect,
        'CO2_max_abs_trapezoid_storage_defect_mol': integrated_defect,
        'CO2_inventory_initial_mol': float(balance['CO2_inventory_mol'][0]),
        'CO2_inventory_final_mol': float(balance['CO2_inventory_mol'][-1]),
        'initial_peak_rate_cell_z_m': attribution['initial_peak_cell_z_m'],
        'initial_peak_rate_cell_r_m': attribution['initial_peak_cell_r_m'],
        'rate_at_initial_peak_cell_initial_mol_m3cat_s': attribution['initial_rate_at_cell_mol_m3cat_s'],
        'rate_at_initial_peak_cell_final_mol_m3cat_s': float(attribution['rate_actual_mol_m3cat_s'][-1]),
        'rate_temperature_contribution_final_mol_m3cat_s':
            float(attribution['rate_effect_temperature_mol_m3cat_s'][-1]),
        'rate_composition_pressure_contribution_final_mol_m3cat_s':
            float(attribution['rate_effect_composition_pressure_mol_m3cat_s'][-1]),
        'max_abs_species_budget_defect_mol_s': (None if conservation is None else max(
            item['max_species_rate_defect_mol_s'] for item in conservation['budgets'])),
        'max_abs_energy_budget_defect_W': (None if conservation is None else max(
            abs(item['total_energy_rate_defect_W']) for item in conservation['budgets'])),
        'limitations': ('Pilot reactor mesh: no spatial/temporal convergence or experimental validation. '
            'The FVM boundary deficit is reaction plus inventory by semidiscrete algebra. '
            'Trapezoidal inventory checking also has output-sampling error. '
            'Actual FVM inlet flux can differ from nominal prescribed inlet flow. '
            'Attribution is path-dependent and groups concentration with EOS-pressure changes. '
            'Quasi-steady isothermal pellet model: equal effective diffusivities, simplified Stefan flow; '
            'warm starts may choose different local nonlinear branches near ignition/extinction.'),
    }

    tag = f'{t_end:g}'.replace('-', 'm').replace('.', 'p').replace('+', '')
    stem = Path(output_dir) / f'stage10g_{"film" if film else "nofilm"}_{grid}x{grid}_t{tag}s'
    stem.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f'budget_{key}': value for key, value in balance.items()}
    arrays.update({f'attribution_{key}': value for key, value in attribution.items()})
    arrays.update({f'history_{key}': value for key, value in history.items()})
    for species in model.species_order:
        arrays[f'C_{species}_mol_m3'] = warm.concentration_mol_m3[species]
    arrays['gas_temperature_K'] = warm.temperature_K
    arrays['solid_temperature_K'] = warm.solid_temperature_K
    if cold_diff is not None:
        arrays.update({f'cold_difference_{key}': value for key, value in cold_diff.items()})
    if tight_diff is not None:
        arrays.update({f'tight_difference_{key}': value for key, value in tight_diff.items()})
    np.savez_compressed(str(stem) + '.npz', **arrays)
    if plots:
        _plots(stem, history, balance, attribution, cold_diff, tight_diff)
    Path(str(stem) + '.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')
    print(f'CO2 ratios at final time: boundary={summary["CO2_fvm_boundary_deficit_final"]}, '
          f'reaction={summary["CO2_reaction_consumption_fraction_final"]}, '
          f'storage={summary["CO2_inventory_change_fraction_final"]}', flush=True)
    print(f'CO2 FVM inlet/nominal ratio at final time: {ratios[-1]:.6g}', flush=True)
    print(f'CO2 instantaneous FV defect={defect:.3e} mol/s; '
          f'trapezoid inventory defect={integrated_defect:.3e} mol', flush=True)
    print(f'Rate changes at initial max-rate cell: Ts effect='
          f'{summary["rate_temperature_contribution_final_mol_m3cat_s"]:+.4g}, '
          f'composition+pressure effect='
          f'{summary["rate_composition_pressure_contribution_final_mol_m3cat_s"]:+.4g}', flush=True)
    print('Saved:', str(stem) + '.json', str(stem) + '.npz', flush=True)
    if plots:
        print('Plots:', str(stem) + '_co2_balance.png',
              str(stem) + '_rate_attribution.png', flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', type=int, default=3)
    parser.add_argument('--film', action='store_true')
    parser.add_argument('--t-end', type=float, default=.1)
    parser.add_argument('--outputs', type=int, default=31,
                        help='Saved output times, not internal fixed BDF time steps')
    parser.add_argument('--rtol', type=float, default=1e-5)
    parser.add_argument('--atol', type=float, default=1e-7)
    parser.add_argument('--max-step', type=float, default=None)
    parser.add_argument('--pellet-shells', type=int, default=4)
    parser.add_argument('--rate-samples', type=int, default=15)
    parser.add_argument('--audit-samples', type=int, default=3)
    parser.add_argument('--cold-check', action='store_true',
                        help='Optional full cold run; skipped by default')
    parser.add_argument('--tight-reference', action='store_true',
                        help='Optional 10x stricter BDF run; skipped by default')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    run_stage10g(grid=args.grid, film=args.film, t_end=args.t_end,
                 outputs=args.outputs, rtol=args.rtol, atol=args.atol,
                 max_step=args.max_step, pellet_shells=args.pellet_shells,
                 rate_samples=args.rate_samples, audit_samples=args.audit_samples,
                 cold_check=args.cold_check, tight_reference=args.tight_reference,
                 plots=not args.no_plots)


if __name__ == '__main__':
    main()
