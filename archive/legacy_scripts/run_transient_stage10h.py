"""Stage 10H: compare two physically different inlet boundary conditions.

Fixed-pressure (legacy): prescribe Pin and Pout; Ergun/EOS determines inlet flow.
Fixed-molar-flow (new): prescribe all inlet species molar flows and Pout;
                         Ergun/EOS determines the required inlet pressure.

PowerShell examples (from project root):
  uv run python run_transient_stage10h.py --grid 3 --film --t-end 0.1
  uv run python run_transient_stage10h.py --grid 3 --film --t-end 1 --outputs 61
  uv run python run_transient_stage10h.py --grid 2 --fixed-only --no-plots

Pilot numerical checks only; not experimental reactor validation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from archive.legacy_scripts.run_transient_stage10f import _run
from src.models.reactor_2d.solvers.transient.transient_history import (
    history_from_result, kinetic_and_budget_samples,
)
from src.models.reactor_2d.solvers.transient.co2_balance import co2_balance_history
from src.models.reactor_2d.solvers.transient.inlet_boundary_audit import boundary_flow_history


def _plots(stem, cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for mode, info in cases.items():
        b, f, h = info['co2'], info['flow'], info['history']
        t = b['time_s']
        label = 'Fixed inlet molar flow' if mode == 'fixed_molar_flow' else 'Fixed inlet pressure'
        axes[0, 0].plot(t, f['inlet_total_FVM_mol_s'], label=label)
        axes[0, 1].plot(t, f['inlet_pressure_Pa'] / 1e5, label=label)
        axes[1, 0].plot(t, b['CO2_inlet_fvm_mol_s'], label=label)
        axes[1, 1].plot(t, h['Ts_max_K'], label=label+' solid')
        axes[1, 1].plot(t, h['Tg_max_K'], '--', label=label+' gas')
    first = next(iter(cases.values()))
    t = first['flow']['time_s']
    axes[0, 0].plot(t, first['flow']['inlet_molar_flow_nominal_mol_s'],
                    'k:', label='Nominal total feed')
    axes[1, 0].plot(t, first['co2']['CO2_inlet_nominal_mol_s'],
                    'k:', label='Nominal CO2 feed')
    axes[0, 0].set(ylabel='Total molar flow (mol/s)', title='Inlet: actual FVM versus nominal')
    axes[0, 1].set(ylabel='Inlet pressure (bar)', title='Pressure boundary versus floating inlet P')
    axes[1, 0].set(xlabel='Time (s)', ylabel='CO2 molar flow (mol/s)',
                   title='Conservative inlet CO2 flux')
    axes[1, 1].set(xlabel='Time (s)', ylabel='Temperature (K)', title='Thermal response')
    for ax in axes.flat:
        ax.legend(fontsize=7)
        ax.grid(alpha=.2)
    path = str(stem) + '_boundary_comparison.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True)
    for mode, info in cases.items():
        b = info['co2']
        t = b['time_s']
        label = 'Fixed flow' if mode == 'fixed_molar_flow' else 'Fixed pressure'
        axes[0].plot(t, b['CO2_X_fvm_boundary'], label=label+' outlet deficit')
        axes[0].plot(t, b['CO2_X_reaction'], '--', label=label+' reaction')
        axes[0].plot(t, b['CO2_X_inventory'], ':', label=label+' accumulation')
        axes[1].plot(t, b['CO2_rate_max_mol_m3cat_s'], label=label)
    axes[0].set(xlabel='Time (s)', ylabel='Fraction of actual FV inlet CO2',
                title='Boundary deficit = reaction + storage')
    axes[1].set(xlabel='Time (s)', ylabel='mol/(m3 catalyst s)',
                title='Maximum local pellet reaction rate')
    for ax in axes:
        ax.legend(fontsize=7)
        ax.grid(alpha=.2)
    fig.savefig(str(stem) + '_reaction_comparison.png', dpi=160)
    plt.close(fig)


def _case_summary(mode, elapsed, result, b, f, h, audit):
    inlet_nom = float(f['inlet_molar_flow_nominal_mol_s'][0])
    max_energy = max((abs(item['total_energy_rate_defect_W'])
                      for item in audit['budgets']), default=None)
    max_species = max((item['max_species_rate_defect_mol_s']
                       for item in audit['budgets']), default=None)
    return {
        'inlet_flow_mode': mode,
        'BDF_wall_seconds': float(elapsed),
        'BDF_nfev': int(result.nfev),
        'outlet_pressure_bar': float(f['outlet_pressure_Pa'][0] / 1e5),
        'inlet_pressure_initial_bar': float(f['inlet_pressure_Pa'][0] / 1e5),
        'inlet_pressure_final_bar': float(f['inlet_pressure_Pa'][-1] / 1e5),
        'actual_total_FVM_inlet_initial_mol_s': float(f['inlet_total_FVM_mol_s'][0]),
        'actual_total_FVM_inlet_final_mol_s': float(f['inlet_total_FVM_mol_s'][-1]),
        'nominal_total_inlet_mol_s': inlet_nom,
        'maximum_relative_total_FVM_inlet_deviation': float(np.max(
            np.abs(f['inlet_total_FVM_mol_s'] - inlet_nom) / inlet_nom)),
        'maximum_relative_EOS_inlet_deviation': float(np.max(
            np.abs(f['inlet_molar_flow_EOS_mol_s'] - inlet_nom) / inlet_nom)),
        'CO2_nominal_inlet_mol_s': float(b['CO2_inlet_nominal_mol_s'][0]),
        'CO2_FVM_inlet_final_mol_s': float(b['CO2_inlet_fvm_mol_s'][-1]),
        'CO2_FVM_outlet_final_mol_s': float(b['CO2_outlet_fvm_mol_s'][-1]),
        'CO2_outlet_boundary_deficit_final': float(b['CO2_X_fvm_boundary'][-1]),
        'CO2_reaction_fraction_final': float(b['CO2_X_reaction'][-1]),
        'CO2_accumulation_fraction_final': float(b['CO2_X_inventory'][-1]),
        'CO2_max_abs_semidiscrete_budget_defect_mol_s': float(np.max(
            np.abs(b['CO2_balance_defect_mol_s']))),
        'max_abs_ergun_inlet_half_cell_defect_Pa_per_m': float(np.max(
            np.abs(f['inlet_ergun_half_cell_residual_Pa_m']))),
        'max_abs_inlet_diffusive_total_mol_s': float(np.max(
            np.abs(f['inlet_axial_diffusion_total_mol_s']))),
        'max_abs_species_budget_defect_mol_s': max_species,
        'max_abs_energy_budget_defect_W': max_energy,
        'Tg_max_final_K': float(h['Tg_max_K'][-1]),
        'Ts_max_final_K': float(h['Ts_max_K'][-1]),
        'peak_reaction_rate_final_mol_m3cat_s': float(b['CO2_rate_max_mol_m3cat_s'][-1]),
    }


def run_stage10h(*, grid=3, film=False, t_end=.1, outputs=31,
                 rtol=1e-5, atol=1e-7, max_step=None, pellet_shells=4,
                 audit_samples=2, fixed_only=False,
                 outlet_pressure_bar=None, output_dir='results', plots=True):
    if not (2 <= grid <= 5 and outputs >= 2 and pellet_shells >= 2
            and audit_samples >= 0):
        raise ValueError('Need 2<=grid<=5, outputs>=2, pellet shells>=2 and audits>=0')
    if not (np.isfinite(t_end) and t_end > 0 and np.isfinite(rtol) and rtol > 0
            and np.isfinite(atol) and atol > 0):
        raise ValueError('Need finite positive time and BDF tolerances')
    if max_step is not None and not (np.isfinite(max_step) and max_step > 0):
        raise ValueError('max_step must be finite positive when supplied')
    if outlet_pressure_bar is not None and not (np.isfinite(outlet_pressure_bar)
                                                 and 0 < outlet_pressure_bar < 20):
        raise ValueError('Outlet pressure must lie between 0 and 20 bar for this pilot')
    common = dict(grid=grid, film=film, nr_pellet=pellet_shells,
                  fast_kinetics=True, fast_jacobian=True, warm_start=True,
                  t_end_s=float(t_end), n_time_outputs=outputs,
                  max_step_s=max_step, time_rtol=rtol, time_atol=atol,
                  outlet_pressure_Pa=(None if outlet_pressure_bar is None else
                                      float(outlet_pressure_bar * 1e5)))
    modes = (['fixed_molar_flow'] if fixed_only else
             ['fixed_pressure', 'fixed_molar_flow'])
    cases, summaries, arrays = {}, {}, {}
    for mode in modes:
        print(f'Starting warm BDF: mode={mode}, grid={grid}x{grid}, '
              f'film={film}, t_end={t_end:g} s', flush=True)
        model, result, elapsed = _run(**common, inlet_flow_mode=mode)
        print(f'Completed {mode}: wall={elapsed:.3f} s, nfev={result.nfev}; '
              'auditing actual FVM boundary fluxes...', flush=True)
        b = co2_balance_history(model, result)
        f = boundary_flow_history(model, result)
        h = history_from_result(model, result)
        audit = (kinetic_and_budget_samples(model, result, rate_samples=2,
                                          audit_samples=audit_samples)
                 if audit_samples else {'budgets': []})
        cases[mode] = {'co2': b, 'flow': f, 'history': h}
        summaries[mode] = _case_summary(mode, elapsed, result, b, f, h, audit)
        for prefix, dictionary in [('CO2', b), ('flow', f), ('history', h)]:
            arrays.update({f'{mode}_{prefix}_{name}': data
                           for name, data in dictionary.items()})
        arrays[f'{mode}_Tg_K'] = result.temperature_K
        arrays[f'{mode}_Ts_K'] = result.solid_temperature_K
        for species in model.species_order:
            arrays[f'{mode}_C_{species}_mol_m3'] = result.concentration_mol_m3[species]
        print(f'  Ftot,FVM inlet final: {f["inlet_total_FVM_mol_s"][-1]:.9g} mol/s '
              f'(nominal {f["inlet_molar_flow_nominal_mol_s"][-1]:.9g})', flush=True)
        print(f'  Inlet P final: {f["inlet_pressure_Pa"][-1]/1e5:.6f} bar; '
              f'CO2 conservative defect max: '
              f'{summaries[mode]["CO2_max_abs_semidiscrete_budget_defect_mol_s"]:.3e} mol/s',
              flush=True)
    summary = {
        'model': 'stage10h_mixed_inlet_ergun_boundary_audit',
        'grid': [grid, grid], 'film': bool(film), 't_end_s': float(t_end),
        'n_time_outputs': outputs, 'pellet_shells': pellet_shells,
        'rtol': rtol, 'atol': atol,
        'outlet_pressure_bar_override': outlet_pressure_bar,
        'cases': summaries,
        'boundary_meaning': {
            'fixed_pressure': 'Pin and Pout fixed; Ergun/EOS determines u and actual inlet flux; '
                              'fixed inlet composition/temperature with molecular diffusion',
            'fixed_molar_flow': 'All inlet species TOTAL FV molar fluxes fixed; '
                                'outlet pressure fixed; inlet pressure floats to satisfy Ergun half cell; '
                                'zero extra inlet molecular diffusive flux',
        },
        'limitations': 'Quasi-steady axial Ergun/radially averaged EOS, not full CFD; '
                       'coarse mesh and 4-shell pellets are only a pilot, not spatial/time convergence. '
                       'Pellet is quasi-steady/isothermal with simplified Stefan flow, equal D. '
                       'FV budget closure tests algebraic conservation, not physics or experiments. '
                       'The two modes are alternative reservoir/flow control boundary conditions.',
    }
    tag = f'{t_end:g}'.replace('-', 'm').replace('.', 'p').replace('+', '')
    stem = Path(output_dir) / f'stage10h_{"film" if film else "nofilm"}_{grid}x{grid}_t{tag}s'
    stem.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(str(stem) + '.npz', **arrays)
    Path(str(stem) + '.json').write_text(json.dumps(summary, indent=2, allow_nan=False),
                                        encoding='utf8')
    if plots:
        _plots(stem, cases)
    print('Saved:', str(stem) + '.json', str(stem) + '.npz', flush=True)
    if plots:
        print('Plots:', str(stem) + '_boundary_comparison.png',
              str(stem) + '_reaction_comparison.png', flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--grid', type=int, default=3)
    p.add_argument('--film', action='store_true')
    p.add_argument('--t-end', type=float, default=.1, help='Physical time, seconds')
    p.add_argument('--outputs', type=int, default=31)
    p.add_argument('--rtol', type=float, default=1e-5)
    p.add_argument('--atol', type=float, default=1e-7)
    p.add_argument('--max-step', type=float, default=None)
    p.add_argument('--pellet-shells', type=int, default=4)
    p.add_argument('--audit-samples', type=int, default=2)
    p.add_argument('--fixed-only', action='store_true',
                   help='Solve only the fixed-inlet-molar-flow mode')
    p.add_argument('--outlet-pressure-bar', type=float, default=None,
                   help='Optional shared Pout; default derived from nominal Ergun estimate')
    p.add_argument('--output-dir', default='results')
    p.add_argument('--no-plots', action='store_true')
    a = p.parse_args()
    run_stage10h(grid=a.grid, film=a.film, t_end=a.t_end, outputs=a.outputs,
                 rtol=a.rtol, atol=a.atol, max_step=a.max_step,
                 pellet_shells=a.pellet_shells, audit_samples=a.audit_samples,
                 fixed_only=a.fixed_only, outlet_pressure_bar=a.outlet_pressure_bar,
                 output_dir=a.output_dir, plots=not a.no_plots)


if __name__ == '__main__':
    main()
