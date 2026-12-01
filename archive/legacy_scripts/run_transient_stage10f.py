"""Patch 10F: configurable physical-time runs and full-history verification.

Examples:
  uv run python run_transient_stage10f.py --grid 3 --t-end 0.002
  uv run python run_transient_stage10f.py --grid 3 --film --t-end 0.01
  uv run python run_transient_stage10f.py --grid 4 --warm-only --t-end 0.1

The CO2 outlet flow ratio is an *apparent* conversion: in a transient reactor,
accumulation prevents its identification with instantaneous reaction extent.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from archive.legacy_scripts.run_transient_stage10b import build
from src.models.reactor_2d.solvers.transient.transient_history import (
    compare_histories,history_from_result,kinetic_and_budget_samples,
)


def _number(value):
    value=float(value)
    return value if np.isfinite(value) else None


def _difference_summary(difference):
    if difference is None:
        return None
    def maximum(name):
        values=np.asarray(difference[name],dtype=float)
        finite=values[np.isfinite(values)]
        return float(np.max(finite)) if finite.size else None
    return {
        'max_abs_Tg_difference_K':maximum('Tg_max_abs_difference_by_time_K'),
        'max_abs_Ts_difference_K':maximum('Ts_max_abs_difference_by_time_K'),
        'max_abs_C_difference_mol_m3':maximum('C_max_abs_difference_by_time_mol_m3'),
        'max_abs_apparent_conversion_difference':maximum('CO2_conversion_abs_difference_by_time'),
    }


def _run(**options):
    model=build(**options)
    start=perf_counter()
    result=model.solve()
    elapsed=perf_counter()-start
    return model,result,elapsed


def _draw_plots(stem: Path, primary, history, chemistry, comparison=None, cold=None,
                tolerance_comparison=None):
    # Import only when figures are requested, so --no-plots works headlessly.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    times=history['time_s']
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    ax=axes[0,0]
    ax.plot(times,history['Tg_max_K'],label='Gas maximum Tg',lw=1.7)
    ax.plot(times,history['Ts_max_K'],label='Solid maximum Ts',lw=1.7)
    if cold is not None:
        ax.plot(cold.t_s,np.max(cold.temperature_K,axis=(1,2)),':',color='0.45',label='Cold Tg')
        ax.plot(cold.t_s,np.max(cold.solid_temperature_K,axis=(1,2)),':',color='0.15',label='Cold Ts')
    ax.set(ylabel='Temperature (K)',title='Maximum temperatures')
    ax.legend(fontsize=8)

    ax=axes[0,1]
    ax.plot(times,history['CO2_apparent_outlet_conversion'],color='tab:green')
    ax.set(ylabel='1 - F_CO2,out / F_CO2,in',title='Apparent outlet CO2 conversion')
    ax.text(.02,.03,'Includes transient inventory effects',transform=ax.transAxes,fontsize=8,color='0.4')

    ax=axes[1,0]
    ax.plot(times,history['solid_hotspot_z_m'],label='Solid hotspot axial z')
    ax.plot(times,history['solid_hotspot_r_m'],label='Solid hotspot radial r')
    ax.set(xlabel='Physical time (s)',ylabel='Position (m)',title='Solid hot-spot location')
    ax.legend(fontsize=8)

    ax=axes[1,1]
    ax.plot(chemistry['sample_time_s'],chemistry['rate_max_mol_m3cat_s'],marker='o',ms=3)
    ax.set(xlabel='Physical time (s)',ylabel='mol / (m3 catalyst s)',title='Maximum pellet reaction rate')
    for axis in axes.ravel():axis.grid(alpha=.2)
    fig.savefig(str(stem)+'_traces.png',dpi=160)
    plt.close(fig)

    if comparison is not None:
        fig,axes=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
        axes[0].semilogy(times,np.maximum(comparison['Tg_max_abs_difference_by_time_K'],1e-15),label='|Delta Tg| max')
        axes[0].semilogy(times,np.maximum(comparison['Ts_max_abs_difference_by_time_K'],1e-15),label='|Delta Ts| max')
        axes[0].set(ylabel='Absolute temperature difference (K)',title='Cold versus warm BDF')
        axes[0].legend()
        axes[1].semilogy(times,np.maximum(comparison['C_max_abs_difference_by_time_mol_m3'],1e-15),color='tab:purple')
        axes[1].set(xlabel='Physical time (s)',ylabel='Maximum concentration difference (mol/m3)')
        for axis in axes:axis.grid(alpha=.2)
        fig.savefig(str(stem)+'_comparison.png',dpi=160)
        plt.close(fig)

    if tolerance_comparison is not None:
        fig,axes=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
        axes[0].semilogy(times,np.maximum(tolerance_comparison['Tg_max_abs_difference_by_time_K'],1e-15),
                         label='Gas temperature')
        axes[0].semilogy(times,np.maximum(tolerance_comparison['Ts_max_abs_difference_by_time_K'],1e-15),
                         label='Solid temperature')
        axes[0].set(ylabel='Absolute temperature difference (K)',title='Base warm versus 10x tighter BDF')
        axes[0].legend()
        axes[1].semilogy(times,np.maximum(tolerance_comparison['C_max_abs_difference_by_time_mol_m3'],1e-15),
                         color='tab:purple')
        axes[1].set(xlabel='Physical time (s)',ylabel='Maximum concentration difference (mol/m3)')
        for axis in axes:axis.grid(alpha=.2)
        fig.savefig(str(stem)+'_tolerance.png',dpi=160)
        plt.close(fig)


def run_stage10f(*,grid=3,film=False,t_end=0.002,outputs=25,max_step=None,
                 rtol=1e-5,atol=1e-7,pellet_shells=4,warm_only=False,
                 rate_samples=15,audit_samples=3,plots=True,output_dir='results',
                 tight_reference=False):
    if grid<2 or grid>5:
        raise ValueError('Pilot tests support --grid 2 to 5')
    if outputs<2 or pellet_shells<2 or rate_samples<1 or audit_samples<0:
        raise ValueError('Require outputs>=2, pellet_shells>=2, rate_samples>=1, audit_samples>=0')
    if not (np.isfinite(t_end) and t_end>0 and np.isfinite(rtol) and rtol>0 and np.isfinite(atol) and atol>0):
        raise ValueError('Require positive finite t_end, rtol and atol')
    if max_step is not None and not (np.isfinite(max_step) and max_step>0):
        raise ValueError('max_step must be positive or omitted')
    common=dict(film=film,grid=grid,nr_pellet=pellet_shells,
                fast_kinetics=True,fast_jacobian=True,
                t_end_s=float(t_end),n_time_outputs=int(outputs),
                max_step_s=max_step,time_rtol=float(rtol),time_atol=float(atol))
    cold=None
    cold_elapsed=None
    cold_nfev=None
    if not warm_only:
        print(f'Starting cold BDF: grid={grid}x{grid}, film={film}, t_end={t_end:g} s',flush=True)
        _,cold,cold_elapsed=_run(**common,warm_start=False)
        cold_nfev=int(cold.nfev)
        print(f'Cold done: wall={cold_elapsed:.3f} s, nfev={cold_nfev}',flush=True)

    print(f'Starting warm BDF: grid={grid}x{grid}, film={film}, t_end={t_end:g} s',flush=True)
    model,warm,warm_elapsed=_run(**common,warm_start=True)
    print(f'Warm done: wall={warm_elapsed:.3f} s, nfev={warm.nfev}',flush=True)
    reference=None
    reference_elapsed=None
    reference_difference=None
    if tight_reference:
        tightened=dict(common)
        tightened['time_rtol']=float(rtol)/10.
        tightened['time_atol']=float(atol)/10.
        tightened['max_step_s']=None if max_step is None else max_step/2.
        print('Starting tighter BDF reference (warm start; rtol/10, atol/10)...',flush=True)
        _,reference,reference_elapsed=_run(**tightened,warm_start=True)
        reference_difference=compare_histories(model,warm,reference)
        print(f'Tighter reference done: wall={reference_elapsed:.3f} s; '
              f'max |Delta Tg|={_difference_summary(reference_difference)["max_abs_Tg_difference_K"]:.3e} K',flush=True)
    history=history_from_result(model,warm)
    difference=compare_histories(model,cold,warm) if cold is not None else None
    print('Re-evaluating kinetics and conservation budgets at saved snapshots...',flush=True)
    chemistry=kinetic_and_budget_samples(model,warm,rate_samples=rate_samples,audit_samples=audit_samples)

    comparison=_difference_summary(difference)
    if comparison is not None:
        print(f'Max over ALL saved times: |Delta Tg|={comparison["max_abs_Tg_difference_K"]:.3e} K, '
              f'|Delta Ts|={comparison["max_abs_Ts_difference_K"]:.3e} K, '
              f'|Delta C|={comparison["max_abs_C_difference_mol_m3"]:.3e} mol/m3',flush=True)
    if chemistry['budgets']:
        max_mass_defect=max(b['max_species_rate_defect_mol_s'] for b in chemistry['budgets'])
        max_energy_defect=max(abs(b['total_energy_rate_defect_W']) for b in chemistry['budgets'])
        print(f'Budget checks: max species defect={max_mass_defect:.3e} mol/s, '
              f'max energy defect={max_energy_defect:.3e} W',flush=True)
    else:
        max_mass_defect=None
        max_energy_defect=None
        print('Budget checks: skipped (--audit-samples 0)',flush=True)

    duration_tag=f'{t_end:g}'.replace('-','m').replace('.','p').replace('+','')
    directory=Path(output_dir)
    directory.mkdir(exist_ok=True,parents=True)
    stem=directory/f'stage10f_{"film" if film else "nofilm"}_{grid}x{grid}_t{duration_tag}s'
    arrays=dict(history)
    arrays.update({
        'gas_temperature_warm_K':warm.temperature_K,
        'solid_temperature_warm_K':warm.solid_temperature_K,
        'sampled_rate_time_s':chemistry['sample_time_s'],
        'sampled_rate_max_mol_m3cat_s':chemistry['rate_max_mol_m3cat_s'],
        'sampled_CO2_reaction_consumption_mol_s':chemistry['CO2_reaction_consumption_mol_s'],
    })
    for name in model.species_order:
        arrays[f'C_warm_{name}_mol_m3']=warm.concentration_mol_m3[name]
    if cold is not None:
        arrays['gas_temperature_cold_K']=cold.temperature_K
        arrays['solid_temperature_cold_K']=cold.solid_temperature_K
        arrays.update(difference)
        for name in model.species_order:
            arrays[f'C_cold_{name}_mol_m3']=cold.concentration_mol_m3[name]
    if reference is not None:
        arrays['gas_temperature_tight_K']=reference.temperature_K
        arrays['solid_temperature_tight_K']=reference.solid_temperature_K
        arrays.update({f'tight_{name}':values for name,values in reference_difference.items()})
    np.savez_compressed(str(stem)+'.npz',**arrays)
    summary={
        'grid':[grid,grid],'pellet_shells':pellet_shells,'film':film,
        't_end_s':float(t_end),'n_time_outputs':outputs,'rtol':rtol,'atol':atol,
        'max_step_s':max_step,'warm_only':warm_only,
        'wall_cold_s':cold_elapsed,'wall_warm_s':warm_elapsed,
        'speedup_cold_over_warm':(cold_elapsed/warm_elapsed if cold_elapsed is not None else None),
        'BDF_nfev_cold':cold_nfev,'BDF_nfev_warm':int(warm.nfev),
        'Tg_max_final_K':float(history['Tg_max_K'][-1]),
        'Ts_max_final_K':float(history['Ts_max_K'][-1]),
        'Ts_max_over_time_K':float(np.max(history['Ts_max_K'])),
        'solid_hotspot_final_z_m':float(history['solid_hotspot_z_m'][-1]),
        'solid_hotspot_final_r_m':float(history['solid_hotspot_r_m'][-1]),
        'CO2_apparent_conversion_final':_number(history['CO2_apparent_outlet_conversion'][-1]),
        'rate_max_sampled_mol_m3cat_s':float(np.max(chemistry['rate_max_mol_m3cat_s'])),
        'max_species_rate_defect_mol_s':max_mass_defect,
        'max_energy_rate_defect_W':max_energy_defect,
        'budget_snapshots':chemistry['budgets'],
        'cold_warm_comparison':comparison,
        'tighter_BDF_reference':(None if reference is None else {
            'rtol':float(rtol)/10.,'atol':float(atol)/10.,
            'max_step_s':None if max_step is None else max_step/2.,
            'wall_seconds':reference_elapsed,'nfev':int(reference.nfev),
            'comparison_to_base_warm':_difference_summary(reference_difference),
        }),
        'limitations':('Only pilot-grid performance and numerical verification. '
            'Pellets are quasi-steady and isothermal with equal effective diffusivities and simplified Stefan flow. '
            'Apparent outlet conversion includes transient inventory effects; it is NOT instantaneous reaction extent. '
            'Neither spatial/time-step convergence nor physical ignition/extinction validation has been established.'),
    }
    if plots:
        _draw_plots(stem,warm,history,chemistry,difference,cold,reference_difference)
    (Path(str(stem)+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    print('Saved:',str(stem)+'.json',str(stem)+'.npz',flush=True)
    if plots:
        print('Plots:',str(stem)+'_traces.png',
              str(stem)+'_comparison.png' if cold is not None else '(no cold comparison)',
              str(stem)+'_tolerance.png' if reference is not None else '(no tighter reference)',flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid',type=int,default=3)
    parser.add_argument('--film',action='store_true')
    parser.add_argument('--t-end',type=float,default=0.002,help='Physical end time in seconds')
    parser.add_argument('--outputs',type=int,default=25,help='Stored output times, not fixed BDF steps')
    parser.add_argument('--max-step',type=float,default=None,help='Optional BDF maximum physical time step')
    parser.add_argument('--rtol',type=float,default=1e-5)
    parser.add_argument('--atol',type=float,default=1e-7)
    parser.add_argument('--pellet-shells',type=int,default=4)
    parser.add_argument('--warm-only',action='store_true',help='Skip the potentially expensive cold baseline')
    parser.add_argument('--tight-reference',action='store_true',
                        help='Add warm run with 10x stricter BDF tolerances; optional convergence sensitivity')
    parser.add_argument('--rate-samples',type=int,default=15)
    parser.add_argument('--audit-samples',type=int,default=3)
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args()
    run_stage10f(grid=args.grid,film=args.film,t_end=args.t_end,outputs=args.outputs,
                 max_step=args.max_step,rtol=args.rtol,atol=args.atol,pellet_shells=args.pellet_shells,
                 warm_only=args.warm_only,rate_samples=args.rate_samples,
                 audit_samples=args.audit_samples,plots=not args.no_plots,
                 tight_reference=args.tight_reference)


if __name__=='__main__':
    main()
