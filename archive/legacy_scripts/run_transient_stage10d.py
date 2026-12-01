"""Patch 10D — compare structured pellet Jacobian to legacy finite differences.

Default only benchmarks four local pellets; --full additionally compares
complete BDF integrations. --grid=3 or 4 is allowed with --full, but nested
pellet BVPs may become expensive; no claims of physical grid convergence.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from archive.legacy_scripts.run_transient_stage10b import build
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._pellet_fvm_coupled import CoupledNonlinearPelletFVM


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--film',action='store_true')
    parser.add_argument('--full',action='store_true',help='Compare both complete BDF runs.')
    parser.add_argument('--grid',type=int,default=2,help='Square reactor grid for full BDF, default 2.')
    args=parser.parse_args()
    if args.grid < 2 or args.grid > 5:
        parser.error('Use --grid between 2 and 5 for the pilot tests')
    model=build(film=args.film,grid=args.grid)
    op=TwoTemperatureErgunEOSSpatialRHS(model)
    c,tg,ts=op.initial_two_temperature_fields()
    p=op.flow.snapshot(c,tg).axial_pressure_Pa
    opts=dict(diffusivity_m2_s=1e-7,n_radial_cells=4,
              mass_transfer_m_s=0.002 if args.film else None)
    results=[]
    for enabled in (False,True):
        runner=CoupledNonlinearPelletFVM(model,fast_jacobian=enabled,**opts)
        start=perf_counter()
        result=runner.evaluate(c,ts,p)
        elapsed=perf_counter()-start
        results.append((elapsed,result))
        print(f'local film={args.film}, grid={args.grid}x{args.grid}, structured_jac={enabled}: '
              f'wall_seconds={elapsed:.5f}, max_rate={result.rate_mol_m3_catalyst_s.max():.10f}, '
              f'max_pellet_residual={result.max_species_balance_residual_mol_m3_s:.3e}',flush=True)
    (slow_time,slow),(fast_time,fast)=results
    print(f'local speedup: {slow_time/fast_time:.2f} x',flush=True)
    print(f'max |rate difference|: {np.max(np.abs(slow.rate_mol_m3_catalyst_s-fast.rate_mol_m3_catalyst_s)):.3e}',flush=True)
    report={ 'film':args.film, 'reactor_grid':args.grid, 'local_seconds_standard':slow_time,
             'local_seconds_structured':fast_time, 'local_speedup':slow_time/fast_time,
             'max_rate_difference':float(np.max(np.abs(slow.rate_mol_m3_catalyst_s-fast.rate_mol_m3_catalyst_s))) }
    if args.full:
        sims=[]
        for enabled in (False,True):
            print(f'Starting full BDF, structured_jac={enabled}, grid={args.grid}x{args.grid} ...',flush=True)
            m=build(film=args.film,fast_jacobian=enabled,grid=args.grid)
            start=perf_counter()
            result=m.solve()
            elapsed=perf_counter()-start
            sims.append((elapsed,result))
            print(f'full BDF structured_jac={enabled}: wall_seconds={elapsed:.3f}, nfev={result.nfev}, '
                  f'Tg_max={result.temperature_K[-1].max():.10f} K, '
                  f'Ts_max={result.solid_temperature_K[-1].max():.10f} K, '
                  f'rate_max={result.final_pellet_fvm_mean_rate_mol_m3cat_s.max():.10f}',flush=True)
        (tslow,rslow),(tfast,rfast)=sims
        report['full_seconds_standard']=tslow
        report['full_seconds_structured']=tfast
        report['full_speedup']=tslow/tfast
        report['max_Tg_difference_K']=float(np.max(np.abs(rslow.temperature_K-rfast.temperature_K)))
        report['max_Ts_difference_K']=float(np.max(np.abs(rslow.solid_temperature_K-rfast.solid_temperature_K)))
        report['max_rate_final_difference']=float(np.max(np.abs(
            rslow.final_pellet_fvm_mean_rate_mol_m3cat_s-rfast.final_pellet_fvm_mean_rate_mol_m3cat_s)))
        print(f'full BDF speedup: {tslow/tfast:.2f} x',flush=True)
        print(f'max |Tg difference|: {report["max_Tg_difference_K"]:.3e} K',flush=True)
        print(f'max |Ts difference|: {report["max_Ts_difference_K"]:.3e} K',flush=True)
    output=Path('results') / f'stage10d_jacobian_{"film" if args.film else "nofilm"}_{args.grid}x{args.grid}.json'
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,indent=2),encoding='utf8')
    print('Saved:',output)
    print('Verification only: no grid convergence or interface/kinetics experimental validation.')

if __name__=='__main__':main()
