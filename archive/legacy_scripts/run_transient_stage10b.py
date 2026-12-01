"""Stage 10B: tiny physical-time 2D BDF with independent pellet-FVM per cell.

Run: uv run python run_transient_stage10b.py
Use --film to couple gas film and nonlinear pellet into a *single* local BVP.
The intentionally small 2x2 reactor and 4-shell pellets are a smoke test,
NOT grid-converged quantitative predictions.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig,FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot


def build(pellet='spherical_fvm',film=False, nr_pellet=4, fast_kinetics=True, fast_jacobian=False, grid=2, warm_start=False,
          t_end_s=0.0002, n_time_outputs=2, max_step_s=0.0002, time_rtol=1e-5, time_atol=1e-7,
          inlet_flow_mode='fixed_pressure', outlet_pressure_Pa=None, nz=None, nr=None,
          radial_stretch_power=1.0):
    cfg=FullChemistry2DConfig.from_flat(
        solver_type='transient_mol',algorithm_mode='normal',
        Nz=grid if nz is None else int(nz), Nr=grid if nr is None else int(nr),
        radial_discretization='fvm',radial_stretch_power=radial_stretch_power,
        flow_model='ergun_eos',energy_model='two_temperature',
        inlet_flow_mode=inlet_flow_mode,outlet_pressure_Pa=outlet_pressure_Pa,
        reaction_enabled=True,gas_solid_heat_transfer_W_m3_K=1e5,
        reaction_energy_split='donor_enthalpy',initial_solid_temperature_K=550.,
        mass_transfer_model='film' if film else 'none',gas_solid_mass_transfer_m_s=0.002,
        pellet_model=pellet,pellet_effective_diffusivity_m2_s=1e-7,
        pellet_fvm_radial_cells=nr_pellet,pellet_fvm_fast_kinetics=fast_kinetics,
        pellet_fvm_fast_jacobian=fast_jacobian,
        pellet_fvm_warm_start=warm_start,
        t_start_s=0.,t_end_s=t_end_s,n_time_outputs=n_time_outputs,
        time_solver_method='BDF',time_solver_rtol=time_rtol,time_solver_atol=time_atol,
        time_solver_max_step_s=max_step_s)
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2,T_cool=500.,h_wall=350.),
        2.,0.025,config_2d=cfg)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--film',action='store_true',help='Solve *coupled* film and pore nonlinear balances')
    args=parser.parse_args()
    model=build(film=args.film)
    print('Stage 10B: 2D transient + local nonlinear pellet FVM',flush=True)
    print('film:',args.film,'reactor: 2x2, pellet: 4 shells, t_end: 0.0002 s',flush=True)
    tic=time.perf_counter()
    res=model.solve()
    elapsed=time.perf_counter()-tic
    op=TwoTemperatureErgunEOSSpatialRHS(model)
    c=np.stack([res.concentration_mol_m3[name][-1] for name in model.species_order])
    audit=audit_two_temperature_snapshot(op,c,res.temperature_K[-1],res.solid_temperature_K[-1])
    final={
        'model':'stage10b_coupled_fvm','film':args.film,
        'reactor_grid':[2,2], 'pellet_radial_cells':4,'t_end_s':0.0002,
        'reaction_energy_split':'donor_enthalpy',
        'BDF_nfev':int(res.nfev), 'wall_seconds':float(elapsed),
        'Tg_final_max_K':float(np.max(res.temperature_K[-1])),
        'Ts_final_max_K':float(np.max(res.solid_temperature_K[-1])),
        'rate_final_max_mol_m3cat_s':float(np.max(res.final_pellet_fvm_mean_rate_mol_m3cat_s)),
        'eta_final_min':float(np.min(res.final_pellet_effectiveness_factor)),
        'eta_final_max':float(np.max(res.final_pellet_effectiveness_factor)),
        'max_pellet_species_residual_mol_m3_s':float(res.final_pellet_fvm_max_species_residual_mol_m3_s),
        'max_film_residual_mol_m2_s':float(res.final_pellet_fvm_max_film_residual_mol_m2_s),
        'max_species_rate_defect_mol_s':float(np.max(np.abs(audit.species_balance_rate_error_mol_s))),
        'energy_rate_defect_W':float(abs(audit.total_energy_balance_rate_error_W)),
        'limitations':'Quasi-steady isothermal pellet, equal D and film k; simplified Stefan; no pellet heat/storage; 2x2/4-shell grid not converged; EOS/Ergun and interface closure not experimentally validated.',
    }
    for key,value in final.items():print(f'{key}: {value}',flush=True)
    target=Path('results')/('stage10b_film_and_pellet' if args.film else 'stage10b_pellet_only')
    target.parent.mkdir(exist_ok=True,parents=True)
    target.with_suffix('.json').write_text(json.dumps(final,indent=2,allow_nan=False),encoding='utf-8')
    np.savez_compressed(target.with_suffix('.npz'),
        t_s=res.t_s,gas_temperature_K=res.temperature_K,solid_temperature_K=res.solid_temperature_K,
        final_rate_mol_m3cat_s=res.final_pellet_fvm_mean_rate_mol_m3cat_s,
        final_effectiveness=res.final_pellet_effectiveness_factor,
        final_solver_nfev=res.final_pellet_fvm_solver_nfev,
        final_surface_concentration_mol_m3=np.stack([res.final_surface_concentration_mol_m3[name] for name in model.species_order])
        if res.final_surface_concentration_mol_m3 is not None else np.empty((0,2,2)))
    print('Saved:',target.with_suffix('.npz'),flush=True)

if __name__=='__main__':main()
