"""Stage 9: local Thiele pellet effectiveness, alone and combined with gas film.

Run: uv run python run_transient_stage9.py
Outputs: results/transient_stage9_pellet_comparison.npz/.json
Defaults to 0.01 s for a faster four-case smoke test; use --full for 0.05 s.
Scientific status: spherical first-order SURROGATE; NOT multicomponent pellet BVP.
"""
from __future__ import annotations
from pathlib import Path
import json
import argparse
import numpy as np
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot


def build(film: bool, pellet: bool, *, t_end_s: float = 0.01):
    cfg=FullChemistry2DConfig.from_flat(
        solver_type='transient_mol',algorithm_mode='normal',Nz=5,Nr=3,
        radial_discretization='fvm',flow_model='ergun_eos',energy_model='two_temperature',
        reaction_enabled=True,gas_solid_heat_transfer_W_m3_K=1e5,
        reaction_energy_split='donor_enthalpy',
        initial_solid_temperature_K=550.,
        mass_transfer_model='film' if film else 'none',gas_solid_mass_transfer_m_s=0.002,
        pellet_model='spherical_first_order' if pellet else 'none',
        pellet_effective_diffusivity_m2_s=1e-7,
        t_start_s=0,t_end_s=t_end_s,n_time_outputs=41,
        time_solver_method='BDF',time_solver_rtol=2e-6,time_solver_atol=2e-8,
        time_solver_max_step_s=0.005)
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2,T_cool=500.,h_wall=350.),
        2.0,0.025,config_2d=cfg)


def final_terms(model,result):
    op=TwoTemperatureErgunEOSSpatialRHS(model)
    c=np.stack([result.concentration_mol_m3[name][-1] for name in model.species_order])
    audit=audit_two_temperature_snapshot(op,c,result.temperature_K[-1],result.solid_temperature_K[-1])
    return op,audit


def main():
    parser=argparse.ArgumentParser(description='Pellet Thiele sensitivity with Patch 8.2 donor enthalpy')
    parser.add_argument('--full',action='store_true',help='Run the longer 0.05 s comparison')
    args=parser.parse_args()
    t_end_s=0.05 if args.full else 0.01
    definitions=[('intrinsic',False,False),('film_only',True,False),
                 ('pellet_only',False,True),('film_and_pellet',True,True)]
    sols={};ops={};budgets={}
    for name,film,pellet in definitions:
        print(f'[{name}] solving...',flush=True)
        model=build(film,pellet,t_end_s=t_end_s)
        sols[name]=model.solve()
        ops[name],budgets[name]=final_terms(model,sols[name])
    v={}
    for name,_,_ in definitions:
        op=ops[name];res=sols[name];b=budgets[name]
        v[f'{name}_nfev']=int(res.nfev)
        v[f'{name}_final_Tg_max_K']=float(np.max(res.temperature_K[-1]))
        v[f'{name}_final_Ts_max_K']=float(np.max(res.solid_temperature_K[-1]))
        v[f'{name}_final_rate_max_mol_m3cat_s']=float(np.max(op.last_rate_mol_m3_s))
        v[f'{name}_max_species_rate_defect_mol_s']=float(np.max(np.abs(b.species_balance_rate_error_mol_s)))
        v[f'{name}_energy_rate_defect_W']=float(abs(b.total_energy_balance_rate_error_W))
    pp=sols['film_and_pellet']
    v['film_and_pellet_eta_min']=float(np.min(pp.final_pellet_effectiveness_factor))
    v['film_and_pellet_eta_max']=float(np.max(pp.final_pellet_effectiveness_factor))
    v['film_and_pellet_phi_max']=float(np.max(pp.final_pellet_thiele_modulus))
    v['reaction_energy_split']='donor_enthalpy'
    v['t_end_s']=t_end_s
    v['effective_diffusivity_m2_s']=1e-7
    v['pellet_diameter_m']=2e-3
    v['assumptions']='Thiele sphere first-order local surrogate based on net rate and limiting reactant; NOT nonlinear multicomponent intrapellet PDE; no pellet heat gradients/storage; equal film k; Ergun/EOS; no experimental validation'
    out=Path('results/transient_stage9_pellet_comparison.npz')
    out.parent.mkdir(exist_ok=True,parents=True)
    arrays={'t_s':pp.t_s,'z_m':pp.z_m,'r_m':pp.r_m,
            'final_effectiveness':pp.final_pellet_effectiveness_factor,
            'final_thiele_modulus':pp.final_pellet_thiele_modulus}
    for name,_,_ in definitions:
        res=sols[name]
        arrays[f'{name}_gas_temperature_K']=res.temperature_K
        arrays[f'{name}_solid_temperature_K']=res.solid_temperature_K
        arrays[f'{name}_final_rate_mol_m3cat_s']=ops[name].last_rate_mol_m3_s
    np.savez_compressed(out,**arrays)
    out.with_suffix('.json').write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')
    for k,vl in v.items():print(f'{k}: {vl}')
    print('Saved:',out)

if __name__=='__main__':main()
