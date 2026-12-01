"""Patch 8.1 compare internal-energy vs interfacial-enthalpy splits.

This is a *model-form sensitivity study*, not proof that one split is fully
physical.  Both conserve Ugas + Usolid; Ergun remains quasi-steady and gas
momentum/kinetic-energy transfer at the interface is not yet resolved.
Run: uv run python run_energy_split_patch81.py
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from dataclasses import replace
from scipy.integrate import solve_ivp
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig,FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_state import pack_two_temperature,unpack_two_temperature
from src.models.reactor_2d.solvers.transient._two_temperature_verification import audit_two_temperature_snapshot

T_END=0.05

def make_model(split,reacting=True,h_wall=350.):
    cfg=FullChemistry2DConfig.from_flat(
        solver_type="transient_mol",algorithm_mode="normal",Nz=8,Nr=4,
        radial_discretization="fvm",flow_model="ergun_eos",
        energy_model="two_temperature",reaction_energy_split=split,
        reaction_enabled=reacting,mass_transfer_model="none",
        gas_solid_heat_transfer_W_m3_K=1e5,initial_solid_temperature_K=550.,
        t_start_s=0.,t_end_s=T_END,n_time_outputs=11,
        time_solver_method="BDF",time_solver_rtol=2e-6,
        time_solver_atol=2e-8,time_solver_max_step_s=0.005)
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2,T_cool=500.,h_wall=h_wall),
        2.,0.025,config_2d=cfg)


def run_case(label,split,flow="ergun_eos",reacting=True,h_wall=350.):
    model=make_model(split,reacting=reacting,h_wall=h_wall)
    op=TwoTemperatureErgunEOSSpatialRHS(model,reaction_enabled=reacting)
    c0,tg0,ts0=op.initial_two_temperature_fields()
    orig_snapshot=op.flow.snapshot
    if flow=="fixed":
        face0=orig_snapshot(c0,tg0).face_velocity_m_s.copy()
        def fixed(c,t):
            return replace(orig_snapshot(c,t),face_velocity_m_s=face0)
        op.flow.snapshot=fixed
    elif flow=="closed":
        def closed(c,t):
            snap=orig_snapshot(c,t)
            return replace(snap,face_velocity_m_s=np.zeros_like(snap.face_velocity_m_s))
        op.flow.snapshot=closed
        op.dax=op.dr_species=op.lax=op.lr=op.wall_h_eff=0.
    elif flow!="ergun_eos":
        raise ValueError(flow)
    y0=pack_two_temperature(c0,tg0,ts0)
    sol=solve_ivp(op,(0.,T_END),y0,method="BDF",jac_sparsity=op.jac_sparsity(),
                  rtol=2e-6,atol=2e-8,max_step=0.005)
    if not sol.success: raise RuntimeError(f'{label}: {sol.message}')
    c,tg,ts=unpack_two_temperature(sol.y[:,-1],op.ns,op.nz,op.nr)
    budget=audit_two_temperature_snapshot(op,c,tg,ts)
    h_s,_=op.thermo(ts)
    src,_=op.reaction_sources(c,ts,op.last_flow_snapshot.axial_pressure_Pa)
    u_g,_=op.thermo(tg)
    u_g-=8.31446261815324*tg[None,:,:]
    enthalpy_rxn=-np.sum(h_s*src,axis=0)
    internal_rxn=-np.sum(u_g*src,axis=0)
    ix=tuple(map(int,np.unravel_index(np.argmax(tg),tg.shape)))
    record={"case":label,"split":split,"flow":flow,"reacting":reacting,
            "nfev":int(sol.nfev),"Tg_max_K":float(tg.max()),
            "Ts_max_K":float(ts.max()),
            "Ts_minus_Tg_at_Tg_peak_K":float(ts[ix]-tg[ix]),
            "Ts_minus_Tg_min_K":float((ts-tg).min()),
            "Ts_minus_Tg_max_K":float((ts-tg).max()),
            "outlet_P_bar":float(op.last_flow_snapshot.axial_pressure_Pa[-1]/1e5),
            "solid_reaction_source_minmax_W_m3":[float(x) for x in (op.last_reaction_solid_heat_W_m3.min(),op.last_reaction_solid_heat_W_m3.max())],
            "reaction_enthalpy_source_max_W_m3":float(np.max(enthalpy_rxn)),
            "reaction_internal_energy_source_max_W_m3":float(np.max(internal_rxn)),
            "species_rate_defect_mol_s":float(np.max(np.abs(budget.species_balance_rate_error_mol_s))),
            "energy_rate_defect_W":float(abs(budget.total_energy_balance_rate_error_W))}
    print(f'[{label}] nfev={record["nfev"]}; Tg_max={record["Tg_max_K"]:.7f} K; Ts_max={record["Ts_max_K"]:.7f} K; '
          f'min(Ts-Tg)={record["Ts_minus_Tg_min_K"]:+.7f} K; energy rate residual={record["energy_rate_defect_W"]:.3e} W',flush=True)
    return record,dict(C=c,Tg=tg,Ts=ts)


def main():
    print('Patch 8.1 energy allocation study (film OFF), t_end=0.05s')
    cases=[('C_legacy_internal','internal','ergun_eos',True,350.),
           ('C_interface_enthalpy','enthalpy','ergun_eos',True,350.),
           ('B_interface_enthalpy_fixed_flow','enthalpy','fixed',True,350.),
           ('A_interface_enthalpy_closed','enthalpy','closed',True,0.),
           ('D_interface_enthalpy_nonreacting','enthalpy','ergun_eos',False,0.)]
    results={};fields={}
    for label,split,flow,reaction,wall in cases:
        results[label],fields[label]=run_case(label,split,flow,reaction,wall)
    out=Path('results');out.mkdir(exist_ok=True)
    jsonpath=out/'patch81_energy_split_comparison.json'
    jsonpath.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    np.savez_compressed(out/'patch81_energy_split_comparison.npz',
                        **{f'{case}_{key}':arr for case,data in fields.items() for key,arr in data.items()})
    print('Saved:',jsonpath)
    print('NOTE: equal energy-balance closure does not validate pressure-work or interface enthalpy physics.')

if __name__=='__main__':main()
