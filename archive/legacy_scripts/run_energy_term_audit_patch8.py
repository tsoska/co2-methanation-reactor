"""Patch 8: decompose gas-temperature RHS into conservative FV contributions.

No project source modifications. Compares fixed and Ergun/EOS flow, with and
without reaction. Print gas temperature-rate budget at the warmest-gas cell.
Run from methanation_reactor root:
    uv run python run_energy_term_audit_patch8.py

CAUTION: This tests algebraic and numerical energy-term contributions. It is
not independent validation of the physical energy closure.
"""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from scipy.integrate import solve_ivp
from src.chemistry import RGAS
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_state import pack_two_temperature, unpack_two_temperature

T_END = 0.05


def make_model(reacting, wall_h):
    cfg = FullChemistry2DConfig.from_flat(
        solver_type='transient_mol', algorithm_mode='normal',
        Nz=8, Nr=4, radial_discretization='fvm',
        flow_model='ergun_eos', energy_model='two_temperature',
        reaction_enabled=reacting, mass_transfer_model='none',
        gas_solid_heat_transfer_W_m3_K=1e5, initial_solid_temperature_K=550.0,
        t_start_s=0.0, t_end_s=T_END, n_time_outputs=11,
        time_solver_method='BDF', time_solver_rtol=2e-6,
        time_solver_atol=2e-8, time_solver_max_step_s=0.005,
    )
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2, T_cool=500.0, h_wall=wall_h),
        2.0, 0.025, config_2d=cfg)


def split_terms(op, c, tg, ts):
    """Decompose exact implemented Tg RHS; no alterations of the equations."""
    snap = op.flow.snapshot(c, tg)
    adv, dax, rad = op._transport_fluxes(c, snap.face_velocity_m_s)
    zero_rad = np.zeros_like(rad)
    zero_z = np.zeros_like(adv)
    src, _ = op.reaction_sources(c, ts, snap.axial_pressure_Pa)
    dc_adv = op._divergence(adv, zero_rad)/op.eps
    dc_diff = op._divergence(dax, rad)/op.eps
    dc_rxn = src/op.eps
    tadv, tdiff, trad = op._temperature_faces(tg, snap.face_velocity_m_s)
    hadv, _ = op.thermo(tadv)
    hdiff, _ = op.thermo(tdiff)
    hrad, _ = op.thermo(trad)
    Eadv = op._divergence(np.sum(hadv*adv, axis=0),np.zeros((op.nz,op.nr+1)))
    Ediff = op._divergence(np.sum(hdiff*dax,axis=0),np.sum(hrad*rad,axis=0))
    h, cp = op.thermo(tg)
    u = h-RGAS*tg[None,:,:]
    gas_cv = op.eps*np.sum(np.maximum(c,0.0)*(cp-RGAS),axis=0)
    dt_adv = (Eadv-op.eps*np.sum(u*dc_adv,axis=0))/gas_cv
    dt_diff = (Ediff-op.eps*np.sum(u*dc_diff,axis=0))/gas_cv
    dt_rxn = (np.sum(u*src,axis=0)-op.eps*np.sum(u*dc_rxn,axis=0))/gas_cv
    dt_exchange = op.hgs_av*(ts-tg)/gas_cv
    reconstructed = dt_adv+dt_diff+dt_rxn+dt_exchange
    dc_full, dtg_full, dts_full = op.terms_two_temperature(c,tg,ts)
    err=float(np.max(np.abs(reconstructed-dtg_full)))
    if err>1e-7:  # sensitive to numerical cancellation, not solver tolerances
        raise AssertionError(f'Incorrect audit decomposition: max residual={err:.4e} K/s')
    return dict(
        dT_adv=dt_adv, dT_diff=dt_diff, dT_rxn=dt_rxn,
        dT_exchange=dt_exchange, dT_total=dtg_full, dTs=dts_full,
        pressure=snap.axial_pressure_Pa, velocity=snap.face_velocity_m_s,
        gas_cv=gas_cv, dc_total=dc_full,
        closure_error=err,
    )


def solve_and_audit(label, *, reacting, h_wall, flow_mode):
    model=make_model(reacting,h_wall)
    op=TwoTemperatureErgunEOSSpatialRHS(model, reaction_enabled=reacting)
    c0,tg0,ts0=op.initial_two_temperature_fields()
    if flow_mode=='fixed':
        original_snapshot=op.flow.snapshot
        v0=original_snapshot(c0,tg0).face_velocity_m_s.copy()
        def fixed_velocity(c,tg):
            snap=original_snapshot(c,tg)
            return replace(snap,face_velocity_m_s=v0)
        op.flow.snapshot=fixed_velocity
    elif flow_mode!='ergun_eos':
        raise ValueError(flow_mode)
    y0=pack_two_temperature(c0,tg0,ts0)
    sol=solve_ivp(op,(0.0,T_END),y0,method='BDF',
                  rtol=2e-6,atol=2e-8,max_step=0.005,
                  jac_sparsity=op.jac_sparsity())
    if not sol.success:
        raise RuntimeError(sol.message)
    c,tg,ts=unpack_two_temperature(sol.y[:,-1],op.ns,op.nz,op.nr)
    terms=split_terms(op,c,tg,ts)
    ix=tuple(int(x) for x in np.unravel_index(np.argmax(tg),tg.shape))
    ix_maxadv=tuple(int(x) for x in np.unravel_index(np.argmax(terms['dT_adv']),tg.shape))
    print('\n'+label+f' | nfev={sol.nfev} | final peak Tg cell (z,r)={ix}')
    print(f'  Tg_max={tg[ix]:.9f} K, Ts_at_same_cell={ts[ix]:.9f} K, Ts-Tg={ts[ix]-tg[ix]:+.6f} K')
    print(f'  axial pressure at cell={terms["pressure"][ix[0]]/1e5:.6f} bar')
    print(f'  adjacent face velocities u_in={terms["velocity"][ix[0]]:.6f}, u_out={terms["velocity"][ix[0]+1]:.6f} m/s')
    for key in ['dT_adv','dT_diff','dT_rxn','dT_exchange','dT_total','dTs']:
        a=terms[key]
        print(f'  {key:>14s}: at cell {a[ix]:+12.6f} K/s; range [{np.min(a):+.6f},{np.max(a):+.6f}]')
    print(f'  max advection heating occurs at cell={ix_maxadv}; source={terms["dT_adv"][ix_maxadv]:.6f} K/s')
    print(f'  gas cv at Tg peak = {terms["gas_cv"][ix]:.5g} J/m3bed/K')
    print(f'  reconstruction residual = {terms["closure_error"]:.3e} K/s')
    return {
        'case':label,'nfev':int(sol.nfev),'Tg_max_K':float(tg[ix]),
        'Ts_at_Tg_peak_K':float(ts[ix]),'peak_cell_z_r':list(ix),
        'outlet_pressure_bar':float(terms['pressure'][-1]/1e5),
        'velocity_faces_m_s':[float(x) for x in terms['velocity']],
        'at_gas_peak_K_s':{k:float(terms[k][ix]) for k in
                         ['dT_adv','dT_diff','dT_rxn','dT_exchange','dT_total','dTs']},
        'source_max_advection_heating_K_s':float(np.max(terms['dT_adv'])),
        'gas_cv_at_peak_J_m3_K':float(terms['gas_cv'][ix]),
        'decomposition_error_K_s':terms['closure_error'],
    }


def main():
    print('Patch 8 energy term audit, t_end=0.05 s; mass-transfer film OFF')
    r=[]
    r.append(solve_and_audit('B: reacting, fixed velocity',reacting=True,h_wall=350.,flow_mode='fixed'))
    r.append(solve_and_audit('C: reacting, Ergun EOS',reacting=True,h_wall=350.,flow_mode='ergun_eos'))
    r.append(solve_and_audit('D: no reaction, Ergun EOS',reacting=False,h_wall=0.,flow_mode='ergun_eos'))
    output=Path('results/energy_term_audit_patch8.json')
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(r,indent=2),encoding='utf-8')
    print('\nSaved:',output)
    print('Interpretation: dT_adv is net gas enthalpy advection including the')
    print('species-accumulation correction. Reaction source cancels in the gas')
    print('temperature equation BY CONSTRUCTION of the current two-T closure.')
    print('A large dT_adv alone does not establish physical correctness.')

if __name__=='__main__':
    main()
