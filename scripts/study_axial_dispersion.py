"""Run from the root of the variable-properties project with uv run python."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from src.workflows.pseudohomogeneous_1d import build
from src.chemistry import MixtureState, RGAS


def run(case, nz):
    cfg = json.loads(Path('configs/reference_430K.json').read_text())
    cfg['axial_dispersion_model'] = 'scaled'
    cfg['reactor']['Nz'] = nz
    cfg, model, op = build(cfg)
    feed = cfg['feed']
    temp = feed['temperature_K']
    p = feed['pressure_bar'] * 1e5
    gas = model.catalog.mixture_properties(MixtureState(p,temp,feed['mole_fractions']))
    u = feed['total_molar_flow_mol_s'] * RGAS * temp / (p*model.inputs.geometry.cross_section_area_m2)
    dp = cfg['reactor']['particle_diameter_m']
    dm = 1e-7*temp**1.75*np.sqrt(1/2.016+1/44.01)/((p/101325)*(7.07**(1/3)+26.9**(1/3))**2)
    stagnant = 7*gas.conductivity_W_per_m_K
    mechanical = .5*gas.density_kg_per_m3*gas.cp_mass_J_per_kg_K*u*dp
    op.dax = (20*dm+.5*u*dp)/op.eps if case in ('mass','both') else 0.
    op.lax = stagnant + (mechanical if case in ('heat','both') else 0.)
    if case == 'zero':
        op.lax = 0.
    # Freeze only the axial dispersion coefficients for this inlet-value sensitivity.
    # Flow and pellet property evaluations retain their usual state dependence.
    snapshot = op.flow.snapshot
    def fixed_dispersion(c,t):
        state = snapshot(c,t)
        op.flow.d_ratio = np.ones_like(t)
        op.flow.k_ratio = np.ones_like(t)
        return state
    op.flow.snapshot = fixed_dispersion
    c0,t0 = op.initial_fields()
    time = cfg['time']
    sol = solve_ivp(op,(0,time['t_end_s']),np.r_[c0.ravel(),t0.ravel()],method='BDF',
                    t_eval=np.linspace(0,time['t_end_s'],time['outputs']),rtol=time['rtol'],
                    atol=time['atol'],max_step=time['max_step_s'],jac_sparsity=op.jac_sparsity())
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.y.T.reshape(-1,6,nz,1)
    conversion = []
    for state in y:
        c,t = state[:5],state[5]
        flow = op.flow.snapshot(c,t)
        flux = op._convective_flux(c,flow.face_velocity_m_s)
        conversion.append(1-flux[0,-1,0]/flux[0,0,0])
    dest = Path('results/axial_dispersion')
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/f'{case}_{nz}.npz',time_s=sol.t,z_m=op.z,T_K=y[:,5,:,0],
                        conversion=conversion,D_ax=op.dax,k_ax=op.lax,D_m=dm)
    print(case,nz,op.dax,op.lax,dm,y[-1,5].max()-273.15,conversion[-1],flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case',choices=['zero','base','mass','heat','both'],default='both')
    parser.add_argument('--nz',type=int,default=128)
    args = parser.parse_args()
    run(args.case,args.nz)
