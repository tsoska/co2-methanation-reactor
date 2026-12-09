"""Thermally heterogeneous 1D reference case. Run from the project root."""
from pathlib import Path
import argparse
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags, kron
from src.workflows.pseudohomogeneous_1d import build
from src.chemistry import RGAS


def simulate(config, destination):
    cfg, model, op = build(config)
    c0, t0 = op.initial_fields()
    # Wakao et al. (1979), doi:10.1016/0009-2509(79)85064-2.
    # The reference configuration supplies a constant volumetric coefficient.
    hgs = cfg['thermal']['gas_solid_heat_transfer_W_m3_K']
    area = model.inputs.geometry.cross_section_area_m2
    def terms(y, diagnostics=False):
        state = y.reshape(7, op.nz, 1)
        c, tg, ts = state[:5], state[5], state[6]
        snap = op.flow.snapshot(c, tg)
        vel = snap.face_velocity_m_s
        adv, disp, _ = op._transport_fluxes(c, vel)
        flux = adv + disp
        # No film resistance: same partial pressures on either side of the interface.
        src, _ = op.reaction_sources(c*tg/ts, ts)
        dc = ((flux[:,:-1]-flux[:,1:])/op.dz+src)/op.eps
        ta, td, _ = op._temperature_faces(tg, vel)
        ha, _ = op.thermo(ta)
        hd, _ = op.thermo(td)
        hf = (ha*adv+hd*disp).sum(axis=0)
        h, cp = op.thermo(tg)
        hs, _ = op.thermo(ts)
        transfer = (np.where(src>=0,hs,h)*src).sum(axis=0) + hgs*(ts-tg)
        cv = op.eps*(c*(cp-RGAS)).sum(axis=0)
        conduction = np.zeros_like(hf)
        k, dispersion = op.axial_conductivities(c, cp, vel)
        # Flow-induced thermal dispersion acts on the gas temperature.
        hf[1:-1] += 0.5*(dispersion[:-1]+dispersion[1:])*(tg[:-1]-tg[1:])/op.dz
        conduction[1:-1] = .5*(k[:-1]+k[1:])*(ts[:-1]-ts[1:])/op.dz
        gas = (hf[:-1]-hf[1:])/op.dz + transfer
        dtg = (gas-op.eps*((h-RGAS*tg)*dc).sum(axis=0))/cv
        wall = op.wall_h_eff*op.wall_av*(op.twall-ts)
        dts = ((conduction[:-1]-conduction[1:])/op.dz + wall-transfer)/op.solid_storage(ts)
        if diagnostics:
            du = cv*dtg + op.eps*((h-RGAS*tg)*dc).sum(axis=0) + op.solid_storage(ts)*dts
            residual = area*(op.dz*(du-wall).sum()-(hf[0]-hf[-1]).item())
            return 1-flux[0,-1,0]/flux[0,0,0], residual
        return np.concatenate([dc,dtg[None],dts[None]]).ravel()
    tm = cfg['time']
    band = diags([1.]*5,[-2,-1,0,1,2],shape=(op.nz,op.nz))
    y0 = np.concatenate([c0,t0[None],t0[None]]).ravel()
    sol = solve_ivp(lambda t,y: terms(y),(0,tm['t_end_s']),y0,method='BDF',
                    jac_sparsity=kron(np.ones((7,7)),band),rtol=tm['rtol'],atol=tm['atol'],
                    max_step=tm['max_step_s'],t_eval=np.linspace(0,tm['t_end_s'],tm['outputs']))
    if not sol.success:
        raise RuntimeError(sol.message)
    fields = sol.y.T.reshape(-1,7,op.nz)
    conversion, energy_error = np.array([terms(y,True) for y in sol.y.T]).T
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination,time_s=sol.t,z_m=op.z,C_mol_m3=fields[:,:5],
                        T_g_K=fields[:,5],T_s_K=fields[:,6],conversion=conversion,
                        energy_error_W=energy_error)
    print(fields[-1,5:].max(axis=1),conversion[-1],abs(energy_error).max(),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/reference_430K_wakao.json')
    parser.add_argument('--output',type=Path,default=Path('results/comparison_430K/heterogeneous_430K.npz'))
    args = parser.parse_args()
    simulate(args.config,args.output)


if __name__ == '__main__':
    main()
