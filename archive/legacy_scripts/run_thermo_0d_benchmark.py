"""Independent 0D heat/mass-energy benchmark for methanation Patch 8.1.

Run from the project root:
    uv run python run_thermo_0d_benchmark.py

This file does NOT modify the reactor solver or select a physically preferred
reaction-energy split. Tests:
  A: nonreacting, closed two-box heat exchange vs exact exponential solution;
  B: closed, rigid, one-temperature reaction vs U(T,xi)=constant (NASA u_i);
  C: local two-T reactor with explicit interface-energy assumption vs the
     2D solver with ALL spatial transport disabled (both candidate closures).
The physics of gas/solid interface energy transport remains a model assumption,
not validated solely by matching the independent ODE algebra.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from src.chemistry import MixtureState, RGAS
from src.models.reactor_config import MethanationReactorParams
from src.models.reactor_2d.full_methanation import FullChemistry2DConfig, FullChemistry2DReactorModel
from src.models.reactor_2d.solvers.transient._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from src.models.reactor_2d.solvers.transient._two_temperature_state import pack_two_temperature, unpack_two_temperature


@dataclass(frozen=True)
class ThermoData:
    species: tuple

    def thermo(self, temperature_K: float):
        """Direct evaluation from NASA polynomial species records, not 2D RHS."""
        T = float(temperature_K)
        h = np.asarray([float(RGAS*T*sp.nasa.h_RT(T)) for sp in self.species])
        cp = np.asarray([float(RGAS*sp.nasa.cp_R(T)) for sp in self.species])
        return h, h - RGAS*T, cp - RGAS


def build_model(split: str):
    cfg = FullChemistry2DConfig.from_flat(
        solver_type='transient_mol', algorithm_mode='normal',
        Nz=3, Nr=2, radial_discretization='fvm',
        flow_model='ergun_eos', energy_model='two_temperature',
        reaction_energy_split=split, reaction_enabled=True,
        mass_transfer_model='none', initial_solid_temperature_K=550.,
        gas_solid_heat_transfer_W_m3_K=1e5,
        t_start_s=0., t_end_s=0.05, n_time_outputs=6,
        time_solver_method='BDF', time_solver_rtol=2e-8,
        time_solver_atol=2e-10, time_solver_max_step_s=0.005,
    )
    return FullChemistry2DReactorModel.from_reactor_params(
        MethanationReactorParams(Ftot0=0.2, T_cool=500., h_wall=0.),
        2.0, 0.025, config_2d=cfg,
    )


def exact_heat_exchange(H, Cg, Cs, Tg0, Ts0, t):
    """Exact solution for constant heat capacities, no reaction, no boundary flux."""
    mean = (Cg*Tg0+Cs*Ts0)/(Cg+Cs)
    gap = (Ts0-Tg0)*np.exp(-H*(1./Cg+1./Cs)*np.asarray(t))
    return mean - Cs/(Cg+Cs)*gap, mean+Cg/(Cg+Cs)*gap


def benchmark_A(op, td):
    # Heat capacity for the analytic constant-cv surrogate (fixed composition).
    c0, tg0, ts0 = op.initial_two_temperature_fields()
    c = c0[:,1,0]
    _, _, cv = td.thermo(550.)
    Cg = float(op.eps*np.dot(c, cv))
    Cs = float(op.solid_rho_cp)
    H = float(op.hgs_av)
    initial = np.array([545., 555.])
    t_eval = np.linspace(0, 0.2, 21)

    def rhs(t, y):
        transfer = H*(y[1]-y[0])
        return [transfer/Cg, -transfer/Cs]

    sol = solve_ivp(rhs, (0.,0.2), initial, t_eval=t_eval,
                    method='BDF', rtol=1e-11, atol=1e-11, max_step=0.001)
    if not sol.success: raise RuntimeError(sol.message)
    tg_exact, ts_exact = exact_heat_exchange(H,Cg,Cs,*initial,t_eval)
    max_error = float(max(np.max(np.abs(sol.y[0]-tg_exact)),
                          np.max(np.abs(sol.y[1]-ts_exact))))
    conserved = float(np.max(np.abs(Cg*(sol.y[0]-initial[0])+
                                        Cs*(sol.y[1]-initial[1]))))
    assert max_error < 1e-6, f'Analytic heat exchange error: {max_error}'
    assert conserved < 5e-5, f'Heat exchange budget error: {conserved}'
    print(f'[A] Exact heat exchange: max |temperature error| = {max_error:.3e} K; '
          f'energy defect = {conserved:.3e} J/m3', flush=True)
    return dict(max_temperature_error_K=max_error,
                energy_defect_J_m3=conserved,
                analytical_time_constant_s=1/(H*(1/Cg+1/Cs)))


def benchmark_B(model, op, td):
    # Independent reference: identical T in gas/solid, prescribed reaction
    # progress ξ [mol reaction/m3 bed], fixed external volume and adiabatic.
    c0, t0, _ = op.initial_two_temperature_fields()
    c0 = c0[:,1,0].copy()
    T0 = float(t0[1,0])
    nu = np.asarray(model.stoichiometric_vector,dtype=float)
    eps = float(op.eps)
    Cs = float(op.solid_rho_cp)
    rate = 1.0  # mol reaction per m3 bed per s, prescribed (not fitted kinetics)
    t_end = 1.0
    assert np.all(c0 + nu*rate*t_end/eps >= 0), 'Invalid prescribed extent'
    _, u0, _ = td.thermo(T0)
    U0 = eps*np.dot(c0,u0)+Cs*T0

    def concentrations(t):
        return c0+nu*(rate*t)/eps

    def total_energy(T,t):
        _, u, _ = td.thermo(T)
        return eps*np.dot(concentrations(t),u)+Cs*T

    def dTdt(t,y):
        _, u, cv = td.thermo(y[0])
        return [-rate*np.dot(nu,u)/(Cs+eps*np.dot(concentrations(t),cv))]

    times=np.linspace(0,t_end,21)
    ode=solve_ivp(dTdt,(0.,t_end),[T0],method='BDF',t_eval=times,
                  rtol=1e-11,atol=1e-12,max_step=0.02)
    if not ode.success:raise RuntimeError(ode.message)
    reference=np.array([brentq(lambda T:total_energy(T,t)-U0, 480.,650.,
                               xtol=1e-12) for t in times])
    error=float(np.max(np.abs(ode.y[0]-reference)))
    budget=float(np.max(np.abs([total_energy(T,t)-U0
                              for T,t in zip(ode.y[0],times)])))
    assert error < 1e-6, f'Closed single-temperature check: {error}'
    assert budget < 1e-3, f'Closed energy budget: {budget}'
    print(f'[B] Closed rigid one-temperature reaction: max |T_ODE-T_U=const| '
          f'= {error:.3e} K; final T = {reference[-1]:.6f} K',flush=True)
    return dict(max_temperature_error_K=error,
                energy_defect_J_m3=budget,reference_final_temperature_K=float(reference[-1]))


def independent_local_rhs(model,td, eps,Cs,H,split):
    """Manually written local species/energy equations, no FVM methods used."""
    stoich=np.asarray(model.stoichiometric_vector,dtype=float)
    names=model.species_order

    def rhs(t,y):
        c=np.asarray(y[:len(stoich)])
        Tg=float(y[-2]); Ts=float(y[-1])
        total=float(np.sum(c))
        p=RGAS*Tg*total
        composition={name:float(c[i]/total) for i,name in enumerate(names)}
        rate=float(model.kinetics.rate(MixtureState(p,Ts,composition)).net_rate_mol_per_m3_s)
        source=(1.-eps)*stoich*rate
        dc=source/eps
        hgas,ugas,cv=td.thermo(Tg)
        if split=='internal':
            chem=float(np.dot(ugas,source))
        else:
            hsolid,_,_=td.thermo(Ts)
            chem=float(np.dot(hsolid,source))
        transfer=H*(Ts-Tg)
        heat_capacity=eps*float(np.dot(c,cv))
        dTg=(chem+transfer-eps*float(np.dot(ugas,dc)))/heat_capacity
        dTs=(-chem-transfer)/Cs
        return np.hstack((dc,dTg,dTs))
    return rhs


def benchmark_C(model,op,td,split):
    # Compare *assumed* 0D interface closure to FVM code isolated to one cell.
    c0,tg0,ts0=op.initial_two_temperature_fields()
    iz,ir=1,0
    start=np.r_[c0[:,iz,ir],tg0[iz,ir],ts0[iz,ir]]
    reference_rhs=independent_local_rhs(model,td,op.eps,op.solid_rho_cp,op.hgs_av,split)
    local_initial=reference_rhs(0.,start)

    snapshot_original=op.flow.snapshot
    def closed_snapshot(c,tg):
        snapshot=snapshot_original(c,tg)
        return replace(snapshot,face_velocity_m_s=np.zeros_like(snapshot.face_velocity_m_s))
    op.flow.snapshot=closed_snapshot
    op.dax=op.dr_species=op.lax=op.lr=op.wall_h_eff=0.
    dc,dtg,dts=op.terms_two_temperature(c0,tg0,ts0)
    rhs_initial=np.r_[dc[:,iz,ir],dtg[iz,ir],dts[iz,ir]]
    initial_err=float(np.max(np.abs(rhs_initial[-2:]-local_initial[-2:])))
    species_initial_err=float(np.max(np.abs(rhs_initial[:-2]-local_initial[:-2])))
    assert species_initial_err < 1e-8
    assert initial_err < 1e-8, f'Initial 0D vs isolated FVM RHS mismatch: {initial_err}'

    y0=pack_two_temperature(c0,tg0,ts0)
    field=solve_ivp(op,(0.,0.05),y0,method='BDF',rtol=2e-8,atol=2e-10,
                    max_step=0.005,jac_sparsity=op.jac_sparsity())
    ref=solve_ivp(reference_rhs,(0.,0.05),start,method='BDF',rtol=2e-10,
                  atol=2e-12,max_step=0.002)
    if not field.success or not ref.success:
        raise RuntimeError(f'Integration failed: {field.message} / {ref.message}')
    c,tg,ts=unpack_two_temperature(field.y[:,-1],op.ns,op.nz,op.nr)
    field_end=np.r_[c[:,iz,ir],tg[iz,ir],ts[iz,ir]]
    end_err=float(np.max(np.abs(field_end-ref.y[:,-1])))
    temp_err=float(np.max(np.abs(field_end[-2:]-ref.y[-2:,-1])))
    assert temp_err < 2e-5, f'0D vs FVM temperatures not equal: {temp_err}'

    # Correct conservation reference for the no-external-flux 0D model.
    def energy(y):
        _,u,_=td.thermo(y[-2])
        return op.eps*np.dot(y[:-2],u)+op.solid_rho_cp*y[-1]
    energy_defect=float(abs(energy(ref.y[:,-1])-energy(start)))
    assert energy_defect < 3e-3, f'0D internal-energy defect: {energy_defect}'
    print(f'[C/{split}] 0D vs closed 2D: |dT initial RHS| <= '
          f'{initial_err:.2e}; final |dT| <= {temp_err:.3e} K; '
          f'0D Tg={ref.y[-2,-1]:.6f} K, Ts={ref.y[-1,-1]:.6f} K; '
          f'initial dTg/dt={local_initial[-2]:+.3f} K/s',flush=True)
    return dict(initial_temperature_derivative_error_K_s=initial_err,
                initial_species_derivative_error_mol_m3_s=species_initial_err,
                final_temperature_difference_K=temp_err,
                final_max_state_error=end_err,
                gas_temperature_0d_K=float(ref.y[-2,-1]),
                solid_temperature_0d_K=float(ref.y[-1,-1]),
                total_energy_defect_J_m3=energy_defect,
                initial_gas_temperature_derivative_K_s=float(local_initial[-2]),
                initial_solid_temperature_derivative_K_s=float(local_initial[-1]))


def main():
    model=build_model('internal')
    op=TwoTemperatureErgunEOSSpatialRHS(model)
    td=ThermoData(tuple(model.catalog.species[name] for name in model.species_order))
    print('0D reference — Patch 8.1, without film; no solver files modified.', flush=True)
    A=benchmark_A(op,td)
    B=benchmark_B(model,op,td)
    cases={}
    for split in ['internal','enthalpy']:
        m=build_model(split)
        x=TwoTemperatureErgunEOSSpatialRHS(m)
        thermo=ThermoData(tuple(m.catalog.species[name] for name in m.species_order))
        cases[split]=benchmark_C(m,x,thermo,split)
    result={"A_exact_heat_exchange":A,"B_exact_total_energy":B,
            "C_local_two_temperature_closure":cases,
            "interpretation":(
                "A and B independently check heat transfer and total U. "
                "C checks coding of the chosen interface closure, NOT its physical uniqueness. "
                "Both closures conserve U, so this benchmark does not select between them. "
                "Derive interface species-enthalpy/pressure-work balance before predictive use.")}
    path=Path('results/thermo_0d_benchmark_patch81.json')
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Saved:',path,flush=True)
    print('LIMITATION: matching a 0D closure is verification, not independent validation of interface physics.',flush=True)

if __name__=='__main__':
    main()
