"""Two-temperature solve with the shared physical-time BDF workflow."""
from __future__ import annotations
import numpy as np
from scipy.integrate import solve_ivp
from ._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from ._two_temperature_state import pack_two_temperature,unpack_two_temperature


def solve_two_temperature(model, result_type, times, step, *,
                          initial_concentrations=None, initial_temperature=None,
                          initial_solid_temperature=None):
    cfg=model.inputs.grid.transient_mol
    op=TwoTemperatureErgunEOSSpatialRHS(model,reaction_enabled=cfg.reaction_enabled,
                                       outlet_pressure_Pa=cfg.outlet_pressure_Pa)
    C0,Tg0,Ts0=op.initial_two_temperature_fields()
    if initial_concentrations is not None:C0=np.asarray(initial_concentrations,dtype=float)
    if initial_temperature is not None:Tg0=np.asarray(initial_temperature,dtype=float)
    if initial_solid_temperature is not None:Ts0=np.asarray(initial_solid_temperature,dtype=float)
    if C0.shape!=(op.ns,op.nz,op.nr) or Tg0.shape!=(op.nz,op.nr) or Ts0.shape!=Tg0.shape:
        raise ValueError('Invalid two-temperature initial field shapes')
    if not (np.isfinite(C0).all() and np.isfinite(Tg0).all() and np.isfinite(Ts0).all()):
        raise ValueError('Nonfinite two-temperature initial state')
    if np.any(C0<0) or np.any(Tg0<=0) or np.any(Ts0<=0):
        raise ValueError('Invalid two-temperature initial values')
    y=pack_two_temperature(C0,Tg0,Ts0)
    samples=np.empty((y.size,len(times)))
    t0,tf=float(times[0]),float(times[-1])
    segments=[(t0,tf,op.frozen.inlet_concentrations_mol_m3)] if step is None else [
        (t0,step[0],op.frozen.inlet_concentrations_mol_m3),
        (step[0],tf,step[1])]
    kwargs=dict(method=cfg.time_solver_method,rtol=cfg.time_solver_rtol,
                atol=cfg.time_solver_atol,
                max_step=np.inf if cfg.time_solver_max_step_s is None else cfg.time_solver_max_step_s,
                jac_sparsity=op.jac_sparsity(),dense_output=True)
    nfev=0
    for i,(a,b,cin) in enumerate(segments):
        op.set_inlet_concentrations(cin)
        sol=solve_ivp(op,(a,b),y,**kwargs)
        if not sol.success:
            raise RuntimeError('Two-temperature BDF/Radau failed: '+sol.message)
        nfev+=int(sol.nfev)
        mask=((times>=a) if i==0 else (times>a))&(times<=b)
        if np.any(mask):samples[:,mask]=sol.sol(times[mask])
        y=sol.y[:,-1]
    C=np.empty((len(times),op.ns,op.nz,op.nr))
    Tg=np.empty((len(times),op.nz,op.nr))
    Ts=np.empty_like(Tg)
    p=np.empty((len(times),op.nz))
    v=np.empty((len(times),op.nz+1))
    spread=np.empty(len(times))
    for i in range(len(times)):
        C[i],Tg[i],Ts[i]=unpack_two_temperature(samples[:,i],op.ns,op.nz,op.nr)
        snap=op.flow.snapshot(C[i],Tg[i])
        p[i],v[i],spread[i]=snap.axial_pressure_Pa,snap.face_velocity_m_s,snap.radial_pressure_spread_relative
    final_surface=None
    final_eta=None
    final_phi=None
    if (op.film is not None or op.pellet is not None or op.pellet_fvm is not None) and cfg.reaction_enabled:
        op.reaction_sources(C[-1],Ts[-1],p[-1])
        if op.last_film_result is not None:
            final_surface={name:op.last_film_result.surface_concentrations_mol_m3[i].copy()
                           for i,name in enumerate(model.species_order)}
        if op.last_pellet_result is not None:
            final_eta=op.last_pellet_result.effectiveness.copy()
            final_phi=op.last_pellet_result.thiele_modulus.copy()
    fvm_result=op.last_pellet_fvm_result
    if fvm_result is not None:
        final_eta=fvm_result.effectiveness.copy()
        final_phi=None  # Thiele modulus is not calculated for nonlinear FVM.
        if final_surface is None:
            final_surface={name:fvm_result.surface_concentrations_mol_m3[i].copy()
                           for i,name in enumerate(model.species_order)}
    return result_type(
        t_s=times,z_m=op.z,r_m=op.r,temperature_K=Tg,
        concentration_mol_m3={name:C[:,i].copy() for i,name in enumerate(model.species_order)},
        pressure_Pa=op.frozen.pressure_Pa,frozen_velocity_m_s=float('nan'),
        max_eos_relative_mismatch_by_time=np.zeros(len(times)),nfev=nfev,
        numerical_method='transient_mol_ergun_eos_two_temperature',
        inlet_step_time_s=None if step is None else step[0],
        axial_pressure_Pa=p,axial_face_velocity_m_s=v,
        max_radial_pressure_spread_relative_by_time=spread,
        outlet_pressure_Pa=op.flow.pout,energy_model='two_temperature',
        solid_temperature_K=Ts,final_surface_concentration_mol_m3=final_surface,
        final_pellet_effectiveness_factor=final_eta,
        final_pellet_thiele_modulus=final_phi,
        final_pellet_fvm_mean_rate_mol_m3cat_s=(None if fvm_result is None else fvm_result.rate_mol_m3_catalyst_s.copy()),
        final_pellet_fvm_solver_nfev=(None if fvm_result is None else fvm_result.solver_nfev.copy()),
        final_pellet_fvm_max_species_residual_mol_m3_s=(None if fvm_result is None else fvm_result.max_species_balance_residual_mol_m3_s),
        final_pellet_fvm_max_film_residual_mol_m2_s=(None if fvm_result is None else fvm_result.max_film_balance_residual_mol_m2_s),
    )

__all__=['solve_two_temperature']
