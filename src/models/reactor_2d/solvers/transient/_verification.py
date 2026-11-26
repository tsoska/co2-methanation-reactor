"""independent, integral finite-volume budget diagnostics.

For the physical-time ERGUN+EOS+enthalpy model ONLY, no inlet step. The
rates are reconstructed from inlet/outlet *face fluxes* and the reaction
sources, not from finite differences of the state. Time integration of
these fluxes is subject to output sampling quadrature error; use dense
output timestamps when investigating a large discrepancy.

These tests verify the discretised equations; they do not validate the
porous-flow model, gas/solid equilibrium assumptions, or kinetics.
"""
from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from ._enthalpy_rhs import EnthalpyErgunEOSSpatialRHS
from .....chemistry import RGAS


@dataclass(frozen=True)
class TransientBudget:
    time_s: np.ndarray
    species_names: tuple[str, ...]
    species_inventory_mol: np.ndarray  # (Nt,Ns)
    species_net_rate_mol_s: np.ndarray # from boundary flux + reaction (Nt,Ns)
    species_rate_from_rhs_mol_s: np.ndarray  # independent spatial RHS (Nt,Ns)
    energy_inventory_J: np.ndarray  # Nt
    energy_net_rate_W: np.ndarray   # axial enthalpy/conduction + wall (Nt,)
    energy_rate_from_rhs_W: np.ndarray  # Nt
    species_balance_defect_mol: np.ndarray   # Ns
    energy_balance_defect_J: float
    species_balance_relative: np.ndarray  # Ns
    energy_balance_relative: float
    max_instantaneous_species_rate_defect_mol_s: float
    max_instantaneous_energy_rate_defect_W: float


def _trapezoid(values: np.ndarray, t: np.ndarray, axis=0):
    if hasattr(np, 'trapezoid'):
        return np.trapezoid(values, t, axis=axis)
    return np.trapz(values, t, axis=axis)


def audit_transient_result(model, result) -> TransientBudget:
    """Audit a completed Stage-5 enthalpy transient run, with no inlet discontinuity.

    The reference boundary conditions/parameters must match the supplied model.
    A composition step is intentionally not supported here because the face
    flux jumps at the event time and needs one-sided quadrature.
    """
    cfg = model.inputs.grid.transient_mol
    if cfg.energy_model != 'enthalpy' or cfg.flow_model != 'ergun_eos':
        raise ValueError('Stage 6 energy audit requires energy_model=enthalpy, flow_model=ergun_eos')
    if cfg.inlet_step_time_s is not None or result.inlet_step_time_s is not None:
        raise ValueError('Stage 6 budget audit does not yet support inlet composition steps')
    t = np.asarray(result.t_s, dtype=float)
    if t.ndim != 1 or t.size < 2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
        raise ValueError('Time samples must be finite and strictly increasing')

    op = EnthalpyErgunEOSSpatialRHS(model, reaction_enabled=cfg.reaction_enabled,
                                    outlet_pressure_Pa=cfg.outlet_pressure_Pa)
    names = tuple(model.species_order)
    ns = len(names)
    species_inv = np.zeros((t.size, ns))
    species_rate = np.zeros((t.size, ns))
    species_rhs_rate = np.zeros((t.size, ns))
    energy_inv = np.zeros(t.size)
    energy_rate = np.zeros(t.size)
    energy_rhs_rate = np.zeros(t.size)

    annulus_area_m2 = np.pi * op.radial_denominator
    volumes_m3 = op.dz * annulus_area_m2[None, :]

    for k in range(t.size):
        c = np.stack([result.concentration_mol_m3[n][k] for n in names], axis=0)
        T = result.temperature_K[k]
        if c.shape != (ns,op.nz,op.nr) or T.shape != (op.nz,op.nr):
            raise ValueError('Result fields do not match the model grid')
        if not (np.isfinite(c).all() and np.isfinite(T).all()):
            raise ValueError('Non-finite fields in result')
        snap = op.flow.snapshot(c,T)
        adv, dax, _rad = op._transport_fluxes(c, snap.face_velocity_m_s)
        total_species_flux = adv+dax
        boundary_net = np.sum((total_species_flux[:,0,:]-total_species_flux[:,-1,:])
                              *annulus_area_m2[None,:], axis=1)
        src, _heat = op.reaction_sources(c,T,snap.axial_pressure_Pa)
        reaction_net = np.sum(src * volumes_m3[None,:,:], axis=(1,2))
        species_inv[k] = op.eps*np.sum(c*volumes_m3[None,:,:], axis=(1,2))
        species_rate[k] = boundary_net + reaction_net

        tadv,tdiff,_trad = op._temperature_faces(T,snap.face_velocity_m_s)
        hadv,_ = op.thermo(tadv)
        hdiff,_ = op.thermo(tdiff)
        hz = np.sum(hadv*adv+hdiff*dax, axis=0)
        # Boundary conductive heat flux (outlet axial Neumann = zero).
        if op.flow.inlet_flow_mode == 'fixed_molar_flow':
            qzin = np.zeros(op.nr)
        else:
            _, cp_boundary = op.thermo(T)
            k_static, k_dispersion = op.axial_conductivities(c, cp_boundary, snap.face_velocity_m_s)
            qzin = 2*(k_static[0]+k_dispersion[0])*(op.frozen.inlet_temperature_K-T[0])/op.dz
        axial_net = np.sum((hz[0]+qzin-hz[-1])*annulus_area_m2)
        wall_rate = np.sum(op.wall_h_eff*op.wall_av*(op.twall-T[:,-1])
                           *volumes_m3[:,-1])
        energy_rate[k] = axial_net + wall_rate
        energy_inv[k] = np.sum(op.internal_energy_density(c,T)*volumes_m3)

        # Independent check that the assembled spatial RHS telescopes to
        # the face/source totals; this should hold to roundoff.
        dc,dt = op.terms(c,T)
        species_rhs_rate[k] = op.eps*np.sum(dc*volumes_m3[None,:,:],axis=(1,2))
        h,cp=op.thermo(T)
        # U=eps*sum(C_i*(h_i-R*T))+rho_s cp_s*T
        u=h-RGAS*T[None,:,:]
        udot = op.eps*np.sum(u*dc,axis=0) + (op.solid_storage(T) +
                op.eps*np.sum(c*(cp-RGAS),axis=0))*dt
        energy_rhs_rate[k] = np.sum(udot*volumes_m3)

    integrated_species = _trapezoid(species_rate,t,axis=0)
    integrated_energy = float(_trapezoid(energy_rate,t))
    delta_species = species_inv[-1]-species_inv[0]
    delta_energy = float(energy_inv[-1]-energy_inv[0])
    sp_defect = delta_species - integrated_species
    en_defect = delta_energy - integrated_energy
    sp_scale = np.maximum(np.maximum(np.abs(delta_species),np.abs(integrated_species)),1.0e-15)
    en_scale = max(abs(delta_energy),abs(integrated_energy),1.0e-9)
    return TransientBudget(
        time_s=t, species_names=names,
        species_inventory_mol=species_inv,
        species_net_rate_mol_s=species_rate,
        species_rate_from_rhs_mol_s=species_rhs_rate,
        energy_inventory_J=energy_inv,
        energy_net_rate_W=energy_rate,
        energy_rate_from_rhs_W=energy_rhs_rate,
        species_balance_defect_mol=sp_defect,
        energy_balance_defect_J=float(en_defect),
        species_balance_relative=np.abs(sp_defect)/sp_scale,
        energy_balance_relative=abs(en_defect)/en_scale,
        max_instantaneous_species_rate_defect_mol_s=float(np.max(np.abs(species_rate-species_rhs_rate))),
        max_instantaneous_energy_rate_defect_W=float(np.max(np.abs(energy_rate-energy_rhs_rate))),
    )


__all__=['TransientBudget','audit_transient_result']
