"""Independent instantaneous FV budget audit for the Stage-7 two-temperature RHS.

Calculates boundary and source sums from FV face fluxes. Spatial conservation
is a discretization check, not a validation of the physical closures.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .....chemistry import RGAS
from ._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS


@dataclass(frozen=True)
class TwoTemperatureRateBudget:
    species_balance_rate_error_mol_s: np.ndarray
    total_energy_balance_rate_error_W: float
    wall_heat_flow_W: float
    gas_to_solid_heat_exchange_W: float


def audit_two_temperature_snapshot(op: TwoTemperatureErgunEOSSpatialRHS, c, tg, ts):
    dc,dtg,dts=op.terms_two_temperature(c,tg,ts)
    annulus_area=np.pi*op.radial_denominator
    volume=op.dz*annulus_area[None,:]
    adv,dax,_=op._transport_fluxes(c,op.last_flow_snapshot.face_velocity_m_s)
    flux=adv+dax
    species_boundary=np.sum((flux[:,0]-flux[:,-1])*annulus_area[None,:],axis=1)
    src,_=op.reaction_sources(c,ts,op.last_flow_snapshot.axial_pressure_Pa)
    species_sources=np.sum(src*volume[None,:,:],axis=(1,2))
    species_rate=op.eps*np.sum(dc*volume[None,:,:],axis=(1,2))

    tadv,tdiff,_=op._temperature_faces(tg,op.last_flow_snapshot.face_velocity_m_s)
    hadv,_=op.thermo(tadv)
    hdiff,_=op.thermo(tdiff)
    enthalpy_z=np.sum(hadv*adv+hdiff*dax,axis=0)
    solid_axial_conduction_in=2*op.lax*(op.frozen.inlet_temperature_K-ts[0])/op.dz
    wall=np.zeros_like(ts)
    wall[:,-1]=op.wall_h_eff*op.wall_av*(op.twall-ts[:,-1])
    wall_rate=float(np.sum(wall*volume))
    boundary_energy=np.sum((enthalpy_z[0]+solid_axial_conduction_in-enthalpy_z[-1])*annulus_area)
    boundary_energy+=wall_rate

    h,cp=op.thermo(tg)
    gas_u=h-RGAS*tg[None,:,:]
    gas_cv=op.eps*np.sum(c*(cp-RGAS),axis=0)
    inventory_energy_rate=(op.eps*np.sum(gas_u*dc,axis=0)+gas_cv*dtg+op.solid_rho_cp*dts)
    energy_rate=float(np.sum(inventory_energy_rate*volume))
    return TwoTemperatureRateBudget(
        species_balance_rate_error_mol_s=species_rate-species_boundary-species_sources,
        total_energy_balance_rate_error_W=energy_rate-boundary_energy,
        wall_heat_flow_W=wall_rate,
        gas_to_solid_heat_exchange_W=-float(np.sum(op.last_exchange_W_m3*volume)),
    )


__all__=['TwoTemperatureRateBudget','audit_two_temperature_snapshot']
