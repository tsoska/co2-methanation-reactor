"""Stage 10F physical-time diagnostics for the existing 2D transient solver.

Postprocessing deliberately leaves the PDE/DAE model unchanged. Apparent
outlet conversion is a flow ratio, not a reaction extent during accumulation.
"""
from __future__ import annotations

import numpy as np

from ._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from ._two_temperature_verification import audit_two_temperature_snapshot


def history_from_result(model, result):
    """Return vectorized traces and geometric hot-spot locations."""
    times = np.asarray(result.t_s,dtype=float)
    tg = np.asarray(result.temperature_K,dtype=float)
    ts = np.asarray(result.solid_temperature_K,dtype=float)
    if tg.ndim != 3 or ts.shape != tg.shape or tg.shape[0] != times.size:
        raise ValueError('Expected (Nt,Nz,Nr) gas and solid temperature histories')
    nt,nz,nr = tg.shape
    if nt < 2 or not np.all(np.diff(times)>0):
        raise ValueError('Require at least two strictly increasing output times')
    z = np.asarray(result.z_m,dtype=float)
    r = np.asarray(result.r_m,dtype=float)
    if z.shape != (nz,) or r.shape != (nr,):
        raise ValueError('Invalid reactor coordinate shapes')
    gas_peak = np.argmax(tg.reshape(nt,-1),axis=1)
    solid_peak = np.argmax(ts.reshape(nt,-1),axis=1)
    gz,gr = np.divmod(gas_peak,nr)
    sz,sr = np.divmod(solid_peak,nr)
    radius = float(model.inputs.geometry.radius_m)
    radius_edges = np.linspace(0.,radius,nr+1)
    area_rings = np.pi*np.diff(radius_edges**2)
    area_weights = area_rings / np.sum(area_rings)
    length = float(model.inputs.geometry.length_m)
    volumes = area_rings[None,:] * (length/nz)
    eps = float(model.inputs.geometry.bed_porosity)
    cco2 = np.asarray(result.concentration_mol_m3['CO2'],dtype=float)
    if cco2.shape != tg.shape:
        raise ValueError('CO2 history must match temperature grid')
    co2_inventory = eps*np.sum(cco2*volumes[None,:,:],axis=(1,2))
    if result.axial_face_velocity_m_s is None:
        raise ValueError('Dynamic Ergun face velocities are required')
    outlet_velocity = np.asarray(result.axial_face_velocity_m_s,dtype=float)[:,-1]
    outlet_concentration = np.sum(cco2[:,-1,:]*area_weights[None,:],axis=1)
    outlet_co2_flux = outlet_velocity * (np.pi*radius**2) * outlet_concentration
    inlet = model.inputs.inlet
    inlet_co2_flux = (float(inlet.total_molar_flow_mol_per_s)
                     *float(inlet.normalized_mole_fractions().get('CO2',0.)))
    # At an outlet with inward flow, this forward-flow indicator is undefined.
    if inlet_co2_flux>0:
        apparent_conversion = np.where(outlet_velocity>0,
                                       1.-outlet_co2_flux/inlet_co2_flux,np.nan)
    else:
        apparent_conversion = np.full(nt,np.nan)
    return {
        'time_s':times,
        'Tg_max_K':np.max(tg,axis=(1,2)),
        'Ts_max_K':np.max(ts,axis=(1,2)),
        'gas_hotspot_z_m':z[gz],
        'gas_hotspot_r_m':r[gr],
        'solid_hotspot_z_m':z[sz],
        'solid_hotspot_r_m':r[sr],
        'CO2_inventory_mol':co2_inventory,
        'CO2_outlet_flux_mol_s':outlet_co2_flux,
        'CO2_inlet_flux_mol_s':np.full(nt,inlet_co2_flux),
        'CO2_apparent_outlet_conversion':apparent_conversion,
        'outlet_superficial_velocity_m_s':outlet_velocity,
    }


def compare_histories(model, cold, warm):
    """Difference over every sampled time, species and spatial cell."""
    if cold.temperature_K.shape != warm.temperature_K.shape or not np.array_equal(cold.t_s,warm.t_s):
        raise ValueError('Cold/warm histories require identical time grids')
    tg_error = np.max(np.abs(cold.temperature_K-warm.temperature_K),axis=(1,2))
    ts_error = np.max(np.abs(cold.solid_temperature_K-warm.solid_temperature_K),axis=(1,2))
    concentration_error = np.max(np.stack([
        np.max(np.abs(cold.concentration_mol_m3[name]-warm.concentration_mol_m3[name]),axis=(1,2))
        for name in model.species_order]),axis=0)
    cold_trace=history_from_result(model,cold)
    warm_trace=history_from_result(model,warm)
    conversion_error = np.abs(cold_trace['CO2_apparent_outlet_conversion']
                              -warm_trace['CO2_apparent_outlet_conversion'])
    return {
        'Tg_max_abs_difference_by_time_K':tg_error,
        'Ts_max_abs_difference_by_time_K':ts_error,
        'C_max_abs_difference_by_time_mol_m3':concentration_error,
        'CO2_conversion_abs_difference_by_time':conversion_error,
    }


def kinetic_and_budget_samples(model,result,*,rate_samples=15,audit_samples=3):
    """Re-evaluate converged snapshots; cost is outside timed BDF integrations."""
    nt=len(result.t_s)
    if rate_samples < 1 or audit_samples < 0:
        raise ValueError('rate_samples must be positive, audit_samples nonnegative')
    op=TwoTemperatureErgunEOSSpatialRHS(model)
    selected=np.unique(np.linspace(0,nt-1,min(rate_samples,nt),dtype=int))
    rate_max=[]
    integral_co2_consumption=[]
    residual_max=[]
    for j in selected:
        c=np.stack([result.concentration_mol_m3[name][j] for name in model.species_order])
        tg=result.temperature_K[j]
        ts=result.solid_temperature_K[j]
        pressure=op.flow.snapshot(c,tg).axial_pressure_Pa
        sources,_=op.reaction_sources(c,ts,pressure)
        rate_max.append(float(op.last_pellet_fvm_result.rate_mol_m3_catalyst_s.max()))
        residual_max.append(float(op.last_pellet_fvm_result.max_species_balance_residual_mol_m3_s))
        edges=np.linspace(0.,model.inputs.geometry.radius_m,op.nr+1)
        volume=np.pi*np.diff(edges**2)[None,:]*op.dz
        co2i=model.species_order.index('CO2')
        integral_co2_consumption.append(float(-np.sum(sources[co2i]*volume)))
    checks=[]
    if audit_samples:
        for j in np.unique(np.linspace(0,nt-1,min(audit_samples,nt),dtype=int)):
            c=np.stack([result.concentration_mol_m3[name][j] for name in model.species_order])
            budget=audit_two_temperature_snapshot(op,c,result.temperature_K[j],result.solid_temperature_K[j])
            checks.append({
                'time_s':float(result.t_s[j]),
                'max_species_rate_defect_mol_s':float(np.max(np.abs(budget.species_balance_rate_error_mol_s))),
                'total_energy_rate_defect_W':float(budget.total_energy_balance_rate_error_W),
                'wall_heat_flow_W':float(budget.wall_heat_flow_W),
                'gas_to_solid_heat_exchange_W':float(budget.gas_to_solid_heat_exchange_W),
            })
    return {
        'sample_time_s':result.t_s[selected],
        'rate_max_mol_m3cat_s':np.asarray(rate_max),
        'CO2_reaction_consumption_mol_s':np.asarray(integral_co2_consumption),
        'max_pellet_residual_mol_m3_s':np.asarray(residual_max),
        'budgets':checks,
    }


__all__=['history_from_result','compare_histories','kinetic_and_budget_samples']
