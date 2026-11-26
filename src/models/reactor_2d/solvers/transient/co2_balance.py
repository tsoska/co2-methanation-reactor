"""instantaneous conservative CO2 budgets and rate attribution.

Diagnostics only: the transient governing equations and pellet solver are not
modified.  All boundary fluxes are taken from the *same* face operators that
appear in the finite-volume concentration RHS.  Feed-specified inlet flow is
reported separately, since it need not equal the EOS/Ergun boundary flux.
"""
from __future__ import annotations

import numpy as np

from ._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS


def _fields(model, result, index):
    c = np.stack([result.concentration_mol_m3[name][index]
                  for name in model.species_order])
    tg = np.asarray(result.temperature_K[index], dtype=float)
    ts = np.asarray(result.solid_temperature_K[index], dtype=float)
    return c, tg, ts


def _geometry(op):
    """Annulus areas (m2) and reactor cell volumes (m3)."""
    edges = np.asarray(op.r_edges, dtype=float)
    rings = np.pi * np.diff(edges**2)
    return rings, op.dz * rings[None, :]


def co2_balance_history(model, result):
    """Evaluate the instantaneous FVM CO2 inventory and boundary budget.

    For each saved state, eps*dC/dt = -div(N) + source. Summing cells gives
      dN/dt = F_in,FV - F_out,FV - R_reaction.
    Positive reaction consumption is defined as -integral(source_CO2)dV.

    Note: this is a semidiscrete algebraic audit.  The separately calculated
    finite-difference inventory derivative is *not* used to force closure.
    """
    times = np.asarray(result.t_s, dtype=float)
    if len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError('Need at least two increasing time points')
    op = TwoTemperatureErgunEOSSpatialRHS(model)
    rings, volumes = _geometry(op)
    eps = float(op.eps)
    co2 = model.species_order.index('CO2')
    inlet_nominal = (float(model.inputs.inlet.total_molar_flow_mol_per_s)
                     * model.inputs.inlet.normalized_mole_fractions().get('CO2', 0.))
    records = {name: [] for name in (
        'CO2_inventory_mol', 'CO2_inlet_fvm_mol_s', 'CO2_outlet_fvm_mol_s',
        'CO2_inlet_advective_mol_s', 'CO2_inlet_diffusive_mol_s',
        'CO2_outlet_advective_mol_s', 'CO2_outlet_diffusive_mol_s',
        'CO2_reaction_consumption_mol_s', 'CO2_inventory_rate_rhs_mol_s',
        'CO2_balance_defect_mol_s', 'CO2_rate_max_mol_m3cat_s')}

    for j in range(len(times)):
        c, tg, ts = _fields(model, result, j)
        snap = op.flow.snapshot(c, tg)
        adv, dax, rad = op._transport_fluxes(c, snap.face_velocity_m_s)
        source, _ = op.reaction_sources(c, ts, snap.axial_pressure_Pa)
        dcdt = (op._divergence(adv + dax, rad) + source) / eps

        inlet_adv = float(np.dot(rings, adv[co2, 0]))
        inlet_diff = float(np.dot(rings, dax[co2, 0]))
        outlet_adv = float(np.dot(rings, adv[co2, -1]))
        outlet_diff = float(np.dot(rings, dax[co2, -1]))
        inlet = inlet_adv + inlet_diff
        outlet = outlet_adv + outlet_diff
        consumption = float(-np.sum(source[co2] * volumes))
        inventory_rate = float(eps * np.sum(dcdt[co2] * volumes))
        inventory = float(eps * np.sum(c[co2] * volumes))
        defect = inlet - outlet - consumption - inventory_rate
        rate_max = float(np.max(op.last_rate_mol_m3_s))

        for key, value in {
            'CO2_inventory_mol': inventory,
            'CO2_inlet_fvm_mol_s': inlet,
            'CO2_outlet_fvm_mol_s': outlet,
            'CO2_inlet_advective_mol_s': inlet_adv,
            'CO2_inlet_diffusive_mol_s': inlet_diff,
            'CO2_outlet_advective_mol_s': outlet_adv,
            'CO2_outlet_diffusive_mol_s': outlet_diff,
            'CO2_reaction_consumption_mol_s': consumption,
            'CO2_inventory_rate_rhs_mol_s': inventory_rate,
            'CO2_balance_defect_mol_s': defect,
            'CO2_rate_max_mol_m3cat_s': rate_max,
        }.items():
            records[key].append(value)

    out = {key: np.asarray(values, dtype=float) for key, values in records.items()}
    inflow = out['CO2_inlet_fvm_mol_s']
    positive = inflow > 0.
    for key, numerator in {
        'CO2_X_fvm_boundary': inflow - out['CO2_outlet_fvm_mol_s'],
        'CO2_X_reaction': out['CO2_reaction_consumption_mol_s'],
        'CO2_X_inventory': out['CO2_inventory_rate_rhs_mol_s'],
    }.items():
        out[key] = np.divide(numerator, inflow,
                             out=np.full(inflow.shape, np.nan), where=positive)
    out['CO2_inlet_nominal_mol_s'] = np.full(times.shape, inlet_nominal)
    out['CO2_X_nominal_flow_ratio'] = (1.-out['CO2_outlet_fvm_mol_s']/inlet_nominal
                                       if inlet_nominal > 0 else np.full(times.shape, np.nan))
    out['CO2_inlet_fvm_over_nominal'] = (inflow/inlet_nominal
                                         if inlet_nominal > 0 else np.full(times.shape, np.nan))
    out['time_s'] = times

    # Independent, approximate check of time-integrated storage: trapezoid
    # integration can have a visible quadrature defect for sparse saved times.
    deriv = inflow - out['CO2_outlet_fvm_mol_s'] - out['CO2_reaction_consumption_mol_s']
    dt = np.diff(times)
    integrated = np.concatenate(([out['CO2_inventory_mol'][0]],
            out['CO2_inventory_mol'][0] + np.cumsum(.5*(deriv[:-1]+deriv[1:])*dt)))
    out['CO2_inventory_from_integrated_fluxes_mol'] = integrated
    out['CO2_integrated_inventory_defect_mol'] = out['CO2_inventory_mol']-integrated
    return out


def rate_attribution_history(model, result, *, samples=15):
    """Pathwise finite-change attribution at the *initial max-rate cell*.

    r0 = r(C0, Ts0, p0)
    r_hold_Ts = r(Ct, Ts0, pt)
    rt = r(Ct, Tst, pt)

    r_hold_Ts-r0 groups concentration and EOS pressure changes.  rt-r_hold_Ts
    isolates the direct solid-temperature effect at *current* C and p.
    Their sum is exactly rt-r0; nonlinear interaction is path-dependent.
    """
    nt = len(result.t_s)
    if samples < 1:
        raise ValueError('samples must be positive')
    selected = np.unique(np.linspace(0, nt-1, min(nt, samples), dtype=int))
    op = TwoTemperatureErgunEOSSpatialRHS(model)
    c0, tg0, ts0 = _fields(model, result, 0)
    pressure0 = op.flow.snapshot(c0, tg0).axial_pressure_Pa
    op.reaction_sources(c0, ts0, pressure0)
    initial_rates = np.asarray(op.last_rate_mol_m3_s).copy()
    kz, kr = np.unravel_index(int(np.argmax(initial_rates)), initial_rates.shape)
    base = float(initial_rates[kz, kr])
    curves = {key: [] for key in (
        'rate_actual_mol_m3cat_s', 'rate_hold_solid_T_mol_m3cat_s',
        'rate_max_mol_m3cat_s', 'rate_effect_temperature_mol_m3cat_s',
        'rate_effect_composition_pressure_mol_m3cat_s',
        'Ts_at_cell_K', 'gas_T_at_cell_K', 'pressure_at_cell_bar',
        'CO2_at_cell_mol_m3', 'H2_at_cell_mol_m3',
        'CH4_at_cell_mol_m3', 'H2O_at_cell_mol_m3')}
    for j in selected:
        c, tg, ts = _fields(model, result, int(j))
        pressure = op.flow.snapshot(c, tg).axial_pressure_Pa
        op.reaction_sources(c, ts0, pressure)
        held = float(op.last_rate_mol_m3_s[kz, kr])
        op.reaction_sources(c, ts, pressure)
        actual = float(op.last_rate_mol_m3_s[kz, kr])
        curves['rate_actual_mol_m3cat_s'].append(actual)
        curves['rate_hold_solid_T_mol_m3cat_s'].append(held)
        curves['rate_max_mol_m3cat_s'].append(float(np.max(op.last_rate_mol_m3_s)))
        curves['rate_effect_temperature_mol_m3cat_s'].append(actual-held)
        curves['rate_effect_composition_pressure_mol_m3cat_s'].append(held-base)
        curves['Ts_at_cell_K'].append(float(ts[kz, kr]))
        curves['gas_T_at_cell_K'].append(float(tg[kz, kr]))
        curves['pressure_at_cell_bar'].append(float(pressure[kz]/1e5))
        for species in ('CO2', 'H2', 'CH4', 'H2O'):
            idx = model.species_order.index(species)
            curves[f'{species}_at_cell_mol_m3'].append(float(c[idx, kz, kr]))
    out = {key: np.asarray(values, dtype=float) for key, values in curves.items()}
    out['time_s'] = np.asarray(result.t_s)[selected]
    out['initial_rate_at_cell_mol_m3cat_s'] = float(base)
    out['initial_peak_cell_iz'] = int(kz)
    out['initial_peak_cell_ir'] = int(kr)
    out['initial_peak_cell_z_m'] = float(result.z_m[kz])
    out['initial_peak_cell_r_m'] = float(result.r_m[kr])
    return out


__all__ = ['co2_balance_history', 'rate_attribution_history']
