"""snapshot audit of mixed Ergun/EOS and FV inlet conditions.

All FV boundary molar flows use the *same* advection and diffusion operators
as the transient species RHS.  EOS/Ergun face flow is a separate quantity.
"""
from __future__ import annotations

import numpy as np

from .....chemistry import RGAS
from ._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from .co2_balance import _fields


def boundary_flow_history(model, result):
    op = TwoTemperatureErgunEOSSpatialRHS(model)
    area = np.pi * np.diff(op.r_edges**2)
    area_total = float(np.sum(area))
    times = np.asarray(result.t_s, dtype=float)
    records = {key: [] for key in (
        'inlet_pressure_Pa', 'outlet_pressure_Pa', 'first_cell_pressure_Pa',
        'inlet_superficial_velocity_m_s', 'outlet_superficial_velocity_m_s',
        'inlet_molar_flow_EOS_mol_s', 'inlet_total_FVM_mol_s',
        'outlet_total_FVM_mol_s', 'CO2_inlet_FVM_mol_s',
        'inlet_axial_diffusion_total_mol_s',
        'inlet_ergun_half_cell_residual_Pa_m',
    )}
    co2_index = model.species_order.index('CO2')
    for j in range(len(times)):
        c, tg, _ = _fields(model, result, j)
        snap = op.flow.snapshot(c, tg)
        adv, diff_z, _ = op._transport_fluxes(c, snap.face_velocity_m_s)
        fin_species = np.sum((adv[:, 0] + diff_z[:, 0]) * area[None, :], axis=1)
        fout_species = np.sum((adv[:, -1] + diff_z[:, -1]) * area[None, :], axis=1)
        uin = float(snap.face_velocity_m_s[0])
        pin = float(snap.inlet_pressure_Pa)
        # The EOS inlet molar flow is not automatically the FVM TOTAL flow
        # when Dirichlet concentration creates an extra diffusive flux.
        eos_inflow = uin * pin / (RGAS * op.flow.temperature_in) * area_total
        rho_cell = np.sum(np.maximum(c[:, 0], 0.) * op.flow.masses[:, None]
                          * op.flow.weights[None, :])
        rho_in = pin * op.flow.molar_mass_in / (RGAS * op.flow.temperature_in)
        rho_face = .5 * (rho_in + rho_cell)
        # Face drag averages the inlet viscosity and the first axial layer's
        # area-weighted local mixture viscosity, as in ErgunEOSFlow.snapshot.
        mu_ratio, _, _ = op.flow.transport.ratios(np.maximum(c,0), np.maximum(tg,250.0))
        a_face = .5 * op.flow.a * (1.0 + mu_ratio[0] @ op.flow.weights)
        ergun_gradient = a_face * uin + op.flow.b0 * rho_face * uin * abs(uin)
        actual_gradient = (pin - snap.axial_pressure_Pa[0]) / (.5 * op.dz)
        values = {
            'inlet_pressure_Pa': pin,
            'outlet_pressure_Pa': float(op.flow.pout),
            'first_cell_pressure_Pa': float(snap.axial_pressure_Pa[0]),
            'inlet_superficial_velocity_m_s': uin,
            'outlet_superficial_velocity_m_s': float(snap.face_velocity_m_s[-1]),
            'inlet_molar_flow_EOS_mol_s': float(eos_inflow),
            'inlet_total_FVM_mol_s': float(np.sum(fin_species)),
            'outlet_total_FVM_mol_s': float(np.sum(fout_species)),
            'CO2_inlet_FVM_mol_s': float(fin_species[co2_index]),
            'inlet_axial_diffusion_total_mol_s': float(np.sum(diff_z[:, 0] * area[None, :])),
            'inlet_ergun_half_cell_residual_Pa_m': float(actual_gradient - ergun_gradient),
        }
        for key, value in values.items():
            records[key].append(value)
    output = {name: np.array(values, dtype=float) for name, values in records.items()}
    output['time_s'] = times
    output['inlet_molar_flow_nominal_mol_s'] = np.full_like(
        times, op.flow.nominal_molar_flow_mol_s)
    return output


__all__ = ['boundary_flow_history']
