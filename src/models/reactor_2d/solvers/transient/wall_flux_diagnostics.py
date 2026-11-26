"""physical wall heat flux from the production FV Robin operator.

The solid wall source in _two_temperature_rhs is
    source_W_m3 = h_eff * (2R/(rN**2-rNm1**2)) * (Tw - Ts_last).
The matching OUTWARD heat flux is q'' = h_eff * (Ts_last - Tw).
"""
from __future__ import annotations

import numpy as np


def wall_flux_snapshot(solid_temperature_K, operator):
    """Return outward wall flux and an independent discrete heat-rate check.

    `operator` is the existing TwoTemperatureErgunEOSSpatialRHS. No PDE is
    solved here, and no profile extrapolation is used.  The surface temperature
    is recovered from the physical Robin condition q'' = h*(T_surface - Tw).
    """
    ts = np.asarray(solid_temperature_K, dtype=float)
    if (ts.shape != (operator.nz, operator.nr) or not np.isfinite(ts).all()):
        raise ValueError('Expected finite solid temperature (Nz,Nr)')
    if min(operator.hwall, operator.lr, operator.wall_h_eff) <= 0:
        raise ValueError('Wall heat transfer and solid radial conductivity must be positive')

    wall_radius = float(operator.r_edges[-1])
    q_out = operator.wall_h_eff * (ts[:, -1] - operator.twall)
    surface_t = operator.twall + q_out / operator.hwall
    conductive_q = operator.lr * (ts[:, -1] - surface_t) / operator.wall_center_distance
    area_each = 2. * np.pi * wall_radius * operator.dz
    total_area = operator.nz * area_each
    total_q_out = float(np.sum(q_out) * area_each)

    # Integrate the very same wall *volume source* used in the production RHS.
    # Conservation requires this source to be -Q_out for the solid energy.
    cell_volume = np.pi * operator.dz * operator.radial_denominator[-1]
    source = operator.wall_h_eff * operator.wall_av * (operator.twall - ts[:, -1])
    total_source = float(np.sum(source) * cell_volume)
    return {
        'axial_z_m': [float(z) for z in operator.z],
        'outward_heat_flux_W_m2': [float(q) for q in q_out],
        'solid_wall_surface_temperature_K': [float(t) for t in surface_t],
        'wall_heat_loss_W': total_q_out,
        'mean_outward_heat_flux_W_m2': float(total_q_out / total_area),
        'min_outward_heat_flux_W_m2': float(np.min(q_out)),
        'max_outward_heat_flux_W_m2': float(np.max(q_out)),
        'wall_area_m2': float(total_area),
        'h_wall_W_m2_K': float(operator.hwall),
        'wall_temperature_K': float(operator.twall),
        'radial_solid_conductivity_W_m_K': float(operator.lr),
        'distance_last_fv_center_to_wall_m': float(operator.wall_center_distance),
        'h_effective_W_m2_K': float(operator.wall_h_eff),
        'wall_heat_source_integrated_W': total_source,
        'discrete_wall_energy_defect_W': float(abs(total_source + total_q_out)),
        'conduction_vs_robin_max_defect_W_m2': float(np.max(np.abs(conductive_q-q_out))),
    }


def compare_wall_flux(coarse, finer):
    """Compare wall fluxes at matching axial segments, without interpolation."""
    zc = np.asarray(coarse['axial_z_m'], dtype=float)
    zf = np.asarray(finer['axial_z_m'], dtype=float)
    if zc.shape != zf.shape or not np.allclose(zc, zf, atol=1e-12, rtol=0):
        raise ValueError('Wall profiles require identical axial FV cells')
    qc = np.asarray(coarse['outward_heat_flux_W_m2'], dtype=float)
    qf = np.asarray(finer['outward_heat_flux_W_m2'], dtype=float)
    dq = qc - qf
    mean_abs = float(np.mean(np.abs(dq)))
    l2 = float(np.sqrt(np.mean(dq**2)))
    ref = float(finer['wall_heat_loss_W'])
    difference = float(coarse['wall_heat_loss_W'] - ref)
    return {
        'wall_heat_loss_signed_difference_W': difference,
        'wall_heat_loss_absolute_difference_W': abs(difference),
        'wall_heat_loss_relative_difference': (float(abs(difference)/abs(ref))
                                               if ref != 0 else None),
        'wall_flux_axial_L1_W_m2': mean_abs,
        'wall_flux_axial_L2_W_m2': l2,
        'wall_flux_axial_Linf_W_m2': float(np.max(np.abs(dq))),
    }


__all__ = ['wall_flux_snapshot', 'compare_wall_flux']
