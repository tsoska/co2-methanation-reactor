"""mesh-independent comparison norms and physical endpoint audits.

Comparisons integrate piecewise-constant FV fields over a *common refinement*
of the two cylindrical meshes.  They do not claim an analytic/continuum truth.
"""
from __future__ import annotations

import numpy as np

from ._two_temperature_rhs import TwoTemperatureErgunEOSSpatialRHS
from ._two_temperature_verification import audit_two_temperature_snapshot


def axisymmetric_field_errors(field_a, field_b, radius_m, length_m,
                              radial_edges_a=None, radial_edges_b=None):
    """Volume-weighted L1/L2/Linf errors between different (Nz,Nr) FV grids.

    Annuli carry measure pi*d(r^2), so uniform averaging in r would be wrong.
    Use the union of all face coordinates: each source field is constant on
    each intersection cell and is never interpolated at arbitrary points.
    Supports (..., Nz, Nr), e.g. full histories with matching time samples.
    """
    a = np.asarray(field_a, dtype=float)
    b = np.asarray(field_b, dtype=float)
    if a.ndim < 2 or b.ndim != a.ndim or a.shape[:-2] != b.shape[:-2]:
        raise ValueError('Fields must share leading dimensions and have Nz,Nr axes')
    if not (np.isfinite(a).all() and np.isfinite(b).all()
            and np.isfinite(radius_m) and radius_m > 0
            and np.isfinite(length_m) and length_m > 0):
        raise ValueError('Fields and cylindrical geometry must be finite/positive')
    za = np.linspace(0., length_m, a.shape[-2] + 1)
    zb = np.linspace(0., length_m, b.shape[-2] + 1)
    ra = (np.linspace(0., radius_m, a.shape[-1] + 1) if radial_edges_a is None
          else np.asarray(radial_edges_a, dtype=float))
    rb = (np.linspace(0., radius_m, b.shape[-1] + 1) if radial_edges_b is None
          else np.asarray(radial_edges_b, dtype=float))
    for edges, field in ((ra, a), (rb, b)):
        if (edges.shape != (field.shape[-1]+1,) or not np.all(np.isfinite(edges))
                or np.any(np.diff(edges) <= 0)
                or not np.isclose(edges[0], 0., rtol=0, atol=1e-12)
                or not np.isclose(edges[-1], radius_m, rtol=0, atol=1e-12)):
            raise ValueError('Radial FV faces must span 0..R with Nr+1 increasing coordinates')
    zu = np.unique(np.concatenate((za, zb)))
    ru = np.unique(np.concatenate((ra, rb)))
    zm = .5 * (zu[1:] + zu[:-1])
    rm = .5 * (ru[1:] + ru[:-1])
    ia = np.clip(np.searchsorted(za, zm, side='right') - 1, 0, a.shape[-2] - 1)
    ib = np.clip(np.searchsorted(zb, zm, side='right') - 1, 0, b.shape[-2] - 1)
    ja = np.clip(np.searchsorted(ra, rm, side='right') - 1, 0, a.shape[-1] - 1)
    jb = np.clip(np.searchsorted(rb, rm, side='right') - 1, 0, b.shape[-1] - 1)
    a_union = np.take(np.take(a, ia, axis=-2), ja, axis=-1)
    b_union = np.take(np.take(b, ib, axis=-2), jb, axis=-1)
    difference = a_union - b_union
    cell_volumes = np.diff(zu)[:, None] * np.pi * np.diff(ru**2)[None, :]
    volume = float(np.sum(cell_volumes))
    l1 = np.sum(np.abs(difference) * cell_volumes, axis=(-2, -1)) / volume
    l2 = np.sqrt(np.sum(difference**2 * cell_volumes, axis=(-2, -1)) / volume)
    linf = np.max(np.abs(difference), axis=(-2, -1))
    return {'L1': float(np.max(l1)), 'L2': float(np.max(l2)),
            'Linf': float(np.max(linf)),
            'L1_final': float(np.asarray(l1).reshape(-1)[-1]),
            'L2_final': float(np.asarray(l2).reshape(-1)[-1]),
            'Linf_final': float(np.asarray(linf).reshape(-1)[-1])}


def solution_field_errors(model_a, result_a, model_b, result_b):
    """Same physical times, inlet/geometry/species; different FV discretization."""
    if not np.array_equal(result_a.t_s, result_b.t_s):
        raise ValueError('Compare solutions only at identical stored physical times')
    if model_a.species_order != model_b.species_order:
        raise ValueError('Species ordering must match')
    ga = model_a.inputs.geometry
    gb = model_b.inputs.geometry
    if not (np.isclose(ga.length_m, gb.length_m, rtol=0, atol=1e-14)
            and np.isclose(ga.radius_m, gb.radius_m, rtol=0, atol=1e-14)):
        raise ValueError('Geometry must match for cross-grid norms')

    def error(field_a, field_b):
        return axisymmetric_field_errors(field_a, field_b,
                                         ga.radius_m, ga.length_m,
                                         radial_edges_a=model_a.radial_grid.edges,
                                         radial_edges_b=model_b.radial_grid.edges)

    result = {
        'Tg_K': error(result_a.temperature_K, result_b.temperature_K),
        'Ts_K': error(result_a.solid_temperature_K, result_b.solid_temperature_K),
    }
    for species in model_a.species_order:
        result[f'C_{species}_mol_m3'] = error(
            result_a.concentration_mol_m3[species],
            result_b.concentration_mol_m3[species])
    return result


def endpoint_reactor_metrics(model, result):
    """Final FV boundary, reaction, inventory and independent energy checks."""
    op = TwoTemperatureErgunEOSSpatialRHS(model)
    c = np.stack([result.concentration_mol_m3[name][-1]
                  for name in model.species_order])
    tg = np.asarray(result.temperature_K[-1])
    ts = np.asarray(result.solid_temperature_K[-1])
    snap = op.flow.snapshot(c, tg)
    adv, diff_axial, _ = op._transport_fluxes(c, snap.face_velocity_m_s)
    source, _ = op.reaction_sources(c, ts, snap.axial_pressure_Pa)
    rings = np.pi * np.diff(op.r_edges**2)
    volumes = op.dz * rings[None, :]
    species_in = np.sum((adv[:, 0] + diff_axial[:, 0]) * rings[None, :], axis=1)
    species_out = np.sum((adv[:, -1] + diff_axial[:, -1]) * rings[None, :], axis=1)
    ic = model.species_order.index('CO2')
    co2_in = float(species_in[ic])
    co2_out = float(species_out[ic])
    consumption = float(-np.sum(source[ic] * volumes))
    co2_inventory = float(op.eps * np.sum(c[ic] * volumes))
    # Evaluate the actual semidiscrete RHS rather than defining the inventory
    # derivative by rearranging the budget identity. This also exposes the
    # species balance defect if a transport operator is changed in the future.
    dc, _, _ = op.terms_two_temperature(c, tg, ts)
    inventory_rate = float(op.eps * np.sum(dc[ic] * volumes))
    co2_budget_defect = co2_in - co2_out - consumption - inventory_rate
    hotspot = np.unravel_index(np.argmax(ts), ts.shape)
    budget = audit_two_temperature_snapshot(op, c, tg, ts)
    rate_max = float(np.max(op.last_rate_mol_m3_s))
    return {
        'Tg_max_K': float(np.max(tg)),
        'Ts_max_K': float(np.max(ts)),
        'solid_hotspot_z_m': float(result.z_m[hotspot[0]]),
        'solid_hotspot_r_m': float(result.r_m[hotspot[1]]),
        'rate_max_mol_m3cat_s': rate_max,
        'CO2_inlet_fvm_mol_s': co2_in,
        'CO2_outlet_fvm_mol_s': co2_out,
        'CO2_inventory_mol': co2_inventory,
        'CO2_reaction_consumption_mol_s': consumption,
        'CO2_inventory_rate_rhs_mol_s': inventory_rate,
        'CO2_balance_defect_mol_s': float(co2_budget_defect),
        'CO2_fvm_boundary_deficit': (co2_in - co2_out) / co2_in,
        'CO2_reaction_fraction': consumption / co2_in,
        'CO2_inventory_fraction': inventory_rate / co2_in,
        'inlet_total_FVM_mol_s': float(np.sum(species_in)),
        'inlet_pressure_bar': float(snap.inlet_pressure_Pa / 1e5),
        'outlet_pressure_bar': float(op.flow.pout / 1e5),
        'species_budget_max_defect_mol_s': float(np.max(
            np.abs(budget.species_balance_rate_error_mol_s))),
        'energy_budget_defect_W': float(abs(budget.total_energy_balance_rate_error_W)),
    }


__all__ = ['axisymmetric_field_errors', 'solution_field_errors',
           'endpoint_reactor_metrics']
