"""
Shared private utilities for all 2-D reactor solvers.

These helpers are used by method_of_lines.py, coupled_layer.py, and
fully_coupled.py.  Nothing in this module is part of the public API.

Contents
--------
State packing / unpacking
    _flatten_state
    _unpack_state

Local transport evaluation
    _local_transport_state

EOS consistency check
    _eos_relative_mismatch

Radial operator builders
    _temperature_radial_conduction_operator
    _species_radial_diffusion_operator_matrix

Nonlinearity / explosion detection
    _rate_area_mean
    _check_nonlinearity

Post-solve diagnostics
    _build_diagnostics
"""
from __future__ import annotations

import logging
import numpy as np

from ....chemistry import MixtureState, RGAS
from ....numerics.operators import radial_conduction_operator, radial_diffusion_operator
from ....numerics.postprocessing import area_average
from ....physics.transport import PackedBedTransport
from ..diagnostics import LayerNumericalDiagnostics, layer_diagnostics
from ..equation.assembly import assemble_coupled_transport_step_system

LOGGER = logging.getLogger(__name__)


def _flatten_state(
    concentrations: np.ndarray,
    temperature: np.ndarray,
    pressure: float,
    total_flow: float,
) -> np.ndarray:
    """Pack the axial-slice state into a single 1-D vector.

    Layout: [C_1...C_Ns (all radial cells), T (all radial cells), P, F_tot]
    Size:   Ns*Nr + Nr + 2
    """
    return np.concatenate(
        [
            np.asarray(concentrations, dtype=float).reshape(-1),
            np.asarray(temperature, dtype=float),
            np.asarray([pressure, total_flow], dtype=float),
        ]
    )


def _unpack_state(
    model,
    state: np.ndarray,
    *,
    smooth_floors: bool,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Unpack a flattened state vector and apply model-level algorithmic guards.

    Parameters
    ----------
    model : FullChemistry2DReactorModel
    state : 1-D array of size Ns*Nr + Nr + 2


    Returns
    -------
    concentrations : (Ns, Nr) mol/m3
    temperature    : (Nr,)    K
    pressure       : float    Pa
    total_flow     : float    mol/s
    """
    grid = model.inputs.grid
    species_count = len(model.species_order)
    radial_count = grid.Nr
    concentration_values = np.asarray(
        state[: species_count * radial_count], dtype=float
    ).reshape(species_count, radial_count)
    temperature_values = np.asarray(
        state[species_count * radial_count : species_count * radial_count + radial_count],
        dtype=float,
    )
    if smooth_floors:
        concentrations = model.floor_concentration(concentration_values)
        temperature = model.floor_value(temperature_values, model.inputs.grid.temperature_floor_K, beta=0.1)
        pressure = float(model.floor_value(state[-2], model.inputs.grid.pressure_floor_Pa, beta=1e-4))
        total_flow = float(model.floor_value(state[-1], model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12))
    else:
        concentrations = concentration_values
        temperature = temperature_values
        pressure = float(state[-2])
        total_flow = float(state[-1])
    return concentrations, temperature, pressure, total_flow


# ---------------------------------------------------------------------------
# Local transport evaluation (shared velocity / mixture properties)
# ---------------------------------------------------------------------------

def _local_transport_state(
    model,
    concentrations: np.ndarray,
    temperature: np.ndarray,
    pressure: float,
    total_flow: float,
):
    """Compute area-averaged superficial velocity and mixture properties.

    Uses the ideal-gas EOS:
        C_tot = P / (R * T_area)
        u     = F_tot / (C_tot * A_cross)

    Returns
    -------
    velocity   : float  m/s (superficial)
    properties : MixtureProperties
    """
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    mean_temperature = float(model.floor_value(area_average(temperature, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1))
    safe_pressure = float(model.floor_value(pressure, model.inputs.grid.pressure_floor_Pa, beta=1e-4))
    safe_total_flow = float(model.floor_value(total_flow, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12))
    
    ideal_gas_total_concentration = float(
        model.floor_concentration(safe_pressure / (RGAS * mean_temperature))
    )
    velocity = float(
        model.floor_value(
            safe_total_flow / (ideal_gas_total_concentration * geometry.cross_section_area_m2),
            1e-12,
            beta=1e12,
        )
    )
    safe_concentrations = model.floor_concentration(concentrations)
    mean_state = MixtureState(
        pressure_Pa=safe_pressure,
        temperature_K=mean_temperature,
        mole_fractions=model.bulk_mole_fractions(safe_concentrations),
    )
    properties = model.catalog.mixture_properties(mean_state)
    return velocity, properties


# ---------------------------------------------------------------------------
# EOS consistency diagnostic
# ---------------------------------------------------------------------------

def _eos_relative_mismatch(
    model,
    concentrations: np.ndarray,
    temperature: np.ndarray,
    pressure: float,
) -> tuple[float, float]:
    """Return (area_mean, max) of |C_tot - P/(RT)| / (P/(RT)) across radial cells.

    Values much larger than 0 indicate the solver has drifted from the
    ideal-gas equation of state, usually a sign of large step size.
    """
    total_concentration = model.floor_concentration(np.sum(concentrations, axis=0))
    ideal_total_concentration = model.floor_concentration(
        pressure / (RGAS * model.floor_value(temperature, model.inputs.grid.temperature_floor_K, beta=0.1))
    )
    relative = np.abs(total_concentration - ideal_total_concentration) / ideal_total_concentration
    return float(area_average(relative, model.weights)), float(np.max(relative))


# ---------------------------------------------------------------------------
# Radial operator builders
# ---------------------------------------------------------------------------

def _temperature_radial_conduction_operator(model, properties, velocity: float):
    """Assemble the radial heat-conduction operator (K_r^T, b_r^T) for a given flow state.

    Returns a named-tuple with .matrix (K_r^T) and .source (b_r^T).
    The full radial conduction term is:  K_r^T @ T + b_r^T

        K_r^T @ T + b_r^T  ~  (1/r) d/dr [ r * lam_eff * dT/dr ]   (FVM, Robin BC)

    Robin boundary condition at the wall:
        -lam_eff * dT/dr|_wall = h_eff * (T_surface - T_wall)

    Why there is a source vector b_r^T (absent in the species operator):
        Linearising the Robin BC gives two contributions to the last radial cell:
          - a diagonal correction added to K_r^T  (proportional to T_surface)
          - a constant source term  h_eff * T_wall * A_wall / V_cell  -> b_r^T
        The species wall BC is zero-flux (dC_i/dr = 0), so no flux enters the
        boundary cell and there is no source vector in K_r^D.

    where:
        lam_eff = max(lam_0, lam_Bauer-Schlunder(u, dp, lam_f))
        h_eff   = 0.5 * (h_Li-Finlayson(u) + h_wall_config)   [W/m2/K]
    """
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    wall_h = PackedBedTransport.wall_to_bed_heat_transfer(
        geometry,
        model.inputs.catalyst,
        properties,
        velocity,
        area_factor=model.inputs.heat_transfer.area_factor,
    )
    radial_thermal_conductivity = float(
        model.smooth_max(
            grid.radial_thermal_conductivity_W_m_K,
            PackedBedTransport.effective_radial_thermal_conductivity(
                geometry, model.inputs.catalyst, properties, velocity
            ),
            beta=20.0,
        )
    )
    effective_wall_h = 0.5 * (wall_h + model.inputs.heat_transfer.wall_heat_transfer_W_per_m2_K)
    return radial_conduction_operator(
        grid.Nr,
        geometry.radius_m,
        radial_thermal_conductivity,
        wall_coefficient_W_m2_K=effective_wall_h,
        wall_temperature_K=model.inputs.heat_transfer.wall_temperature_K,
        method=grid.radial_discretization,
    )


def _species_radial_diffusion_operator_matrix(model) -> np.ndarray:
    """Assemble the radial species diffusion matrix K_r^D.

    Returns the Nr x Nr matrix only — there is NO accompanying source vector.

        K_r^D C_i  ~  (1/r) d/dr [ r * D_eff * dC_i/dr ]   (FVM, zero-flux wall BC)

    The wall BC is zero-flux (dC_i/dr = 0 at r=R), so no flux enters the
    outermost radial cell and the boundary contributes zero to the RHS.
    This is why K_r^D is a pure matrix while the conduction operator
    _temperature_radial_conduction_operator returns (K_r^T, b_r^T).

    D_eff = radial_species_diffusivity_m2_s (same scalar for all species).
    """
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    return radial_diffusion_operator(
        grid.Nr,
        geometry.radius_m,
        grid.radial_species_diffusivity_m2_s,
        method=grid.radial_discretization,
    ).matrix


# ---------------------------------------------------------------------------
# Nonlinearity / explosion detection
# ---------------------------------------------------------------------------

def _rate_area_mean(
    model,
    concentrations: np.ndarray,
    temperature: np.ndarray,
    pressure: float,
) -> float:
    """Return the area-averaged absolute net reaction rate [mol/m3/s].

    Used as a scalar signal for proactive nonlinearity detection between
    consecutive axial layers.
    """
    rates, _, _ = model.cell_reaction_terms(concentrations, temperature, pressure)
    return float(area_average(np.abs(rates), model.weights))


def _check_nonlinearity(
    model,
    prev_temp: np.ndarray,
    curr_temp: np.ndarray,
    prev_rate: float,
    curr_rate: float,
    dz_m: float,
    label: str,
) -> bool:
    """Emit a WARNING and return True if strong nonlinearity / explosion is detected.

    Two independent indicators are checked:

    1. Temperature gradient (K/m):
         |dT/dz|_area = |T_area_curr - T_area_prev| / dz
         Flags if > grid.nonlinearity_temperature_threshold_K_per_m

    2. Reaction-rate explosion ratio (dimensionless):
         ratio = <|r|>_area_curr / <|r|>_area_prev
         Flags if > grid.nonlinearity_rate_ratio_threshold

    Both checks together give early warning of a thermal runaway front before
    it causes step underflow (MOL) or Newton divergence (coupled_layer).
    """
    grid = model.inputs.grid
    t_threshold = float(grid.nonlinearity_temperature_threshold_K_per_m)
    r_threshold = float(grid.nonlinearity_rate_ratio_threshold)

    delta_t_area = abs(
        float(area_average(curr_temp, model.weights))
        - float(area_average(prev_temp, model.weights))
    )
    temp_gradient = float(model.safe_divide(delta_t_area, dz_m, floor=1e-30))
    rate_ratio = float(model.safe_divide(curr_rate, prev_rate, floor=1e-30))

    triggered = False
    if temp_gradient > t_threshold:
        LOGGER.warning(
            "[%s] nonlinearity: temperature gradient %.1f K/m exceeds threshold %.1f K/m"
            "  (dz=%.4e m)",
            label, temp_gradient, t_threshold, dz_m,
        )
        triggered = True
    if rate_ratio > r_threshold:
        LOGGER.warning(
            "[%s] nonlinearity: rate ratio %.2f exceeds threshold %.2f"
            "  (prev=%.3e  curr=%.3e  mol/m3/s)",
            label, rate_ratio, r_threshold, prev_rate, curr_rate,
        )
        triggered = True
    return triggered


# ---------------------------------------------------------------------------
# Post-solve diagnostics builder
# ---------------------------------------------------------------------------

def _build_diagnostics(
    model,
    z_m: np.ndarray,
    concentration_history: list[np.ndarray],
    temperature_history: list[np.ndarray],
    pressure_history: list[float],
    total_flow_history: list[float],
    species_radial_diffusion_operator: np.ndarray,
    rate_history: list[np.ndarray],
    heat_history: list[np.ndarray],
    solver_nfev: int,
) -> list[LayerNumericalDiagnostics]:
    """Build per-layer numerical diagnostics from a completed solve history.

    For each layer k in [0, Nz):
      - Assembles the coupled radial transport matrix to report condition numbers.
      - Computes the EOS relative mismatch at the outlet face.
      - Records the axial step size and total solver function evaluations.

    Returns a list of length Nz.
    """
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    dz = geometry.length_m / grid.Nz
    rows: list[LayerNumericalDiagnostics] = []
    for layer_index in range(grid.Nz):
        concentrations = concentration_history[layer_index]
        temperature = temperature_history[layer_index]
        pressure = pressure_history[layer_index]
        total_flow = total_flow_history[layer_index]
        velocity, properties = _local_transport_state(
            model, concentrations, temperature, pressure, total_flow
        )
        temperature_radial_operator = _temperature_radial_conduction_operator(
            model, properties, velocity
        )
        volumetric_heat_capacity = float(
            model.floor_value(
                properties.density_kg_per_m3 * properties.cp_mass_J_per_kg_K,
                1e-12,
                beta=1e12,
            )
        )
        coupled_system = assemble_coupled_transport_step_system(
            concentrations_mol_m3=concentrations,
            temperature_K=temperature,
            species_radial_operator=species_radial_diffusion_operator,
            temperature_radial_operator=temperature_radial_operator.matrix,
            temperature_radial_source=temperature_radial_operator.source,
            rates_mol_m3_s=rate_history[layer_index],
            heat_release_W_m3=heat_history[layer_index],
            stoichiometric_vector=model.stoichiometric_vector,
            bed_porosity=geometry.bed_porosity,
            volumetric_heat_capacity_J_m3_K=volumetric_heat_capacity,
            superficial_velocity_m_per_s=velocity,
            dz_m=dz,
        )
        step_size = float(z_m[layer_index + 1] - z_m[layer_index])
        eos_mean, eos_max = _eos_relative_mismatch(
            model,
            concentration_history[layer_index + 1],
            temperature_history[layer_index + 1],
            pressure_history[layer_index + 1],
        )
        rows.append(
            layer_diagnostics(
                layer_index=layer_index,
                species_matrix=coupled_system.matrix,
                temperature_matrix=coupled_system.matrix,
                concentrations_mol_m3=concentration_history[layer_index + 1],
                temperature_K=temperature_history[layer_index + 1],
                pressure_Pa=pressure_history[layer_index + 1],
                total_molar_flow_mol_s=total_flow_history[layer_index + 1],
                eos_area_mean_relative_mismatch=eos_mean,
                eos_max_relative_mismatch=eos_max,
                axial_solver_nfev=solver_nfev,
                axial_solver_step_size_m=step_size,
            )
        )
    return rows


__all__ = [
    "_flatten_state",
    "_unpack_state",
    "_local_transport_state",
    "_eos_relative_mismatch",
    "_temperature_radial_conduction_operator",
    "_species_radial_diffusion_operator_matrix",
    "_rate_area_mean",
    "_check_nonlinearity",
    "_build_diagnostics",
]
