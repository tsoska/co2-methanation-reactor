"""
C∞ fixed-topology Method-of-Lines (MOL) solver.

Solver identity
---------------
    solver_type = "cinf_method_of_lines"
    algorithm_mode = "cinf"

What makes it C∞
----------------
Every data-dependent branch in the normal MOL solver is replaced by a smooth
functional equivalent.  See ``cinf_solvers/fully_coupled.py`` for the full list
of substitutions; the same smooth primitives are used here.

Integration modes
-----------------
This solver supports two axial integration strategies selected by the
``two_d_mol_integration_mode`` NumericsConfig knob:

  "rk4_fixed"  (default)
      The axial coordinate is marched from z=0 to z=L in exactly
      ``Nz`` uniform steps of width dz=L/Nz.  Each step applies
      ``fixed_rk_substeps_per_layer`` classical RK4 microsteps.
      The topology (number of steps × microsteps) is a compile-time
      constant, making the entire forward pass a smooth fixed-length
      recurrent computation.  No adaptive step-size logic is used.

  "ivp"
      Falls back to scipy.integrate.solve_ivp with the smooth RHS
      (all branches replaced by soft activations).  This is useful for
      debugging and cross-validation because it uses adaptive step-size
      control, but the resulting map is no longer topology-fixed and
      therefore not suitable for higher-order AD through the solver.

Differences from the adaptive (normal) MOL solver
--------------------------------------------------
  - No retry loop on step-underflow (``mol_retry_on_stiffness`` is ignored).
  - No conditional post-scan warning (nonlinearity flags still logged but
    via smooth comparisons that do not branch execution).
  - State is sanitised between each RK4 step via smooth_clip to prevent
    floating-point blow-up while preserving differentiability.

Relevant NumericsConfig knobs
------------------------------
    two_d_mol_integration_mode      : "rk4_fixed" | "ivp"      (default "rk4_fixed" for cinf)
    two_d_fixed_rk_substeps_per_layer : RK4 microsteps / layer  (default 16; use ≥64 for Zhang)
    two_d_axial_solver_method       : used only in "ivp" mode   (default "BDF")
    two_d_axial_solver_rtol/atol    : used only in "ivp" mode

Selecting this solver
---------------------
    NumericsConfig(
        two_d_solver_type = "method_of_lines",  # base family
        algorithm_mode   = "cinf",             # → cinf_method_of_lines
        two_d_mol_integration_mode = "rk4_fixed",
    )
"""
from __future__ import annotations

import logging
import numpy as np
from scipy.integrate import solve_ivp

from ....physics.transport import PackedBedTransport
from ..equation.sources import total_flow_source_per_volume
from ..postprocess import build_full_chemistry_2d_result
from ._shared import (
    _build_diagnostics,
    _flatten_state,
    _local_transport_state,
    _species_radial_diffusion_operator_matrix,
    _temperature_radial_conduction_operator,
    _unpack_state,
    grid_attr,
)
from .smooth_primitives import safe_smooth_divide

LOGGER = logging.getLogger(__name__)


def _sanitize_state_vector(model, y: np.ndarray) -> np.ndarray:
    """Keep the flattened state finite and softly bounded for fixed RK updates."""
    grid = model.inputs.grid
    concentrations, temperature, pressure, total_flow = _unpack_state(model, y, smooth_floors=True)
    max_concentration = float(grid_attr(grid, "cinf_concentration_ceiling_mol_per_m3", 1.0e6))
    max_temperature = float(grid_attr(grid, "cinf_temperature_ceiling_K", 2500.0))
    max_pressure = float(grid_attr(grid, "cinf_pressure_ceiling_Pa", 1.0e8))
    max_total_flow = float(grid_attr(grid, "cinf_total_flow_ceiling_mol_per_s", 1.0e3))
    concentrations = model.smooth_clip(concentrations, lower=model.inputs.grid.concentration_floor_mol_per_m3, upper=max_concentration, beta=20.0)
    temperature = model.smooth_clip(temperature, lower=model.inputs.grid.temperature_floor_K, upper=max_temperature, beta=0.1)
    pressure = float(model.smooth_clip(pressure, lower=model.inputs.grid.pressure_floor_Pa, upper=max_pressure, beta=1e-4))
    total_flow = float(model.smooth_clip(total_flow, lower=model.inputs.grid.total_flow_floor_mol_per_s, upper=max_total_flow, beta=1e6))
    return _flatten_state(concentrations, temperature, pressure, total_flow)


def solve_cinf_method_of_lines(model, result_type):
    """Solve the reactor with fixed unrolled RK4 axial integration."""
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    z = np.linspace(0.0, geometry.length_m, grid.Nz + 1)
    dz = geometry.length_m / grid.Nz
    integration_mode = str(grid_attr(grid, "mol_integration_mode", "rk4_fixed")).strip().lower()
    microsteps = max(1, int(grid_attr(grid, "fixed_rk_substeps_per_layer", 16)))
    h = dz / microsteps
    print_progress = bool(grid_attr(grid, "method_of_lines_print_progress", True))
    log_every_layers = max(int(grid_attr(grid, "method_of_lines_log_every_n_eval_points", 8)), 1)

    species_radial_operator = _species_radial_diffusion_operator_matrix(model)
    c0, T0, P0, F0 = model.initial_profiles()
    state = _sanitize_state_vector(model, _flatten_state(c0, T0, P0, F0))
    porosity_factor = 1.0 - geometry.bed_porosity
    rhs_evaluations = 0

    def rhs(_z: float, y: np.ndarray) -> np.ndarray:
        nonlocal rhs_evaluations
        rhs_evaluations += 1
        concentrations, temperature, pressure, total_flow = _unpack_state(model, _sanitize_state_vector(model, y), smooth_floors=True)
        velocity, properties = _local_transport_state(model, concentrations, temperature, pressure, total_flow)
        temperature_operator = _temperature_radial_conduction_operator(model, properties, velocity)
        rates, _, heat_release = model.cell_reaction_terms(concentrations, temperature, pressure)

        dC_dz = np.empty_like(concentrations)
        for species_index, nu in enumerate(model.stoichiometric_vector):
            dC_dz[species_index] = safe_smooth_divide(
                species_radial_operator @ concentrations[species_index] + nu * rates * porosity_factor,
                velocity,
                floor=1.0e-30,
            )

        rho_cp = float(model.floor_value(properties.density_kg_per_m3 * properties.cp_mass_J_per_kg_K, 1e-12, beta=1e12))
        dT_dz = safe_smooth_divide(
            temperature_operator.matrix @ temperature + temperature_operator.source + heat_release,
            rho_cp * velocity,
            floor=1.0e-30,
        )
        dP_dz = PackedBedTransport.ergun_dPdz(geometry, properties, velocity)
        dF_dz = (
            total_flow_source_per_volume(model.stoichiometric_vector, rates, model.weights, geometry.bed_porosity)
            * geometry.cross_section_area_m2
        )
        derivative = _flatten_state(dC_dz, dT_dz, dP_dz, dF_dz)
        return np.nan_to_num(derivative, nan=0.0, posinf=1.0e150, neginf=-1.0e150)

    concentration_history: list[np.ndarray] = []
    temperature_history: list[np.ndarray] = []
    pressure_history: list[float] = []
    total_flow_history: list[float] = []
    rate_history: list[np.ndarray] = []
    heat_history: list[np.ndarray] = []

    def append_current(y: np.ndarray) -> None:
        concentrations, temperature, pressure, total_flow = _unpack_state(model, _sanitize_state_vector(model, y), smooth_floors=True)
        concentration_history.append(concentrations.copy())
        temperature_history.append(temperature.copy())
        pressure_history.append(float(pressure))
        total_flow_history.append(float(total_flow))
        rates, _, heat = model.cell_reaction_terms(concentrations, temperature, pressure)
        rate_history.append(rates.copy())
        heat_history.append(heat.copy())

    append_current(state)
    if print_progress:
        LOGGER.info(
            "[cinf-MOL] mode=%s  Nz=%d  Nr=%d  microsteps_per_layer=%d",
            integration_mode,
            grid.Nz,
            grid.Nr,
            microsteps,
        )
    if integration_mode in {"ivp", "solve_ivp"}:
        base_max_step = grid_attr(grid, "axial_solver_max_step_m", None)
        if base_max_step is None:
            base_max_step = geometry.length_m / grid.Nz
        solution = solve_ivp(
            rhs,
            (0.0, geometry.length_m),
            state,
            method=grid_attr(grid, "axial_solver_method", "BDF"),
            t_eval=z,
            rtol=float(grid_attr(grid, "axial_solver_rtol", 1.0e-6)),
            atol=float(grid_attr(grid, "axial_solver_atol", 1.0e-9)),
            max_step=float(base_max_step),
        )
        if not solution.success:
            raise RuntimeError(f"[cinf-MOL] solve_ivp failed: {solution.message}")
        concentration_history.clear()
        temperature_history.clear()
        pressure_history.clear()
        total_flow_history.clear()
        rate_history.clear()
        heat_history.clear()
        for col in range(solution.y.shape[1]):
            append_current(solution.y[:, col])
        if print_progress:
            LOGGER.info("[cinf-MOL] solve_ivp completed  rhs_evals=%d", rhs_evaluations)
    else:
        current_z = 0.0
        co2_index = model.species_order.index("CO2")
        inlet_co2 = max(float(np.mean(c0[co2_index])), 1.0e-30)
        for layer_index in range(grid.Nz):
            for _micro in range(microsteps):
                s0 = _sanitize_state_vector(model, state)
                k1 = rhs(current_z, s0)
                s1 = _sanitize_state_vector(model, s0 + 0.5 * h * k1)
                k2 = rhs(current_z + 0.5 * h, s1)
                s2 = _sanitize_state_vector(model, s0 + 0.5 * h * k2)
                k3 = rhs(current_z + 0.5 * h, s2)
                s3 = _sanitize_state_vector(model, s0 + h * k3)
                k4 = rhs(current_z + h, s3)
                state = _sanitize_state_vector(model, s0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
                current_z += h
            append_current(state)
            if print_progress and ((layer_index == 0) or ((layer_index + 1) % log_every_layers == 0) or (layer_index + 1 == grid.Nz)):
                c_log, T_log, P_log, _F_log = _unpack_state(model, _sanitize_state_vector(model, state), smooth_floors=True)
                conversion_log = 1.0 - float(np.mean(c_log[co2_index])) / inlet_co2
                LOGGER.info(
                    "[cinf-MOL] z=%.4f/%.4f m (%.1f%%)  T_area=%.2f K  P=%.3f bar  X_CO2~=%.5f  rhs_evals=%d",
                    current_z,
                    geometry.length_m,
                    100.0 * current_z / max(geometry.length_m, 1.0e-30),
                    float(np.average(T_log, weights=model.weights)),
                    float(P_log) / 1.0e5,
                    conversion_log,
                    rhs_evaluations,
                )

    numerical_diagnostics = _build_diagnostics(
        model,
        z,
        concentration_history,
        temperature_history,
        pressure_history,
        total_flow_history,
        species_radial_operator,
        rate_history,
        heat_history,
        rhs_evaluations,
    )
    result = build_full_chemistry_2d_result(
        model=model,
        result_type=result_type,
        z_m=z,
        concentration_history=concentration_history,
        temperature_history=temperature_history,
        pressure_history=pressure_history,
        total_flow_history=total_flow_history,
        rate_history=rate_history,
        heat_history=heat_history,
    )
    object.__setattr__(result, "numerical_diagnostics", numerical_diagnostics)
    object.__setattr__(result, "cinf_solver", "fixed_rk4_method_of_lines")
    object.__setattr__(result, "cinf_fixed_rk_substeps_per_layer", microsteps)
    object.__setattr__(result, "cinf_rhs_evaluations", rhs_evaluations)
    return result


solve_method_of_lines = solve_cinf_method_of_lines

__all__ = ["solve_cinf_method_of_lines", "solve_method_of_lines"]
