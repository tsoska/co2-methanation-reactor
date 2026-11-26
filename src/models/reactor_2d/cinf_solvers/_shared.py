"""
Shared utilities for C-infinity fixed-topology 2-D reactor solvers.

The solvers in this package avoid data-dependent termination and hard adaptive
branches.  Fixed loop counts define the unrolled computational graph; smooth
primitives replace branch-like decisions inside that graph.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ....chemistry import MixtureState, RGAS
from ....numerics.operators import radial_conduction_operator, radial_diffusion_operator
from ....numerics.postprocessing import area_average
from ....physics.transport import PackedBedTransport
from ..diagnostics import LayerNumericalDiagnostics, layer_diagnostics
from ..equation.assembly import assemble_coupled_transport_step_system
from .smooth_primitives import safe_smooth_divide, smooth_abs


@dataclass(frozen=True)
class CinFSolverStats:
    residual_norm_inf: float
    residual_norm_l2: float
    fixed_iterations: int
    residual_evaluations: int


def grid_attr(grid, name: str, default):
    """Static configuration lookup; not part of the differentiable map."""
    return getattr(grid, name, default)


def _flatten_state(concentrations: np.ndarray, temperature: np.ndarray, pressure: float, total_flow: float) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(concentrations, dtype=float).reshape(-1),
            np.asarray(temperature, dtype=float).reshape(-1),
            np.asarray([pressure, total_flow], dtype=float),
        ]
    )


def _unpack_state(model, state: np.ndarray, *, smooth_floors: bool = True):
    """Unpack one axial slice and apply model-level smooth floors."""
    grid = model.inputs.grid
    species_count = len(model.species_order)
    radial_count = grid.Nr
    c_end = species_count * radial_count
    t_end = c_end + radial_count
    concentrations = np.asarray(state[:c_end], dtype=float).reshape(species_count, radial_count)
    temperature = np.asarray(state[c_end:t_end], dtype=float)
    if smooth_floors:
        concentrations = model.floor_concentration(concentrations)
        temperature = model.floor_value(temperature, model.inputs.grid.temperature_floor_K, beta=0.1)
        pressure = float(model.floor_value(state[-2], model.inputs.grid.pressure_floor_Pa, beta=1e-4))
        total_flow = float(model.floor_value(state[-1], model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12))
    else:
        pressure = float(state[-2])
        total_flow = float(state[-1])
    return concentrations, temperature, pressure, total_flow


def _local_transport_state(model, concentrations: np.ndarray, temperature: np.ndarray, pressure: float, total_flow: float):
    geometry = model.inputs.geometry
    mean_temperature = float(model.floor_value(area_average(temperature, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1))
    ideal_gas_total_concentration = float(
        model.floor_concentration(safe_smooth_divide(pressure, RGAS * mean_temperature, floor=1e-30))
    )
    velocity = float(
        model.floor_value(
            safe_smooth_divide(total_flow, ideal_gas_total_concentration * geometry.cross_section_area_m2, floor=1e-30),
            1.0e-12,
            beta=1.0e12,
        )
    )
    mean_state = MixtureState(
        pressure_Pa=float(pressure),
        temperature_K=mean_temperature,
        mole_fractions=model.bulk_mole_fractions(concentrations),
    )
    properties = model.catalog.mixture_properties(mean_state)
    return velocity, properties


def _temperature_radial_conduction_operator(model, properties, velocity: float):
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
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    return radial_diffusion_operator(
        grid.Nr,
        geometry.radius_m,
        grid.radial_species_diffusivity_m2_s,
        method=grid.radial_discretization,
    ).matrix


def _rate_area_mean(model, concentrations: np.ndarray, temperature: np.ndarray, pressure: float) -> float:
    rates, _, _ = model.cell_reaction_terms(concentrations, temperature, pressure)
    return float(area_average(smooth_abs(rates, eps=1e-30), model.weights))


def finite_difference_jacobian(func, x: np.ndarray, step: float = 1.0e-6) -> np.ndarray:
    """Fixed central-difference Jacobian with component-relative perturbations."""
    x = np.asarray(x, dtype=float)
    f0 = np.asarray(func(x), dtype=float)
    jacobian = np.empty((f0.size, x.size), dtype=float)
    for column_index in range(x.size):
        dx = np.zeros_like(x)
        h = float(step) * max(abs(float(x[column_index])), 1.0)
        dx[column_index] = h
        fp = np.asarray(func(x + dx), dtype=float)
        fm = np.asarray(func(x - dx), dtype=float)
        jacobian[:, column_index] = (fp - fm) / (2.0 * h)
    return jacobian


def regularized_gauss_newton_update(
    func,
    x: np.ndarray,
    *,
    step: float = 1.0e-6,
    damping: float = 0.65,
    regularization: float = 1.0e-4,
    residual: np.ndarray | None = None,
    jacobian: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """One fixed Levenberg-Marquardt/Gauss-Newton update.

    Returns the updated state, updated residual, Jacobian used, and the
    number of residual evaluations consumed by the step.
    """
    residual_evaluations = 0
    if residual is None:
        residual = np.asarray(func(x), dtype=float)
        residual_evaluations += 1
    else:
        residual = np.asarray(residual, dtype=float)

    if jacobian is None:
        jacobian = finite_difference_jacobian(func, x, step=step)
        residual_evaluations += 2 * x.size
    else:
        jacobian = np.asarray(jacobian, dtype=float)

    matrix = jacobian.T @ jacobian + float(regularization) * np.eye(x.size)
    rhs = -jacobian.T @ residual
    delta = np.linalg.solve(matrix, rhs)
    x_new = x + float(damping) * delta
    residual_new = np.asarray(func(x_new), dtype=float)
    residual_evaluations += 1
    return x_new, residual_new, jacobian, residual_evaluations


def _eos_relative_mismatch(model, concentrations: np.ndarray, temperature: np.ndarray, pressure: float):
    total_concentration = model.floor_concentration(np.sum(concentrations, axis=0))
    ideal_total_concentration = model.floor_concentration(
        safe_smooth_divide(
            pressure,
            RGAS * model.floor_value(temperature, model.inputs.grid.temperature_floor_K, beta=0.1),
            floor=1e-30,
        )
    )
    relative = safe_smooth_divide(
        smooth_abs(total_concentration - ideal_total_concentration, eps=1e-30),
        ideal_total_concentration,
        floor=1e-30,
    )
    return float(area_average(relative, model.weights)), float(np.max(relative))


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
    """Diagnostics are not part of derivative propagation; keep them explicit."""
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    dz = geometry.length_m / grid.Nz
    rows: list[LayerNumericalDiagnostics] = []
    for layer_index in range(grid.Nz):
        concentrations = concentration_history[layer_index]
        temperature = temperature_history[layer_index]
        pressure = pressure_history[layer_index]
        total_flow = total_flow_history[layer_index]
        velocity, properties = _local_transport_state(model, concentrations, temperature, pressure, total_flow)
        temperature_radial_operator = _temperature_radial_conduction_operator(model, properties, velocity)
        volumetric_heat_capacity = float(
            model.floor_value(properties.density_kg_per_m3 * properties.cp_mass_J_per_kg_K, 1e-12, beta=1e12)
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
                axial_solver_step_size_m=float(z_m[layer_index + 1] - z_m[layer_index]),
            )
        )
    return rows


def mix_state_tuples(states: list[tuple[np.ndarray, np.ndarray, float, float]], weights: np.ndarray):
    """Smooth mixture of candidate solver paths."""
    weights = np.asarray(weights, dtype=float)
    concentrations = np.sum(np.stack([state[0] for state in states], axis=0) * weights[:, None, None], axis=0)
    temperature = np.sum(np.stack([state[1] for state in states], axis=0) * weights[:, None], axis=0)
    pressure = float(np.sum(np.asarray([state[2] for state in states], dtype=float) * weights))
    total_flow = float(np.sum(np.asarray([state[3] for state in states], dtype=float) * weights))
    return concentrations, temperature, pressure, total_flow


__all__ = [
    "CinFSolverStats",
    "grid_attr",
    "_flatten_state",
    "_unpack_state",
    "_local_transport_state",
    "_temperature_radial_conduction_operator",
    "_species_radial_diffusion_operator_matrix",
    "_rate_area_mean",
    "finite_difference_jacobian",
    "regularized_gauss_newton_update",
    "_build_diagnostics",
    "mix_state_tuples",
]
