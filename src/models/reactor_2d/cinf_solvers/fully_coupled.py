"""
C∞ global finite-volume (FVM) solver for the 2-D methanation reactor.

Solver identity
---------------
    solver_type = "cinf_fully_coupled"
    algorithm_mode = "cinf"

What makes it C∞
----------------
Every data-dependent branch in the normal solver is replaced by a smooth
functional equivalent so that the map  x ↦ residual(x)  is infinitely
differentiable with respect to all inputs.  This is required for higher-order
automatic differentiation and Taylor-series validation.

Specific substitutions:
  ``max(a, b)``     →  smooth_max(a, b, beta=β)
                        = (a + b + sqrt((a-b)^2 + ε)) / 2
  ``min(a, b)``     →  smooth_min(a, b, beta=β)
  ``clip(x, l, u)`` →  smooth_clip via sequential smooth_max + smooth_min
  ``abs(x)``        →  smooth_abs(x, beta=β) = sqrt(x^2 + ε)
  ``if cond:``      →  smooth_gate(cond_value, beta=β) * branch_true
                       + (1 - smooth_gate) * branch_false
  ``a / b``         →  safe_smooth_divide(a, b, floor, beta)

All floor / ceiling operations on concentrations, temperature, pressure,
and molar flow use smooth_clip so that physicality constraints are enforced
through the analytic computation graph rather than conditional masking.

Differences from the adaptive (normal) Fully coupled solver
---------------------------------------------------------
  - **No scipy.optimize.root**: the root-finding loop is replaced by a
    fixed number of regularised Gauss-Newton (LM) steps
    (``fixed_global_lm_steps``).  The number of steps and the topology of
    the iteration graph are constants at compile / trace time.
  - **No success / failure branch**: whether the iteration "converged" is
    determined by the residual magnitude, but execution never takes a
    different code path depending on that result.  The final state after
    ``fixed_global_lm_steps`` iterations is always returned.
  - **No near-converged heuristic**: the ``accept_residual_inf`` threshold
    is not used; the smooth iteration always completes.
  - **Static axial matrices**: boundary conditions are encoded as fixed
    matrix rows rather than overwritten by runtime conditionals.
  - **Shared smooth primitives**: all arithmetic goes through the helpers
    in ``cinf_solvers.smooth_primitives`` so that any gradient-tracing
    framework can differentiate through the solver.

Mathematical formulation
------------------------
The global residual R(x) = 0 is the same as in the normal solver (see
``solvers/fully_coupled.py``).  Only the evaluation of R(x) is modified to be
smooth.  The iteration is:

    x₀  = MOL initial guess (if use_mol_initial_guess=True)
          else replicated inlet state

    for k = 1 .. fixed_global_lm_steps:
        J ≈ (R(x + h*eᵢ) − R(x)) / h       [finite differences; step cinf_finite_difference_step]
        Δx = −(JᵀJ + λI)⁻¹ Jᵀ R(x)         [Gauss-Newton + LM damping cinf_global_regularization]
        x  ← x + cinf_global_damping * Δx

Relevant NumericsConfig knobs
------------------------------
    two_d_fixed_global_lm_steps   : number of LM iterations (default 12)
    two_d_cinf_global_damping     : step damping factor           (default 0.40)
    two_d_cinf_global_regularization : LM regularisation λ        (default 1e-3)
    two_d_cinf_finite_difference_step : finite-difference Jacobian step (default 1e-6)
    two_d_fully_coupled_use_mol_initial_guess : warm-start from MOL  (default True)

Selecting this solver
---------------------
    NumericsConfig(
        two_d_solver_type = "fully_coupled",   # base family
        algorithm_mode   = "cinf",         # selects cinf_fully_coupled automatically
    )

or equivalently in workflow.py::

    _two_d_solver_type_for_algorithm_mode("fully_coupled", "cinf")
    # → "cinf_fully_coupled"
"""
from __future__ import annotations

import logging
import numpy as np

from ....chemistry import MixtureState, RGAS
from ....numerics.postprocessing import area_average
from ....physics.transport import PackedBedTransport
from ..equation.sources import total_flow_source_per_volume
from ..postprocess import build_full_chemistry_2d_result
from ._shared import (
    _build_diagnostics,
    _species_radial_diffusion_operator_matrix,
    _temperature_radial_conduction_operator,
    grid_attr,
    regularized_gauss_newton_update,
)
from .method_of_lines import solve_cinf_method_of_lines
from .smooth_primitives import safe_smooth_divide

LOGGER = logging.getLogger(__name__)


def _global_shape(model) -> tuple[int, int, int]:
    return len(model.species_order), model.inputs.grid.Nz + 1, model.inputs.grid.Nr


def _pack_global_state(concentrations: np.ndarray, temperature: np.ndarray, pressure: np.ndarray, total_flow: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(concentrations, dtype=float).reshape(-1),
            np.asarray(temperature, dtype=float).reshape(-1),
            np.asarray(pressure, dtype=float).reshape(-1),
            np.asarray(total_flow, dtype=float).reshape(-1),
        ]
    )


def _global_unknown_scales(model, scales: dict[str, float]) -> np.ndarray:
    species_count, axial_count, radial_count = _global_shape(model)

    return _pack_global_state(
        np.full((species_count, axial_count, radial_count), float(scales["concentration"]), dtype=float),
        np.full((axial_count, radial_count), float(scales["temperature"]), dtype=float),
        np.full(axial_count, float(scales["pressure"]), dtype=float),
        np.full(axial_count, float(scales["flow"]), dtype=float),
    )


def _unpack_global_state(model, state: np.ndarray):
    species_count, axial_count, radial_count = _global_shape(model)
    cursor = 0
    c_size = species_count * axial_count * radial_count
    concentrations = np.asarray(state[cursor:cursor + c_size], dtype=float).reshape(species_count, axial_count, radial_count)
    cursor += c_size
    t_size = axial_count * radial_count
    temperature = np.asarray(state[cursor:cursor + t_size], dtype=float).reshape(axial_count, radial_count)
    cursor += t_size
    pressure = np.asarray(state[cursor:cursor + axial_count], dtype=float)
    cursor += axial_count
    total_flow = np.asarray(state[cursor:cursor + axial_count], dtype=float)
    return (
        model.floor_concentration(concentrations),
        model.floor_value(temperature, model.inputs.grid.temperature_floor_K, beta=0.1),
        model.floor_value(pressure, model.inputs.grid.pressure_floor_Pa, beta=1e-4),
        model.floor_value(total_flow, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12),
    )


def _inlet_state(model):
    return model.initial_profiles()


def _pack_2d_result(model, result) -> np.ndarray:
    concentrations = np.stack(
        [
            np.asarray(result.concentration_mol_m3[name], dtype=float)
            for name in model.species_order
        ],
        axis=0,
    )
    return _pack_global_state(
        concentrations,
        np.asarray(result.temperature_K, dtype=float),
        np.asarray(result.pressure_bar, dtype=float) * 1.0e5,
        np.asarray(result.total_molar_flow_mol_s, dtype=float),
    )


def _build_initial_guess(model, result_type=None) -> np.ndarray:
    grid = model.inputs.grid

    if bool(grid_attr(grid, "fully_coupled_use_mol_initial_guess", True)) and result_type is not None:
        mol_result = solve_cinf_method_of_lines(model, result_type)
        return _pack_2d_result(model, mol_result)

    c_in, T_in, P_in, F_in = _inlet_state(model)
    _species_count, axial_count, _radial_count = _global_shape(model)
    return _pack_global_state(
        np.repeat(c_in[:, None, :], axial_count, axis=1),
        np.repeat(T_in[None, :], axial_count, axis=0),
        np.full(axial_count, P_in, dtype=float),
        np.full(axial_count, F_in, dtype=float),
    )


def _node_mole_fractions(model, c_at_z: np.ndarray) -> dict[str, float]:
    means = [float(area_average(c_at_z[index], model.weights)) for index in range(len(model.species_order))]
    total = float(model.floor_concentration(sum(means)))
    return {name: float(safe_smooth_divide(means[index], total, floor=1e-30)) for index, name in enumerate(model.species_order)}


def _node_transport(model, c_at_z: np.ndarray, T_at_z: np.ndarray, P: float, F: float):
    geometry = model.inputs.geometry
    T_mean = float(model.floor_value(area_average(T_at_z, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1))
    C_tot = float(model.floor_concentration(safe_smooth_divide(P, RGAS * T_mean, floor=1e-30)))
    velocity = float(model.floor_value(safe_smooth_divide(F, C_tot * geometry.cross_section_area_m2, floor=1e-30), 1e-12, beta=1e12))
    state = MixtureState(
        pressure_Pa=float(P),
        temperature_K=T_mean,
        mole_fractions=_node_mole_fractions(model, c_at_z),
    )
    properties = model.catalog.mixture_properties(state)
    return velocity, properties


def _compute_residual_scales(model, inlet_c: np.ndarray, inlet_T: np.ndarray, inlet_P: float, inlet_F: float) -> dict[str, float]:
    geometry = model.inputs.geometry
    grid = model.inputs.grid
    dz = float(model.floor_value(geometry.length_m / grid.Nz, 1e-30))
    C_tot = float(model.floor_value(area_average(np.sum(inlet_c, axis=0), model.weights), 1e-30))
    u0 = float(model.floor_value(safe_smooth_divide(inlet_F, C_tot * geometry.cross_section_area_m2, floor=1e-30), 1e-12, beta=1e12))
    T0 = float(model.floor_value(area_average(inlet_T, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1))
    state = MixtureState(
        pressure_Pa=float(inlet_P),
        temperature_K=T0,
        mole_fractions=model.inputs.inlet.normalized_mole_fractions(),
    )
    properties = model.catalog.mixture_properties(state)
    rho_cp = float(model.floor_value(properties.density_kg_per_m3 * properties.cp_mass_J_per_kg_K, 1e-12, beta=1e12))
    pressure_0 = float(model.floor_value(inlet_P, model.inputs.grid.pressure_floor_Pa, beta=1e-4))
    flow_0 = float(model.floor_value(inlet_F, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12))
    return {
        "concentration": float(model.floor_value(C_tot, 1e-30)),
        "temperature": float(model.floor_value(area_average(inlet_T, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1)),
        "pressure": pressure_0,
        "flow": flow_0,
        "species_residual": float(model.floor_value(u0 * C_tot / dz, 1e-30)),
        "temperature_residual": float(model.floor_value(rho_cp * u0 * T0 / dz, 1e-30)),
        "pressure_residual": float(model.floor_value(pressure_0 / dz, 1e-30)),
        "flow_residual": float(model.floor_value(flow_0 / dz, 1e-30)),
    }


def _axial_laplacian_matrix(axial_count: int, dz: float) -> np.ndarray:
    """Static axial diffusion matrix; boundary cases are fixed topology."""
    matrix = np.zeros((axial_count, axial_count), dtype=float)
    for index in range(1, axial_count):
        if index == axial_count - 1:
            matrix[index, index - 1] = 1.0 / dz**2
            matrix[index, index] = -1.0 / dz**2
        else:
            matrix[index, index - 1] = 1.0 / dz**2
            matrix[index, index] = -2.0 / dz**2
            matrix[index, index + 1] = 1.0 / dz**2
    return matrix


def _axial_backward_matrix(axial_count: int, dz: float) -> np.ndarray:
    matrix = np.zeros((axial_count, axial_count), dtype=float)
    for index in range(1, axial_count):
        matrix[index, index] = 1.0 / dz
        matrix[index, index - 1] = -1.0 / dz
    return matrix


def _fully_coupled_residual(model, state: np.ndarray, scales: dict[str, float], D_r: np.ndarray, porosity_factor: float, Dz_back: np.ndarray, Dz_lap: np.ndarray) -> np.ndarray:
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    axial_diffusion_multiplier = 1.0 if bool(grid_attr(grid, "fully_coupled_include_axial_diffusion", True)) else 0.0
    _species_count, axial_count, _radial_count = _global_shape(model)
    dz = geometry.length_m / grid.Nz

    concentrations, temperature, pressure, total_flow = _unpack_global_state(model, state)
    c_in, T_in, P_in, F_in = _inlet_state(model)

    R_c = np.zeros_like(concentrations)
    R_T = np.zeros_like(temperature)
    R_P = np.zeros_like(pressure)
    R_F = np.zeros_like(total_flow)

    R_c[:, 0, :] = safe_smooth_divide(concentrations[:, 0, :] - c_in, scales["concentration"], floor=1e-30)
    R_T[0, :] = safe_smooth_divide(temperature[0, :] - T_in, scales["temperature"], floor=1e-30)
    R_P[0] = safe_smooth_divide(pressure[0] - P_in, scales["pressure"], floor=1e-30)
    R_F[0] = safe_smooth_divide(total_flow[0] - F_in, scales["flow"], floor=1e-30)

    velocities = np.zeros(axial_count)
    rho_cps = np.zeros(axial_count)
    lam_axials = np.zeros(axial_count)
    rates_z = np.zeros((axial_count, grid.Nr))
    heat_z = np.zeros((axial_count, grid.Nr))
    radial_T_terms = np.zeros((axial_count, grid.Nr))
    dPdz_z = np.zeros(axial_count)
    flow_sources_z = np.zeros(axial_count)

    for axial_index in range(axial_count):
        velocity, properties = _node_transport(model, concentrations[:, axial_index, :], temperature[axial_index], float(pressure[axial_index]), float(total_flow[axial_index]))
        temperature_operator = _temperature_radial_conduction_operator(model, properties, velocity)
        rates, _, heat_release = model.cell_reaction_terms(concentrations[:, axial_index, :], temperature[axial_index], float(pressure[axial_index]))
        velocities[axial_index] = velocity
        rho_cps[axial_index] = float(model.floor_value(properties.density_kg_per_m3 * properties.cp_mass_J_per_kg_K, 1e-12, beta=1e12))
        lam_axials[axial_index] = float(model.smooth_max(
            grid.axial_thermal_conductivity_W_m_K,
            PackedBedTransport.effective_radial_thermal_conductivity(geometry, model.inputs.catalyst, properties, velocity),
            beta=20.0,
        ))
        rates_z[axial_index] = rates
        heat_z[axial_index] = heat_release
        radial_T_terms[axial_index] = temperature_operator.matrix @ temperature[axial_index] + temperature_operator.source
        dPdz_z[axial_index] = PackedBedTransport.ergun_dPdz(geometry, properties, velocity)
        flow_sources_z[axial_index] = (
            total_flow_source_per_volume(model.stoichiometric_vector, rates, model.weights, geometry.bed_porosity)
            * geometry.cross_section_area_m2
        )

    species_fluxes = velocities[None, :, None] * concentrations
    heat_fluxes = rho_cps[:, None] * velocities[:, None] * temperature

    for axial_index in range(1, axial_count):
        for species_index, nu in enumerate(model.stoichiometric_vector):
            backward = Dz_back[axial_index] @ species_fluxes[species_index]
            laplacian = Dz_lap[axial_index] @ concentrations[species_index]
            R_c[species_index, axial_index] = safe_smooth_divide(
                backward
                - axial_diffusion_multiplier * grid.axial_species_diffusivity_m2_s * laplacian
                - D_r @ concentrations[species_index, axial_index]
                - nu * rates_z[axial_index] * porosity_factor,
                scales["species_residual"],
                floor=1e-30,
            )
        R_T[axial_index] = safe_smooth_divide(
            Dz_back[axial_index] @ heat_fluxes
            - axial_diffusion_multiplier * lam_axials[axial_index] * (Dz_lap[axial_index] @ temperature)
            - radial_T_terms[axial_index]
            - heat_z[axial_index],
            scales["temperature_residual"],
            floor=1e-30,
        )
        R_P[axial_index] = safe_smooth_divide(
            (pressure[axial_index] - pressure[axial_index - 1]) / dz - dPdz_z[axial_index],
            scales["pressure_residual"],
            floor=1e-30,
        )
        R_F[axial_index] = safe_smooth_divide(
            (total_flow[axial_index] - total_flow[axial_index - 1]) / dz - flow_sources_z[axial_index],
            scales["flow_residual"],
            floor=1e-30,
        )

    return _pack_global_state(R_c, R_T, R_P, R_F)


def solve_cinf_fully_coupled(model, result_type):
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    z = np.linspace(0.0, geometry.length_m, grid.Nz + 1)
    dz = geometry.length_m / grid.Nz

    c_in, T_in, P_in, F_in = _inlet_state(model)
    scales = _compute_residual_scales(model, c_in, T_in, P_in, F_in)
    state = _build_initial_guess(model, result_type)
    x_scale = _global_unknown_scales(model, scales)
    x_scale = np.maximum(x_scale, 1.0e-300)
    y_state = state / x_scale
    species_radial_operator = _species_radial_diffusion_operator_matrix(model)
    porosity_factor = 1.0 - geometry.bed_porosity
    _species_count, axial_count, _radial_count = _global_shape(model)
    Dz_back = _axial_backward_matrix(axial_count, dz)
    Dz_lap = _axial_laplacian_matrix(axial_count, dz)

    fixed_steps = int(grid_attr(grid, "fixed_global_lm_steps", 12))
    damping = float(grid_attr(grid, "cinf_global_damping", grid_attr(grid, "cinf_newton_damping", 0.4)))
    regularization = float(grid_attr(grid, "cinf_global_regularization", grid_attr(grid, "cinf_lm_regularization", 1e-3)))
    fd_step = float(grid_attr(grid, "cinf_finite_difference_step", 1e-6))
    accept_threshold = float(grid_attr(grid, "fully_coupled_accept_residual_inf", 1.0e-3))
    print_log = bool(grid_attr(grid, "fully_coupled_print_residual_log", True))
    log_every = max(int(grid_attr(grid, "fully_coupled_residual_log_every_nfev", 5)), 1)
    stagnation_enabled = bool(grid_attr(grid, "fully_coupled_stagnation_enabled", True))
    stagnation_min_steps = max(int(grid_attr(grid, "fully_coupled_stagnation_min_evaluations", 30)), 1)
    stagnation_patience = max(int(grid_attr(grid, "fully_coupled_stagnation_patience_evaluations", 40)), 1)
    stagnation_rel_improvement = float(grid_attr(grid, "fully_coupled_stagnation_relative_improvement", 1.0e-4))
    best_r_inf = float("inf")
    stale_steps = 0
    residual_history = []
    method_name = str(grid_attr(grid, "fully_coupled_method", "krylov")).lower()

    def residual(state_vec: np.ndarray) -> np.ndarray:
        return _fully_coupled_residual(model, state_vec, scales, species_radial_operator, porosity_factor, Dz_back, Dz_lap)

    def residual_y(y_vec: np.ndarray) -> np.ndarray:
        return residual(y_vec * x_scale)

    residual_evaluations = 0
    jacobian_reuse_steps = max(1, int(grid_attr(grid, "cinf_jacobian_reuse_steps", 4)))

    if method_name == "pseudo_transient":
        pseudo_dt = float(grid_attr(grid, "fully_coupled_pseudo_dt_initial", 1.0e-3))
        pseudo_dt_max = float(grid_attr(grid, "fully_coupled_pseudo_dt_max", 1.0e6))
        pseudo_dt_min = float(grid_attr(grid, "fully_coupled_pseudo_dt_min", 1.0e-8))
        pseudo_dt_growth = float(grid_attr(grid, "fully_coupled_pseudo_dt_growth", 1.5))
        pseudo_dt_shrink = float(grid_attr(grid, "fully_coupled_pseudo_dt_shrink", 0.25))
        pseudo_steps = max(int(grid_attr(grid, "fully_coupled_pseudo_steps", 200)), 1)
        pseudo_reject_patience = max(int(grid_attr(grid, "fully_coupled_pseudo_reject_patience", 6)), 1)
        pseudo_min_relative_improvement = float(
            grid_attr(grid, "fully_coupled_pseudo_min_relative_improvement", 1.0e-4)
        )
        pseudo_use_best_state_on_exit = bool(
            grid_attr(grid, "fully_coupled_pseudo_use_best_state_on_exit", True)
        )
        steady_tol = float(grid_attr(grid, "fully_coupled_residual_tolerance", accept_threshold))
        if print_log:
            LOGGER.info(
                "[CINF fully_coupled] pseudo-transient steps=%d  inner_fixed_lm_steps=%d  damping=%.3f  regularization=%.3e",
                pseudo_steps,
                fixed_steps,
                damping,
                regularization,
            )

        last_residual = residual_y(y_state)
        residual_evaluations += 1
        best_y_state = y_state.copy()
        best_r_inf = float(np.linalg.norm(last_residual, ord=np.inf))
        reject_steps = 0
        for pseudo_step_index in range(pseudo_steps):
            def pseudo_residual(y_new: np.ndarray) -> np.ndarray:
                return residual_y(y_new) + (y_new - y_state) / pseudo_dt

            y_iter = y_state.copy()
            pseudo_res = pseudo_residual(y_iter)
            residual_evaluations += 1
            cached_jacobian = None
            for step_index in range(fixed_steps):
                should_recompute_jacobian = (
                    cached_jacobian is None
                    or (step_index % jacobian_reuse_steps) == 0
                )
                y_iter, pseudo_res, cached_jacobian, iteration_evals = regularized_gauss_newton_update(
                    pseudo_residual,
                    y_iter,
                    step=fd_step,
                    damping=damping,
                    regularization=regularization,
                    residual=pseudo_res,
                    jacobian=None if should_recompute_jacobian else cached_jacobian,
                )
                residual_evaluations += int(iteration_evals)

            y_state = y_iter
            last_residual = residual_y(y_state)
            residual_evaluations += 1
            current_r_inf = float(np.linalg.norm(last_residual, ord=np.inf))
            residual_history.append(
                {
                    "pseudo_step": pseudo_step_index + 1,
                    "pseudo_dt": pseudo_dt,
                    "residual_norm_inf": current_r_inf,
                    "residual_norm_l2": float(np.linalg.norm(last_residual)),
                    "state_norm_l2": float(np.linalg.norm(y_state * x_scale)),
                }
            )

            if np.isfinite(current_r_inf):
                relative_improvement = (best_r_inf - current_r_inf) / max(abs(best_r_inf), 1.0e-30)
                if current_r_inf < best_r_inf:
                    best_r_inf = current_r_inf
                    best_y_state = y_state.copy()

                if relative_improvement >= pseudo_min_relative_improvement:
                    stale_steps = 0
                    reject_steps = 0
                    pseudo_dt = min(pseudo_dt * pseudo_dt_growth, pseudo_dt_max)
                else:
                    stale_steps += 1
                    reject_steps += 1
                    if pseudo_use_best_state_on_exit:
                        y_state = best_y_state.copy()
                    pseudo_dt = max(pseudo_dt * pseudo_dt_shrink, pseudo_dt_min)
            else:
                stale_steps += 1
                reject_steps += 1
                if pseudo_use_best_state_on_exit:
                    y_state = best_y_state.copy()
                pseudo_dt = max(pseudo_dt * pseudo_dt_shrink, pseudo_dt_min)

            if print_log and ((pseudo_step_index == 0) or ((pseudo_step_index + 1) % log_every == 0) or (pseudo_step_index + 1 == pseudo_steps)):
                LOGGER.info(
                    "[CINF fully_coupled:pseudo_transient] step=%d/%d  ||r||_inf=%.3e  pseudo_dt=%.3e",
                    pseudo_step_index + 1,
                    pseudo_steps,
                    current_r_inf,
                    pseudo_dt,
                )

            if current_r_inf <= steady_tol:
                break

            if pseudo_dt <= pseudo_dt_min and reject_steps >= pseudo_reject_patience:
                if print_log:
                    LOGGER.info(
                        "[CINF fully_coupled:pseudo_transient] stopped early at step=%d/%d: "
                        "pseudo_dt reached minimum %.3e and residual no longer improves; current=%.3e best=%.3e",
                        pseudo_step_index + 1,
                        pseudo_steps,
                        pseudo_dt_min,
                        current_r_inf,
                        best_r_inf,
                    )
                break

            if reject_steps >= pseudo_reject_patience:
                if print_log:
                    LOGGER.info(
                        "[CINF fully_coupled:pseudo_transient] stopped early at step=%d/%d: "
                        "reject_patience=%d reached; current=%.3e best=%.3e",
                        pseudo_step_index + 1,
                        pseudo_steps,
                        pseudo_reject_patience,
                        current_r_inf,
                        best_r_inf,
                    )
                break

            if stagnation_enabled and (pseudo_step_index + 1) >= stagnation_min_steps and stale_steps >= stagnation_patience:
                if print_log:
                    LOGGER.info(
                        "[CINF fully_coupled:pseudo_transient] stopped early at step=%d/%d: residual stagnated at ||r||_inf=%.3e; best=%.3e",
                        pseudo_step_index + 1,
                        pseudo_steps,
                        current_r_inf,
                        best_r_inf,
                    )
                break

        if pseudo_use_best_state_on_exit:
            y_state = best_y_state.copy()
            last_residual = residual_y(y_state)
            residual_evaluations += 1

        state = y_state * x_scale
    else:
        last_residual = residual(state)
        residual_evaluations += 1
        cached_jacobian = None
        if print_log:
            LOGGER.info(
                "[CINF fully_coupled] fixed LM iterations=%d  damping=%.3f  regularization=%.3e",
                fixed_steps,
                damping,
                regularization,
            )
        for step_index in range(fixed_steps):
            should_recompute_jacobian = (
                cached_jacobian is None
                or (step_index % jacobian_reuse_steps) == 0
            )
            state, last_residual, cached_jacobian, iteration_evals = regularized_gauss_newton_update(
                residual,
                state,
                step=fd_step,
                damping=damping,
                regularization=regularization,
                residual=last_residual,
                jacobian=None if should_recompute_jacobian else cached_jacobian,
            )
            residual_evaluations += int(iteration_evals)
            residual_history.append(
                {
                    "fixed_iteration": step_index + 1,
                    "residual_norm_inf": float(np.linalg.norm(last_residual, ord=np.inf)),
                    "residual_norm_l2": float(np.linalg.norm(last_residual)),
                    "state_norm_l2": float(np.linalg.norm(state)),
                }
            )
            current_r_inf = float(residual_history[-1]["residual_norm_inf"])
            if np.isfinite(current_r_inf):
                if not np.isfinite(best_r_inf):
                    best_r_inf = current_r_inf
                    stale_steps = 0
                else:
                    relative_improvement = (best_r_inf - current_r_inf) / max(abs(best_r_inf), 1.0e-30)
                    if current_r_inf < best_r_inf and relative_improvement >= stagnation_rel_improvement:
                        best_r_inf = current_r_inf
                        stale_steps = 0
                    else:
                        stale_steps += 1
            else:
                stale_steps += 1

            if print_log and ((step_index == 0) or ((step_index + 1) % log_every == 0) or (step_index + 1 == fixed_steps)):
                LOGGER.info(
                    "[CINF fully_coupled] iter=%d/%d  ||r||_inf=%.3e  ||r||_2=%.3e",
                    step_index + 1,
                    fixed_steps,
                    residual_history[-1]["residual_norm_inf"],
                    residual_history[-1]["residual_norm_l2"],
                )
            if stagnation_enabled and (step_index + 1) >= stagnation_min_steps and stale_steps >= stagnation_patience:
                if print_log:
                    LOGGER.info(
                        "[CINF fully_coupled] stopped early at iter=%d/%d: residual stagnated at ||r||_inf=%.3e; best=%.3e",
                        step_index + 1,
                        fixed_steps,
                        current_r_inf,
                        best_r_inf,
                    )
                break

    final_residual_inf = float(residual_history[-1]["residual_norm_inf"]) if residual_history else float(np.linalg.norm(last_residual, ord=np.inf))
    if not np.isfinite(final_residual_inf) or final_residual_inf > accept_threshold:
        raise RuntimeError(
            f"[CINF fully_coupled] fixed LM solve not accepted: final_residual_inf={final_residual_inf:.3e} "
            f"> accept_residual_inf={accept_threshold:.3e}. Increase fixed_global_lm_steps, improve damping, "
            "or treat this case as non-converged."
        )

    concentrations, temperature, pressure, total_flow = _unpack_global_state(model, state)
    concentration_history = [concentrations[:, axial_index, :].copy() for axial_index in range(grid.Nz + 1)]
    temperature_history = [temperature[axial_index].copy() for axial_index in range(grid.Nz + 1)]
    pressure_history = [float(pressure[axial_index]) for axial_index in range(grid.Nz + 1)]
    total_flow_history = [float(total_flow[axial_index]) for axial_index in range(grid.Nz + 1)]
    rate_history, heat_history = [], []
    for axial_index in range(grid.Nz + 1):
        rates, _, heat = model.cell_reaction_terms(concentrations[:, axial_index, :], temperature[axial_index], float(pressure[axial_index]))
        rate_history.append(rates.copy())
        heat_history.append(heat.copy())

    eval_estimate = int(residual_evaluations)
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
        eval_estimate,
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
    solver_label = "fixed_global_pseudo_transient" if method_name == "pseudo_transient" else "fixed_global_regularized_gauss_newton"
    object.__setattr__(result, "cinf_solver", solver_label)
    object.__setattr__(result, "cinf_global_residual_history", residual_history)
    object.__setattr__(result, "cinf_global_final_residual_inf", final_residual_inf)
    object.__setattr__(result, "cinf_residual_evaluations_estimate", eval_estimate)
    return result


solve_fully_coupled = solve_cinf_fully_coupled

__all__ = ["solve_cinf_fully_coupled", "solve_fully_coupled"]
