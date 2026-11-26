"""
C-infinity coupled-layer solver.

Differences from the adaptive coupled-layer solver:
- no scipy.optimize.root accept/fail branch;
- no recursive bisection;
- no hard adaptive `ceil(log2(rate_ratio))` branch;
- each slab uses a fixed number of regularized Gauss-Newton updates;
- candidate substep counts 1..max_inner are all evaluated and smoothly mixed.
"""
from __future__ import annotations

import logging
import time
import numpy as np

from ....chemistry import RGAS
from ....numerics.postprocessing import area_average
from ....physics.transport import PackedBedTransport
from ..equation.sources import total_flow_source_per_volume
from ..postprocess import build_full_chemistry_2d_result
from ._shared import (
    _build_diagnostics,
    _flatten_state,
    _local_transport_state,
    _rate_area_mean,
    _species_radial_diffusion_operator_matrix,
    _temperature_radial_conduction_operator,
    _unpack_state,
    grid_attr,
    mix_state_tuples,
    regularized_gauss_newton_update,
)
from .smooth_primitives import safe_smooth_divide, smooth_floor, smooth_substep_desire, soft_integer_weights

LOGGER = logging.getLogger(__name__)


def _select_candidate_substeps(
    desired_substeps: float,
    candidate_substeps: np.ndarray,
    *,
    strategy: str,
    gate_steepness: float,
) -> tuple[np.ndarray, np.ndarray]:
    strategy_name = str(strategy).strip().lower()
    candidate_substeps = np.asarray(candidate_substeps, dtype=int)

    if strategy_name == "soft_bank":
        weights = soft_integer_weights(desired_substeps, candidate_substeps, steepness=gate_steepness)
        return candidate_substeps, weights

    if strategy_name == "dominant_only":
        rounded = int(np.clip(np.rint(desired_substeps), candidate_substeps[0], candidate_substeps[-1]))
        return np.asarray([rounded], dtype=int), np.asarray([1.0], dtype=float)

    if strategy_name == "top_two":
        lower = int(np.clip(np.floor(desired_substeps), candidate_substeps[0], candidate_substeps[-1]))
        upper = int(np.clip(np.ceil(desired_substeps), candidate_substeps[0], candidate_substeps[-1]))
        if lower == upper:
            return np.asarray([lower], dtype=int), np.asarray([1.0], dtype=float)
        selected = np.asarray(sorted({lower, upper}), dtype=int)
        weights = soft_integer_weights(desired_substeps, selected, steepness=gate_steepness)
        return selected, weights

    raise ValueError(
        f"Unknown cinf_coupled_layer_candidate_strategy={strategy!r}. "
        "Use 'soft_bank', 'top_two', or 'dominant_only'."
    )


def solve_cinf_coupled_layer(model, result_type):
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    dz = geometry.length_m / grid.Nz
    z = np.linspace(0.0, geometry.length_m, grid.Nz + 1)
    porosity_factor = 1.0 - geometry.bed_porosity

    species_radial_operator = _species_radial_diffusion_operator_matrix(model)
    concentrations, temperature, pressure, total_flow = model.initial_profiles()

    max_inner = max(1, int(grid_attr(grid, "max_inner_substeps", 4)))
    candidate_substeps = np.arange(1, max_inner + 1, dtype=int)
    gate_steepness = float(grid_attr(grid, "cinf_gate_steepness", 8.0))
    newton_steps = int(grid_attr(grid, "fixed_newton_steps", 8))
    damping = float(grid_attr(grid, "cinf_newton_damping", 0.65))
    regularization = float(grid_attr(grid, "cinf_lm_regularization", 1.0e-4))
    fd_step = float(grid_attr(grid, "cinf_finite_difference_step", 1.0e-6))
    jacobian_reuse_steps = max(1, int(grid_attr(grid, "cinf_jacobian_reuse_steps", 4)))
    print_progress = bool(grid_attr(grid, "coupled_layer_print_progress", True))
    log_every_layers = max(int(grid_attr(grid, "coupled_layer_log_every_n_layers", 8)), 1)
    candidate_strategy = str(grid_attr(grid, "cinf_coupled_layer_candidate_strategy", "top_two"))
    log_candidates = bool(grid_attr(grid, "cinf_coupled_layer_log_candidate_progress", False))
    fail_fast = bool(grid_attr(grid, "cinf_coupled_layer_fail_fast", False))
    accept_threshold = float(
        grid_attr(
            grid,
            "cinf_coupled_layer_accept_residual_inf",
            grid_attr(grid, "fully_coupled_accept_residual_inf", 1.0e-3),
        )
    )

    concentration_history = [concentrations.copy()]
    temperature_history = [temperature.copy()]
    pressure_history = [float(pressure)]
    total_flow_history = [float(total_flow)]
    rate_history: list[np.ndarray] = []
    heat_history: list[np.ndarray] = []
    residual_log = []
    total_residual_evals = 0

    def solve_one_slab_fixed(prev_c: np.ndarray, prev_T: np.ndarray, prev_P: float, prev_F: float, step_dz: float):
        prev_u, prev_props = _local_transport_state(model, prev_c, prev_T, prev_P, prev_F)
        prev_rho_cp = float(model.floor_value(prev_props.density_kg_per_m3 * prev_props.cp_mass_J_per_kg_K, 1e-12, beta=1e12))
        L_r_T_prev = _temperature_radial_conduction_operator(model, prev_props, prev_u)
        pred_rates, _, pred_heat = model.cell_reaction_terms(prev_c, prev_T, prev_P)

        prev_T_mean = float(model.floor_value(area_average(prev_T, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1))
        prev_C_tot = float(model.floor_concentration(safe_smooth_divide(prev_P, RGAS * prev_T_mean, floor=1e-30)))
        s_species = float(model.floor_value(safe_smooth_divide(prev_u * prev_C_tot, step_dz, floor=1e-30), 1e-12, beta=1e12))
        s_temperature = float(model.floor_value(safe_smooth_divide(prev_rho_cp * prev_u * prev_T_mean, step_dz, floor=1e-30), 1e-12, beta=1e12))
        s_pressure = float(model.floor_value(safe_smooth_divide(prev_P, step_dz, floor=1e-30), 1e-12, beta=1e12))
        s_flow = float(model.floor_value(safe_smooth_divide(prev_F, step_dz, floor=1e-30), 1e-12, beta=1e12))

        pred_c = np.empty_like(prev_c)
        for species_index, nu in enumerate(model.stoichiometric_vector):
            pred_c[species_index] = prev_c[species_index] + step_dz * safe_smooth_divide(
                species_radial_operator @ prev_c[species_index] + nu * pred_rates * porosity_factor,
                prev_u,
                floor=1e-30,
            )
        pred_T = prev_T + step_dz * safe_smooth_divide(
            L_r_T_prev.matrix @ prev_T + L_r_T_prev.source + pred_heat,
            prev_rho_cp * prev_u,
            floor=1e-30,
        )
        pred_P = prev_P + step_dz * PackedBedTransport.ergun_dPdz(geometry, prev_props, prev_u)
        pred_F = prev_F + step_dz * (
            total_flow_source_per_volume(model.stoichiometric_vector, pred_rates, model.weights, geometry.bed_porosity)
            * geometry.cross_section_area_m2
        )

        state = _flatten_state(
            model.floor_concentration(pred_c),
            model.floor_value(pred_T, model.inputs.grid.temperature_floor_K, beta=0.1),
            float(model.floor_value(pred_P, model.inputs.grid.pressure_floor_Pa, beta=1e-4)),
            float(model.floor_value(pred_F, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12)),
        )

        def residual(x_vec: np.ndarray) -> np.ndarray:
            c, T, P, F = _unpack_state(model, x_vec, smooth_floors=True)
            u, props = _local_transport_state(model, c, T, P, F)
            L_r_T = _temperature_radial_conduction_operator(model, props, u)
            rates, _, heat_release = model.cell_reaction_terms(c, T, P)
            rho_cp = float(model.floor_value(props.density_kg_per_m3 * props.cp_mass_J_per_kg_K, 1e-12, beta=1e12))

            R_c = np.zeros_like(c)
            for species_index, nu in enumerate(model.stoichiometric_vector):
                adv = safe_smooth_divide(u * c[species_index] - prev_u * prev_c[species_index], step_dz, floor=1e-30)
                R_c[species_index] = safe_smooth_divide(
                    adv - species_radial_operator @ c[species_index] - nu * rates * porosity_factor,
                    s_species,
                    floor=1e-30,
                )

            R_T = safe_smooth_divide(
                safe_smooth_divide(rho_cp * u * T - prev_rho_cp * prev_u * prev_T, step_dz, floor=1e-30)
                - (L_r_T.matrix @ T + L_r_T.source)
                - heat_release,
                s_temperature,
                floor=1e-30,
            )
            R_P = np.asarray([
                safe_smooth_divide(P - prev_P, step_dz, floor=1e-30)
                - PackedBedTransport.ergun_dPdz(geometry, props, u)
            ], dtype=float) / s_pressure
            R_F = np.asarray([
                safe_smooth_divide(F - prev_F, step_dz, floor=1e-30)
                - total_flow_source_per_volume(model.stoichiometric_vector, rates, model.weights, geometry.bed_porosity)
                * geometry.cross_section_area_m2
            ], dtype=float) / s_flow
            return _flatten_state(R_c, R_T, R_P[0], R_F[0])

        last_residual = residual(state)
        local_residual_evals = 1
        cached_jacobian = None
        for _fixed_iteration in range(newton_steps):
            should_recompute_jacobian = (
                cached_jacobian is None
                or (_fixed_iteration % jacobian_reuse_steps) == 0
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
            local_residual_evals += int(iteration_evals)
        c_out, T_out, P_out, F_out = _unpack_state(model, state, smooth_floors=True)
        return c_out, T_out, float(P_out), float(F_out), last_residual, local_residual_evals

    def advance_candidate(c0: np.ndarray, T0: np.ndarray, P0: float, F0: float, n_sub: int):
        sub_dz = dz / int(n_sub)
        c, T, P, F = c0, T0, float(P0), float(F0)
        last_residual = np.zeros(_flatten_state(c, T, P, F).shape, dtype=float)
        residual_evaluations = 0
        for _substep in range(int(n_sub)):
            c, T, P, F, last_residual, substep_evals = solve_one_slab_fixed(c, T, P, F, sub_dz)
            residual_evaluations += int(substep_evals)
        return c, T, P, F, last_residual, residual_evaluations

    prev_rate_mean = _rate_area_mean(model, concentrations, temperature, float(pressure))
    co2_index = model.species_order.index("CO2")
    inlet_co2 = max(float(np.mean(concentrations[co2_index])), 1.0e-30)
    if print_progress:
        LOGGER.info(
            "[cinf-coupled-layer] Nz=%d  Nr=%d  fixed_newton_steps=%d  jacobian_reuse_steps=%d  candidate_strategy=%s  candidate_substeps=%s",
            grid.Nz,
            grid.Nr,
            newton_steps,
            jacobian_reuse_steps,
            candidate_strategy,
            candidate_substeps.tolist(),
        )
    for layer_index in range(grid.Nz):
        curr_rate_mean = _rate_area_mean(model, concentrations, temperature, float(pressure))
        rate_ratio = float(safe_smooth_divide(curr_rate_mean, smooth_floor(prev_rate_mean, 1.0e-30), floor=1e-30))
        desired_substeps = smooth_substep_desire(
            rate_ratio,
            float(grid_attr(grid, "nonlinearity_rate_ratio_threshold", 3.0)),
            max_inner,
            beta=gate_steepness,
        )
        active_candidate_substeps, weights = _select_candidate_substeps(
            desired_substeps,
            candidate_substeps,
            strategy=candidate_strategy,
            gate_steepness=gate_steepness,
        )

        candidate_states: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        candidate_residuals: list[float] = []
        candidate_eval_counts: list[int] = []
        for n_sub in active_candidate_substeps:
            start_time = time.perf_counter()
            c_n, T_n, P_n, F_n, residual_n, candidate_evals = advance_candidate(
                concentrations,
                temperature,
                float(pressure),
                float(total_flow),
                int(n_sub),
            )
            elapsed_seconds = time.perf_counter() - start_time
            candidate_r_inf = float(np.linalg.norm(residual_n, ord=np.inf))
            if print_progress and log_candidates:
                LOGGER.info(
                    "[cinf-coupled-layer] layer=%d/%d candidate n_sub=%d done in %.1f s residual_inf=%.3e residual_evals=%d",
                    layer_index + 1,
                    grid.Nz,
                    int(n_sub),
                    elapsed_seconds,
                    candidate_r_inf,
                    int(candidate_evals),
                )
            candidate_states.append((c_n, T_n, P_n, F_n))
            candidate_residuals.append(candidate_r_inf)
            candidate_eval_counts.append(int(candidate_evals))

        concentrations, temperature, pressure, total_flow = mix_state_tuples(candidate_states, weights)
        prev_rate_mean = curr_rate_mean

        rates, _, heat_release = model.cell_reaction_terms(concentrations, temperature, pressure)
        concentration_history.append(concentrations.copy())
        temperature_history.append(temperature.copy())
        pressure_history.append(float(pressure))
        total_flow_history.append(float(total_flow))
        rate_history.append(rates.copy())
        heat_history.append(heat_release.copy())
        total_residual_evals += int(np.sum(candidate_eval_counts))
        weighted_residual = float(np.sum(weights * np.asarray(candidate_residuals)))
        residual_log.append(
            {
                "layer": layer_index + 1,
                "rate_ratio": rate_ratio,
                "desired_substeps": desired_substeps,
                "candidate_strategy": candidate_strategy,
                "active_candidate_substeps": active_candidate_substeps.tolist(),
                "candidate_residuals_inf": [float(value) for value in candidate_residuals],
                "candidate_residual_evaluations": [int(value) for value in candidate_eval_counts],
                "weighted_residual_inf": weighted_residual,
            }
        )
        if fail_fast and weighted_residual > accept_threshold:
            raise RuntimeError(
                f"[cinf-coupled-layer] failing early at layer={layer_index + 1}: "
                f"weighted_residual_inf={weighted_residual:.3e} "
                f"> accept_residual_inf={accept_threshold:.3e}"
            )
        if print_progress and ((layer_index == 0) or ((layer_index + 1) % log_every_layers == 0) or (layer_index + 1 == grid.Nz)):
            conversion_log = 1.0 - float(np.mean(concentrations[co2_index])) / inlet_co2
            LOGGER.info(
                "[cinf-coupled-layer] layer=%d/%d  z=%.4f m  T_area=%.2f K  P=%.3f bar  X_CO2~=%.5f  residual_inf=%.3e",
                layer_index + 1,
                grid.Nz,
                float(z[layer_index + 1]),
                float(np.average(temperature, weights=model.weights)),
                float(pressure) / 1.0e5,
                conversion_log,
                float(residual_log[-1]["weighted_residual_inf"]),
            )

    final_rates, _, final_heat = model.cell_reaction_terms(concentrations, temperature, pressure)
    rate_history.append(final_rates.copy())
    heat_history.append(final_heat.copy())

    final_residual_inf = float(max((row["weighted_residual_inf"] for row in residual_log), default=0.0))
    if not np.isfinite(final_residual_inf) or final_residual_inf > accept_threshold:
        raise RuntimeError(
            f"[CINF coupled_layer] fixed Newton solve not accepted: max_layer_residual_inf={final_residual_inf:.3e} "
            f"> accept_residual_inf={accept_threshold:.3e}. Increase fixed_newton_steps, improve damping, "
            "or treat this case as non-converged."
        )
    if print_progress:
        LOGGER.info(
            "[cinf-coupled-layer] accepted  max_layer_residual_inf=%.3e  accept_residual_inf=%.3e",
            final_residual_inf,
            accept_threshold,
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
        total_residual_evals,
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
    object.__setattr__(result, "cinf_solver", "fixed_newton_coupled_layer_soft_substeps")
    object.__setattr__(result, "cinf_substep_candidates", candidate_substeps.tolist())
    object.__setattr__(result, "cinf_active_candidate_strategy", candidate_strategy)
    object.__setattr__(result, "cinf_residual_log", residual_log)
    object.__setattr__(result, "cinf_coupled_layer_final_residual_inf", final_residual_inf)
    object.__setattr__(result, "cinf_residual_evaluations_estimate", total_residual_evals)
    return result


solve_coupled_layer = solve_cinf_coupled_layer

__all__ = ["solve_cinf_coupled_layer", "solve_coupled_layer"]
