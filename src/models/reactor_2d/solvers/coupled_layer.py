"""
Coupled-layer (implicit slab) axial solver for the 2-D methanation reactor.

Solver identity
---------------
    solver_type = "coupled_layer"

Mathematical formulation
------------------------
The domain [0, L] is partitioned into Nz uniform slabs of thickness dz = L/Nz.
Each slab k -> k+1 is treated as a SINGLE nonlinear implicit step:

Species (backward-Euler advection + implicit radial diffusion + implicit source):
    [u_{k+1} C_i^{k+1} - u_k C_i^k] / dz
        = K_r^D C_i^{k+1}  +  nu_i * r^{k+1} * (1-eps)           (S)

    K_r^D = Nr x Nr FVM matrix (zero-flux wall BC)
            K_r^D C_i  ~  (1/r) d/dr [r D_eff dC_i/dr]
            No source vector: zero-flux BC contributes nothing to b.

Energy:
    [rho_cp^{k+1} u^{k+1} T^{k+1} - rho_cp^k u^k T^k] / dz
        = K_r^T^{k+1} T^{k+1} + b_r^T^{k+1}  +  (-dH) * r^{k+1} * (1-eps)   (E)

    K_r^T = Nr x Nr FVM conduction matrix (Robin wall BC)
    b_r^T = Nr source vector carrying the wall heat-flux:
            b_r^T[last cell] += h_eff * (T_wall - T_surface) * A_wall / V_cell
            This term is absent from the species equation because species
            have zero-flux (insulating) wall boundary conditions.

Pressure (Ergun, implicit):
    [P^{k+1} - P^k] / dz  =  -f_Ergun(u^{k+1}, props^{k+1})     (P)

Total molar flow (implicit):
    [F^{k+1} - F^k] / dz  =  sum_i nu_i * <r^{k+1}>_A * A_cross  (F)

The residual R(x^{k+1}) = 0 is solved with scipy.optimize.root (hybr method).

Initial guess for Newton
------------------------
An explicit Euler (forward-Euler) predictor step is computed using the inlet
state of each slab:
    C_i^{pred} = C_i^k + dz * [K_r^D C_i^k + nu_i * r^k * (1-eps)] / u_k
    T^{pred}   = T^k   + dz * [K_r^T T^k + b_r^T^k + heat^k] / (rho_cp^k u_k)
    P^{pred}   = P^k   + dz * f_Ergun^k
    F^{pred}   = F^k   + dz * sum_i nu_i * <r^k>_A * A_cross

The predictor is floored and used as the Newton initial guess.

Residual scaling
----------------
To avoid ill-conditioning the nonlinear system is scaled so that each
equation has characteristic magnitude ~1.  The scale factors are derived
from the inlet state of the slab:
    s_species     = u_k * C_tot^k / dz    [mol/m3/s / (m/m) -> mol/m2/s/m]
    s_temperature = rho_cp_k * u_k * T_area^k / dz
    s_pressure    = P^k / dz
    s_flow        = F^k / dz

Adaptive inner substeps
-----------------------
Before each nominal slab solve the area-averaged rate ratio
    ratio = <|r|>_area_k / <|r|>_area_{k-1}
is computed.  If ratio > nonlinearity_rate_ratio_threshold the slab is
pre-split into n_sub uniform sub-slabs:
    n_sub = min(max_inner_substeps, ceil(log2(ratio)))

If Newton diverges despite the predictor, the slab is recursively bisected
up to depth 4 (8 sub-intervals at maximum).

Pseudocode
----------
    D_r = build_radial_diffusion_operator()
    C, T, P, F = initial_profiles()
    prev_rate = None

    for k in range(Nz):
        curr_rate = area_mean |r(C, T, P)|

        # proactive split if rate is exploding
        rate_ratio = curr_rate / prev_rate  (if available)
        n_sub = 1
        if rate_ratio > threshold:
            n_sub = min(max_inner, ceil(log2(rate_ratio)))
            WARN "using n_sub inner substeps"

        # optional temperature-gradient check
        if k >= 1:
            check_nonlinearity(T_hist[-1], T, prev_rate, curr_rate, dz)

        # march with n_sub uniform inner substeps
        sub_dz = dz / n_sub
        for _ in range(n_sub):
            C, T, P, F = solve_one_slab(C, T, P, F, sub_dz, depth=0)

        prev_rate = curr_rate
        store history

    where solve_one_slab(depth):
        build predictor (explicit Euler)
        x0 = floor(predictor)
        R(x) = implicit_residual(x, prev_state, sub_dz)
        sol = hybr_root(R, x0)
        if converged:
            return unpack(sol.x)
        if depth >= 4:
            raise RuntimeError
        WARN "bisecting step"
        mid = solve_one_slab(prev, 0.5*sub_dz, depth+1)
        end = solve_one_slab(mid,  0.5*sub_dz, depth+1)
        return end

Practical behavior
------------------
- Strongly coupled stiff behavior can trigger step underflow
  ("Required step size is less than spacing between numbers") for hard settings.
- Workflow policy is strict for selected smoothing mode; optional comparison
  mode may be treated best-effort in orchestration.
- The predictor quality degrades for large dz with strong nonlinearity; reduce
  Nz or lower nonlinearity_rate_ratio_threshold for more proactive splitting.
"""
from __future__ import annotations

import logging
import math
import numpy as np
from scipy.optimize import root

from ....numerics.postprocessing import area_average
from ....chemistry import RGAS
from ....physics.transport import PackedBedTransport
from ..equation.sources import total_flow_source_per_volume
from ..postprocess import build_full_chemistry_2d_result
from ._shared import (
    _build_diagnostics,
    _check_nonlinearity,
    _flatten_state,
    _local_transport_state,
    _rate_area_mean,
    _species_radial_diffusion_operator_matrix,
    _temperature_radial_conduction_operator,
    _unpack_state,
)

LOGGER = logging.getLogger(__name__)


def solve_coupled_layer(model, result_type):
    """Solve the 2-D reactor layer by layer with implicit nonlinear slab steps.

    Each axial slab is solved as a nonlinear implicit system (see module
    docstring).  Strongly nonlinear slabs are pre-split into uniform
    inner substeps; Newton-diverging slabs are reactively bisected.

    Parameters
    ----------
    model : FullChemistry2DReactorModel
    result_type : type
        Dataclass constructor for the returned result object.

    Returns
    -------
    result : result_type instance with numerical_diagnostics attached
    """
    grid = model.inputs.grid
    geometry = model.inputs.geometry
    dz = geometry.length_m / grid.Nz
    z = np.linspace(0.0, geometry.length_m, grid.Nz + 1)
    inlet_co2_fraction = float(
        model.inputs.inlet.normalized_mole_fractions().get("CO2", 0.0)
    )
    inlet_total_flow = float(model.inputs.inlet.total_molar_flow_mol_per_s)
    inlet_co2_flow = float(model.floor_value(inlet_total_flow * inlet_co2_fraction, 1.0e-30))
    print_progress = bool(getattr(grid, "coupled_layer_print_progress", True))
    log_every_layers = max(int(getattr(grid, "coupled_layer_log_every_n_layers", 8)), 1)
    accept_residual_inf = float(getattr(grid, "fully_coupled_accept_residual_inf", 1.0e-3))
    inlet_pressure_Pa = float(model.inputs.inlet.pressure_Pa)
    wall_temperature_K = float(model.inputs.heat_transfer.wall_temperature_K)
    inlet_temperature_K = float(model.inputs.inlet.temperature_K)
    # Physical sanity bounds: pressure must stay within ~50% of inlet, temperature
    # must stay above min(wall, inlet) - margin, total flow must remain positive.
    pressure_lower_Pa = 0.5 * inlet_pressure_Pa
    pressure_upper_Pa = 1.05 * inlet_pressure_Pa
    temperature_lower_K = max(0.9 * min(wall_temperature_K, inlet_temperature_K), 200.0)

    # --- radial diffusion matrix (constant throughout) ---
    D_r = _species_radial_diffusion_operator_matrix(model)

    concentrations, temperature, pressure, total_flow = model.initial_profiles()
    concentration_history = [concentrations.copy()]
    temperature_history = [temperature.copy()]
    pressure_history = [pressure]
    total_flow_history = [total_flow]
    rate_history: list[np.ndarray] = []
    heat_history: list[np.ndarray] = []

    # ------------------------------------------------------------------
    # Core slab solver: solve_one_slab
    # Implements the implicit system R(x^{k+1}) = 0 for a single slab.
    # Recursive bisection on Newton failure (depth limit = 4).
    # ------------------------------------------------------------------
    def solve_one_slab(
        prev_c: np.ndarray,
        prev_T: np.ndarray,
        prev_P: float,
        prev_F: float,
        step_dz: float,
        depth: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, float, float, int]:
        """Advance one implicit slab of thickness step_dz.

        Returns (C_out, T_out, P_out, F_out, nfev).
        Recursively bisects at depth+1 if Newton diverges (max depth 4).
        """
        # --- inlet transport state for this slab ---
        prev_u, prev_props = _local_transport_state(
            model, prev_c, prev_T, prev_P, prev_F
        )
        prev_rho_cp = float(
            model.floor_value(
                prev_props.density_kg_per_m3 * prev_props.cp_mass_J_per_kg_K,
                1e-12,
                beta=1e12,
            )
        )
        L_r_T_prev = _temperature_radial_conduction_operator(model, prev_props, prev_u)
        pred_rates, _, pred_heat = model.cell_reaction_terms(prev_c, prev_T, prev_P)

        # --- residual scaling (derived from inlet state) ---
        prev_T_mean = float(model.floor_value(area_average(prev_T, model.weights), model.inputs.grid.temperature_floor_K, beta=0.1))
        prev_C_tot = float(
            model.floor_concentration(prev_P / (RGAS * prev_T_mean))
        )
        s_species = float(model.floor_value(prev_u * prev_C_tot / step_dz, 1e-12, beta=1e12))
        s_temperature = float(
            model.floor_value(prev_rho_cp * prev_u * prev_T_mean / step_dz, 1e-12, beta=1e12)
        )
        s_pressure = float(model.floor_value(prev_P / step_dz, 1e-12, beta=1e12))
        s_flow = float(model.floor_value(prev_F / step_dz, 1e-12, beta=1e12))

        # --- explicit Euler predictor ---
        porosity = 1.0 - geometry.bed_porosity
        pred_c = np.empty_like(prev_c)
        for si, nu in enumerate(model.stoichiometric_vector):
            pred_c[si] = prev_c[si] + step_dz * (
                D_r @ prev_c[si] + nu * pred_rates * porosity
            ) / float(model.floor_value(prev_u, 1e-12, beta=1e12))
        pred_T = prev_T + step_dz * (
            L_r_T_prev.matrix @ prev_T + L_r_T_prev.source + pred_heat
        ) / float(model.floor_value(prev_rho_cp * prev_u, 1e-12, beta=1e12))
        pred_P = prev_P + step_dz * PackedBedTransport.ergun_dPdz(
            geometry, prev_props, prev_u
        )
        pred_F = prev_F + step_dz * (
            total_flow_source_per_volume(
                model.stoichiometric_vector, pred_rates,
                model.weights, geometry.bed_porosity,
            )
            * geometry.cross_section_area_m2
        )

        # --- floor and pack initial guess ---
        x0 = _flatten_state(
            model.floor_concentration(pred_c),
            model.floor_value(pred_T, model.inputs.grid.temperature_floor_K, beta=0.1),
            float(model.floor_value(pred_P, model.inputs.grid.pressure_floor_Pa, beta=1e-4)),
            float(model.floor_value(pred_F, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12)),
        )

        # --- implicit residual R(x) = 0 ---
        def residual(x: np.ndarray) -> np.ndarray:
            c, T, P, F = _unpack_state(model, x, smooth_floors=False)
            
            safe_c = model.floor_concentration(c)
            safe_T = model.floor_value(T, model.inputs.grid.temperature_floor_K, beta=0.1)
            safe_P = float(model.floor_value(P, model.inputs.grid.pressure_floor_Pa, beta=1e-4))
            safe_F = float(model.floor_value(F, model.inputs.grid.total_flow_floor_mol_per_s, beta=1e12))
            
            u, props = _local_transport_state(model, safe_c, safe_T, safe_P, safe_F)
            L_r_T = _temperature_radial_conduction_operator(model, props, u)
            rates, _, heat_release = model.cell_reaction_terms(safe_c, safe_T, safe_P)
            rho_cp = float(
                model.floor_value(
                    props.density_kg_per_m3 * props.cp_mass_J_per_kg_K,
                    1e-12,
                    beta=1e12,
                )
            )

            # (S): [u*C_i^new - u_prev*C_i^prev]/dz - L_r^D C_i^new - nu_i*r*(1-eps) = 0
            R_c = np.zeros_like(c)
            for si, nu in enumerate(model.stoichiometric_vector):
                adv = (u * c[si] - prev_u * prev_c[si]) / step_dz
                R_c[si] = (adv - D_r @ c[si] - nu * rates * porosity) / s_species

            # (E): [rho_cp^new u^new T^new - rho_cp_prev u_prev T_prev]/dz
            #       - L_r^T T^new - heat = 0
            R_T = (
                (rho_cp * u * T - prev_rho_cp * prev_u * prev_T) / step_dz
                - (L_r_T.matrix @ T + L_r_T.source)
                - heat_release
            ) / s_temperature

            # (P): [P^new - P_prev]/dz + f_Ergun^new = 0
            R_P = np.asarray(
                [(P - prev_P) / step_dz - PackedBedTransport.ergun_dPdz(geometry, props, u)],
                dtype=float,
            ) / s_pressure

            # (F): [F^new - F_prev]/dz - sum_i nu_i <r^new>_A * A_cross = 0
            R_F = np.asarray(
                [(F - prev_F) / step_dz
                 - total_flow_source_per_volume(
                     model.stoichiometric_vector, rates,
                     model.weights, geometry.bed_porosity,
                 ) * geometry.cross_section_area_m2],
                dtype=float,
            ) / s_flow
            return _flatten_state(R_c, R_T, R_P[0], R_F[0])

        sol = root(
            residual, x0,
            method="lm",
        )
        r_inf = (
            float(np.linalg.norm(sol.fun, ord=np.inf))
            if hasattr(sol, "fun") else float("nan")
        )

        residual_is_small = np.isfinite(r_inf) and r_inf <= accept_residual_inf

        # If scipy says it converged, we trust it as long as the residual is not NaN.
        # If scipy says it diverged, we might still accept it if the residual is small.
        residual_ok = (sol.success and np.isfinite(r_inf)) or residual_is_small
        if residual_ok:
            c_out, T_out, P_out, F_out = _unpack_state(model, sol.x, smooth_floors=True)
            T_min = float(np.min(T_out))
            T_max = float(np.max(T_out))
            physical = (
                np.all(np.isfinite(c_out))
                and np.all(np.isfinite(T_out))
                and np.isfinite(P_out)
                and np.isfinite(F_out)
                and pressure_lower_Pa <= float(P_out) <= pressure_upper_Pa
                and T_min >= temperature_lower_K
                and T_max <= 2500.0
                and float(F_out) > 0.0
                and np.all(c_out >= 0.0)
            )
            if physical:
                return c_out, T_out, float(P_out), float(F_out), int(getattr(sol, "nfev", 0))
            elif print_progress and depth == 0:
                LOGGER.warning(
                    "[coupled_layer] Newton converged to unphysical state at depth 0:"
                    "  P=%.3f bar  T_min=%.2f K  T_max=%.2f K  F=%.3e mol/s -- bisecting slab",
                    float(P_out) / 1.0e5, T_min, T_max, float(F_out),
                )

        # --- reactive bisection on Newton divergence ---
        if depth >= 4:
            raise RuntimeError(
                f"[coupled_layer] slab solve failed at bisection depth {depth}: "
                f"{sol.message}  residual_inf={r_inf:.3e}"
            )
        if print_progress and depth == 0:
            LOGGER.warning(
                "[coupled_layer] Newton diverged at depth 0  residual_inf=%.3e"
                "  message=%s -- bisecting slab",
                r_inf, sol.message,
            )
        mid_c, mid_T, mid_P, mid_F, nfev_a = solve_one_slab(
            prev_c, prev_T, prev_P, prev_F, 0.5 * step_dz, depth + 1
        )
        end_c, end_T, end_P, end_F, nfev_b = solve_one_slab(
            mid_c, mid_T, mid_P, mid_F, 0.5 * step_dz, depth + 1
        )
        return end_c, end_T, end_P, end_F, nfev_a + nfev_b

    # ------------------------------------------------------------------
    # Helper: march n_sub equal sub-slabs through solve_one_slab
    # ------------------------------------------------------------------
    def advance_with_inner_substeps(
        c0: np.ndarray, T0: np.ndarray, P0: float, F0: float,
        step_dz: float, n_sub: int,
    ) -> tuple[np.ndarray, np.ndarray, float, float, int]:
        """Subdivide one nominal slab into n_sub equal sub-slabs."""
        sub_dz = step_dz / n_sub
        c, T, P, F = c0, T0, P0, F0
        total_evals = 0
        for _ in range(n_sub):
            c, T, P, F, evals = solve_one_slab(c, T, float(P), float(F), sub_dz, depth=0)
            total_evals += evals
        return c, T, float(P), float(F), total_evals

    # ------------------------------------------------------------------
    # Main axial march
    # ------------------------------------------------------------------
    total_nfev = 0
    prev_rate_mean: float | None = None
    max_inner = max(1, int(grid.max_inner_substeps))

    for layer_index in range(grid.Nz):
        # --- proactive nonlinearity detection ---
        curr_rate_mean = _rate_area_mean(model, concentrations, temperature, float(pressure))
        n_sub = 1
        if prev_rate_mean is not None:
            rate_ratio = curr_rate_mean / max(prev_rate_mean, 1e-30)
            if rate_ratio > float(grid.nonlinearity_rate_ratio_threshold):
                n_sub = min(max_inner, max(2, int(math.ceil(math.log2(rate_ratio)))))
                if print_progress:
                    LOGGER.warning(
                        "[coupled_layer] layer=%d: rate ratio %.2fx > threshold %.2f"
                        " -- using %d inner substeps  (sub_dz=%.4e m)",
                        layer_index + 1, rate_ratio,
                        float(grid.nonlinearity_rate_ratio_threshold),
                        n_sub, dz / n_sub,
                    )

        # --- temperature gradient check on the two most-recent history entries ---
        if len(temperature_history) >= 2:
            _check_nonlinearity(
                model,
                temperature_history[-2],
                temperature_history[-1],
                prev_rate_mean if prev_rate_mean is not None else curr_rate_mean,
                curr_rate_mean,
                dz,
                "coupled_layer",
            )

        # --- advance the slab (with possible inner substeps) ---
        concentrations, temperature, pressure, total_flow, layer_nfev = (
            advance_with_inner_substeps(
                concentrations, temperature, float(pressure), float(total_flow), dz, n_sub
            )
        )
        prev_rate_mean = curr_rate_mean
        total_nfev += layer_nfev

        rates, _, heat_release = model.cell_reaction_terms(concentrations, temperature, pressure)
        concentration_history.append(concentrations.copy())
        temperature_history.append(temperature.copy())
        pressure_history.append(pressure)
        total_flow_history.append(total_flow)
        rate_history.append(rates.copy())
        heat_history.append(heat_release.copy())

        # --- progress logging ---
        if print_progress:
            should_log = (
                layer_index == 0
                or (layer_index + 1) % log_every_layers == 0
                or layer_index == grid.Nz - 1
            )
            if should_log:
                z_out = float(z[layer_index + 1])
                T_area = float(area_average(temperature, model.weights))
                bulk_x_co2 = float(
                    model.bulk_mole_fractions(concentrations).get("CO2", 0.0)
                )
                outlet_co2 = max(float(total_flow) * bulk_x_co2, 0.0)
                X_CO2 = max(0.0, min(1.0, 1.0 - outlet_co2 / inlet_co2_flow))
                LOGGER.info(
                    "[coupled_layer] layer=%d/%d  z=%.4f m"
                    "  T_mean=%.2f K  P=%.3f bar  X_CO2~=%.5f  nfev=%d",
                    layer_index + 1, grid.Nz, z_out,
                    T_area, float(pressure) / 1.0e5, X_CO2, int(layer_nfev),
                )

    # append final reaction state at outlet (Nz+1 face)
    final_rates, _, final_heat = model.cell_reaction_terms(concentrations, temperature, pressure)
    rate_history.append(final_rates.copy())
    heat_history.append(final_heat.copy())

    # --- diagnostics and result assembly ---
    numerical_diagnostics = _build_diagnostics(
        model, z,
        concentration_history, temperature_history,
        pressure_history, total_flow_history,
        D_r,
        rate_history, heat_history,
        total_nfev,
    )
    result = build_full_chemistry_2d_result(
        model=model, result_type=result_type, z_m=z,
        concentration_history=concentration_history,
        temperature_history=temperature_history,
        pressure_history=pressure_history,
        total_flow_history=total_flow_history,
        rate_history=rate_history,
        heat_history=heat_history,
    )
    object.__setattr__(result, "numerical_diagnostics", numerical_diagnostics)
    return result


__all__ = ["solve_coupled_layer"]
