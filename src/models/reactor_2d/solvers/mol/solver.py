"""
Method-of-Lines solver — minimal orchestrator.

Wires together:
    _state.py     -- Y_i state packing / unpacking
    _rhs.py       -- RHS closure factory
    _integrate.py -- adaptive BDF (run_ivp) or fixed RK4 (run_rk4)
    _reporter.py  -- live progress table

All physics and numerics live in the sub-modules above.
"""
from __future__ import annotations

import logging

import numpy as np

from ...postprocess import build_full_chemistry_2d_result
from .._shared import (
    _build_diagnostics,
    _check_nonlinearity,
    _species_radial_diffusion_operator_matrix,
)
from ._conservation import check_conservation
from ._integrate import run_ivp, run_rk4
from ._reporter import MolProgressReporter
from ._rhs import build_rhs
from ._state import pack_initial_state, unpack_state

LOGGER = logging.getLogger(__name__)

_RK4_FIXED_MODES = {"rk4", "rk4_fixed", "fixed_rk4"}
_IVP_MODES = {"ivp"}


def solve_method_of_lines(model, result_type):
    """Solve the 2-D methanation reactor with the Method of Lines (MOL).

    Species are integrated as mass fractions Y_i so the advection-expansion
    term d(v_z)/dz vanishes (mass flux G = rho_g * v_z is conserved).
    Temperature and pressure use standard convection-diffusion-source form.
    The axial direction is treated as an IVP solved by BDF (default) or RK4.

    Parameters
    ----------
    model       : FullChemistry2DReactorModel
    result_type : dataclass constructor for the returned result

    Returns
    -------
    result_type instance with .numerical_diagnostics attached
    """
    grid     = model.inputs.grid
    geometry = model.inputs.geometry
    z        = np.linspace(0.0, geometry.length_m, grid.Nz + 1)

    # --- Integration mode ---
    integration_mode = str(getattr(grid, "mol_integration_mode", "ivp")).strip().lower()
    if integration_mode not in (_RK4_FIXED_MODES | _IVP_MODES):
        raise ValueError(
            f"Unknown integration mode '{integration_mode}'. "
            f"Expected one of: {sorted(_RK4_FIXED_MODES | _IVP_MODES)}"
        )
    rk_microsteps = max(int(getattr(grid, "fixed_rk_substeps_per_layer", 16)), 1)

    Ns  = len(model.species_order)
    Nr  = grid.Nr

    # Molar masses M_i [kg/mol]
    M_i = np.array([
        model.catalog.species[name].molecular_weight_kg_per_mol
        for name in model.species_order
    ])

    # Radial diffusion operator (constant; built once)
    D_r = _species_radial_diffusion_operator_matrix(model)

    # Initial state: C_i -> Y_i -> flat vector
    init_C, init_T, init_P, init_F = model.initial_profiles()
    initial_state = pack_initial_state(
        init_C, init_T, float(init_P), float(init_F), M_i
    )

    # Reporter setup
    inlet_co2_fraction = float(
        model.inputs.inlet.normalized_mole_fractions().get("CO2", 0.0)
    )
    inlet_co2_flow = max(float(init_F) * inlet_co2_fraction, 1.0e-30)

    log_every   = max(int(getattr(grid, "method_of_lines_log_every_n_eval_points", 8)), 1)
    log_indices = list(range(0, len(z), log_every))
    if log_indices[-1] != len(z) - 1:
        log_indices.append(len(z) - 1)

    reporter = MolProgressReporter(
        length_m       = geometry.length_m,
        inlet_co2_flow = inlet_co2_flow,
        model          = model,
        logger         = LOGGER,
        enabled        = bool(getattr(grid, "method_of_lines_print_progress", True)),
    )
    reporter.print_header()

    # Build RHS closure
    rhs, counters = build_rhs(
        model, geometry, grid, D_r, M_i, z, reporter, log_indices
    )

    # Integrate
    if integration_mode in _RK4_FIXED_MODES:
        solution = run_rk4(rhs, z, initial_state, grid, geometry, rk_microsteps, counters)
    else:
        solution = run_ivp(rhs, z, initial_state, grid, geometry, counters)

    # Final reporter row
    final_state = unpack_state(solution.y[:, -1], Ns, Nr, M_i, model, grid)
    reporter.print_footer(final_state, counters["rhs_evals"])

    # --- Unpack full solution history (Y_i -> C_i per column) ---
    concentration_history, temperature_history = [], []
    pressure_history, total_flow_history       = [], []
    rate_history, heat_history                 = [], []

    for col in range(solution.y.shape[1]):
        s = unpack_state(solution.y[:, col], Ns, Nr, M_i, model, grid)
        concentration_history.append(s.C_i.copy())
        temperature_history.append(s.T.copy())
        pressure_history.append(s.P)
        total_flow_history.append(s.F)
        rates, _, heat_release = model.cell_reaction_terms(s.C_i, s.T, s.P)
        rate_history.append(rates.copy())
        heat_history.append(heat_release.copy())

    # --- Post-solve conservation check (mass & energy balance) ---
    check_conservation(
        model, z,
        concentration_history, temperature_history,
        pressure_history, total_flow_history,
        logger=LOGGER,
    )

    # Post-solve nonlinearity scan (informational warnings)
    for k in range(1, len(concentration_history)):
        prev_rate = float(np.sum(np.abs(rate_history[k - 1]) * model.weights))
        curr_rate = float(np.sum(np.abs(rate_history[k])     * model.weights))
        step_dz   = float(z[k] - z[k - 1]) if k < len(z) else geometry.length_m / grid.Nz
        _check_nonlinearity(
            model,
            temperature_history[k - 1], temperature_history[k],
            prev_rate, curr_rate, step_dz, "MOL post-scan",
        )

    # Diagnostics + result assembly
    numerical_diagnostics = _build_diagnostics(
        model, z,
        concentration_history, temperature_history,
        pressure_history, total_flow_history,
        D_r, rate_history, heat_history,
        int(solution.nfev),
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


__all__ = ["solve_method_of_lines"]
