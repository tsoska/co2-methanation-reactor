"""
Integration runners for the Method-of-Lines solver.

Two backends are provided:

    run_ivp   -- adaptive, implicit BDF via scipy.integrate.solve_ivp
    run_rk4   -- fixed-step explicit RK4 (debugging / simple problems)

Why BDF guarantees no CFL blow-up
----------------------------------
BDF (Backward Differentiation Formula) is an *implicit* method. At each
step it solves a nonlinear system for the new state, so the step-size is
bounded by accuracy (rtol/atol) rather than by an explicit stability limit.
The solver therefore automatically takes large steps through the smooth
approach region and small steps through the hot-spot, without the user
setting a CFL-safe h manually.

The optional ``max_step`` parameter caps the largest allowed step to prevent
the solver from skipping over a narrow hot-spot entirely.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

LOGGER = logging.getLogger(__name__)


def run_ivp(
    rhs: Callable,
    z_eval: np.ndarray,
    initial_state: np.ndarray,
    grid,
    geometry,
    counters: dict,
) -> SimpleNamespace:
    """Adaptive integration via ``scipy.integrate.solve_ivp`` (BDF default).

    Parameters
    ----------
    rhs           : RHS callable  (z: float, state: ndarray) -> d(state)/dz
    z_eval        : axial output grid  [m]
    initial_state : flat IVP state at z = 0
    grid          : numerics grid config
    geometry      : reactor geometry config
    counters      : mutable dict {'rhs_evals', 'next_log_pointer'};
                    reset to zero on stiffness retry

    Returns
    -------
    SimpleNamespace with .success, .y (shape [Nstate, Nz+1]), .nfev
    """
    base_max_step = grid.axial_solver_max_step_m
    if base_max_step is None:
        base_max_step = geometry.length_m / grid.Nz

    max_retries   = int(grid.max_inner_substeps) if bool(grid.mol_retry_on_stiffness) else 0
    retry_attempt = 0
    current_max_step = base_max_step

    while True:
        solution = solve_ivp(
            rhs,
            (0.0, geometry.length_m),
            initial_state,
            method=grid.axial_solver_method,
            t_eval=z_eval,
            rtol=grid.axial_solver_rtol,
            atol=grid.axial_solver_atol,
            max_step=current_max_step,
        )
        if solution.success:
            return solution

        msg = solution.message or ""
        if bool(grid.mol_retry_on_stiffness) and retry_attempt < max_retries:
            retry_attempt += 1
            current_max_step *= 0.5
            counters["next_log_pointer"] = 0
            counters["rhs_evals"]        = 0
            LOGGER.warning(
                "[MOL] stiffness / step-underflow (attempt %d/%d): %s"
                " -- retrying with max_step=%.3e m",
                retry_attempt, max_retries, msg, current_max_step,
            )
        else:
            raise RuntimeError(
                f"[MOL] axial solver failed after {retry_attempt} retry(ies): {msg}"
            )


def run_rk4(
    rhs: Callable,
    z_eval: np.ndarray,
    initial_state: np.ndarray,
    grid,
    geometry,
    rk_microsteps: int,
    counters: dict,
) -> SimpleNamespace:
    """Fixed-step classical RK4 integration.

    Advances the state from z=0 to z=L in ``grid.Nz`` layers, each
    subdivided into ``rk_microsteps`` micro-steps.

    Parameters are the same as ``run_ivp``; ``rk_microsteps`` is the number
    of RK4 sub-steps per axial layer (default 16).
    """
    h         = (geometry.length_m / grid.Nz) / rk_microsteps
    current_z = 0.0
    state     = initial_state.copy()
    columns   = [state.copy()]

    for _layer in range(grid.Nz):
        for _micro in range(rk_microsteps):
            k1 = rhs(current_z,               state)
            k2 = rhs(current_z + 0.5 * h,     state + 0.5 * h * k1)
            k3 = rhs(current_z + 0.5 * h,     state + 0.5 * h * k2)
            k4 = rhs(current_z + h,            state + h * k3)
            state     = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            current_z += h
        columns.append(state.copy())

    return SimpleNamespace(
        success=True,
        message=f"fixed RK4 completed (microsteps={rk_microsteps})",
        y=np.stack(columns, axis=1),
        nfev=int(counters["rhs_evals"]),
    )


__all__ = ["run_ivp", "run_rk4"]
