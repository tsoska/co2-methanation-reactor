"""
Live progress reporter for the Method-of-Lines solver.

Prints a formatted table to the logger as the axial integration advances.
Each row captures a snapshot at one axial position and reports:

    Column       Description
    ------------ ---------------------------------------------------------
    z [m]        Current axial position
    z [%]        Fraction of reactor length covered
    rhs_evals    Cumulative RHS function evaluations
    |dY|_max     Max-abs of dY_i/dz over all species & radial cells
                 (proxy for how steeply the composition is changing)
    sum(Y)-1     Mean |sum_i Y_i(r) - 1| over radial cells
                 (mass conservation residual; should stay ~1e-14)
    T_mean [K]   Area-weighted mean temperature
    T_max [K]    Maximum temperature in the radial profile
    X_CO2        CO2 conversion based on molar flows

Usage
-----
    reporter = MolProgressReporter(length_m, inlet_co2_flow, model, LOGGER)
    reporter.print_header()
    ...  # inside rhs():
    reporter.add_row(z, rhs_evals, state, derivative)
    ...
    reporter.print_footer(final_state, total_rhs_evals)

The reporter is reusable for any solver that works with MolState objects
(e.g. cinf_method_of_lines, mass-fraction variants, etc.).
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from ._state import MolState

# ---------------------------------------------------------------------------
# Table layout
# ---------------------------------------------------------------------------
_COLS = [
    ("z [m]",     8,  "8.4f"),
    ("z [%]",     6,  "6.1f"),
    ("rhs",       8,  "8d"),
    ("|dY|_max", 10,  "10.3e"),
    ("sum(Y)-1", 10,  "10.3e"),
    ("T_mean[K]", 10, "10.2f"),
    ("T_max[K]",  10, "10.2f"),
    ("X_CO2",     10, "10.5f"),
]

_HDR = "  " + "  ".join(f"{name:>{width}s}" for name, width, _ in _COLS)
_FMT = "  " + "  ".join(f"{{:{fmt}}}" for _, _, fmt in _COLS)
_SEP = "  " + "-" * (len(_HDR) - 2)


# ---------------------------------------------------------------------------
# Row dataclass
# ---------------------------------------------------------------------------
@dataclass
class MolProgressRow:
    """One snapshot row of MOL integration diagnostics."""

    z_m: float
    z_pct: float
    rhs_evals: int
    dY_max: float         # max |dY_i/dz|  (residual proxy)
    mass_residual: float  # mean |sum(Y_i) - 1|  over radial cells
    T_mean_K: float
    T_max_K: float
    X_CO2: float
    wall_time_s: float


# ---------------------------------------------------------------------------
# Reporter
# ---------------------------------------------------------------------------
class MolProgressReporter:
    """Reusable live-table reporter for a MOL axial integration.

    Parameters
    ----------
    length_m       : total reactor length [m]
    inlet_co2_flow : inlet CO2 molar flow [mol/s]  (used for X_CO2)
    model          : reactor model  (needs .weights, .bulk_mole_fractions)
    logger         : logging.Logger to write to
    enabled        : set False to suppress all output (no-ops)
    """

    def __init__(
        self,
        length_m: float,
        inlet_co2_flow: float,
        model,
        logger: logging.Logger,
        enabled: bool = True,
    ) -> None:
        self.length_m       = length_m
        self.inlet_co2_flow = max(inlet_co2_flow, 1.0e-30)
        self.model          = model
        self.logger         = logger
        self.enabled        = enabled
        self.rows: list[MolProgressRow] = []
        self._t0: float = time.monotonic()

    # ------------------------------------------------------------------
    def print_header(self) -> None:
        """Print the table header (separator + column names + separator)."""
        if not self.enabled:
            return
        self._t0 = time.monotonic()
        self.logger.info("[MOL] %s", _SEP)
        self.logger.info("[MOL] %s", _HDR)
        self.logger.info("[MOL] %s", _SEP)

    # ------------------------------------------------------------------
    def add_row(
        self,
        z: float,
        rhs_evals: int,
        state: MolState,
        derivative: np.ndarray | None = None,
    ) -> MolProgressRow:
        """Compute diagnostics, append a row to self.rows, and log it.

        Parameters
        ----------
        z          : current axial position [m]
        rhs_evals  : cumulative RHS evaluations at this point
        state      : MolState (Y_i, C_i, T, P, F)
        derivative : the full derivative vector d(state)/dz at this z
                     (used to compute |dY|_max residual; pass None to skip)

        Returns
        -------
        The MolProgressRow that was appended.
        """
        Y_i = state.Y_i   # (Ns, Nr)
        T   = state.T     # (Nr,)
        C_i = state.C_i
        F   = state.F

        # --- Diagnostics ---
        T_mean        = float(np.sum(T * self.model.weights))
        T_max         = float(np.max(T))
        mass_residual = float(np.mean(np.abs(np.sum(Y_i, axis=0) - 1.0)))

        bulk_x  = self.model.bulk_mole_fractions(C_i)
        co2_now = max(F * float(bulk_x.get("CO2", 0.0)), 0.0)
        X_CO2   = (self.inlet_co2_flow - co2_now) / self.inlet_co2_flow

        # dY residual: max absolute value of dY_i/dz entries in derivative
        if derivative is not None:
            Ns_Nr = Y_i.size
            dY_max = float(np.max(np.abs(derivative[:Ns_Nr])))
        else:
            dY_max = float("nan")

        z_pct       = 100.0 * z / max(self.length_m, 1.0e-30)
        wall_time_s = time.monotonic() - self._t0

        row = MolProgressRow(
            z_m=z, z_pct=z_pct, rhs_evals=rhs_evals,
            dY_max=dY_max, mass_residual=mass_residual,
            T_mean_K=T_mean, T_max_K=T_max,
            X_CO2=X_CO2, wall_time_s=wall_time_s,
        )
        self.rows.append(row)

        if self.enabled:
            self.logger.info(
                "[MOL] %s",
                _FMT.format(
                    row.z_m, row.z_pct, row.rhs_evals,
                    row.dY_max, row.mass_residual,
                    row.T_mean_K, row.T_max_K, row.X_CO2,
                ),
            )
        return row

    # ------------------------------------------------------------------
    def print_footer(self, final_state: MolState, rhs_evals: int) -> None:
        """Add the final row at z=L and print a summary footer."""
        self.add_row(self.length_m, rhs_evals, final_state)
        if not self.enabled:
            return
        elapsed = time.monotonic() - self._t0
        last    = self.rows[-1]
        self.logger.info("[MOL] %s", _SEP)
        self.logger.info(
            "[MOL]  Done: %d rhs evals in %.1f s  |"
            "  final X_CO2=%.5f  T_max=%.1f K",
            rhs_evals, elapsed, last.X_CO2, last.T_max_K,
        )
        self.logger.info("[MOL] %s", _SEP)


__all__ = ["MolProgressReporter", "MolProgressRow"]
