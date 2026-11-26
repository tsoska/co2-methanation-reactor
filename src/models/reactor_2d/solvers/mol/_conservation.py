"""
Post-solve conservation checks for the Method-of-Lines solver.

After the full solution is obtained, we verify two global balances:

  1. Mass balance
     -------------
     Steady state → mass flow in  =  mass flow out.
     Any deviation indicates numerical mass creation/destruction.

     m_dot [kg/s] = v_z [m/s] * A_cross [m2] * sum_i( C_i [mol/m3] * M_i [kg/mol] )
                                                (area-averaged)

     Relative error:
         mass_err = (m_dot_out - m_dot_in) / m_dot_in   [−]

  2. Energy balance
     ---------------
     Steady state →  H_out  =  H_in  +  Q_wall
     where Q_wall is the heat added from the wall (negative if reactor is cooled).

     Enthalpy flow [W] at a cross section:
         H(z) = v_z * A_cross * sum_i [ C_i * h_i(T) ]_area-avg
     where  h_i(T) = R*T * (H_nasa/RT)  =  RGAS * T * nasa.h_RT(T)  [J/mol]

     Wall heat input integrated along the reactor [W]:
         Q_wall = integral_0^L  h_w_eff * (T_wall − T_out_r) * pi * D * dz
     (positive when wall is hotter than gas, i.e. heating)

     Relative error:
         energy_err = (H_out − H_in − Q_wall) / |H_in|   [−]

Both errors are logged as a small summary table after the run completes.
A warning is emitted if |error| > tolerance.
"""
from __future__ import annotations

import logging

import numpy as np

from .....chemistry import RGAS
from ....reactor_2d.solvers._shared import _local_transport_state
from .....physics.transport import PackedBedTransport

LOGGER = logging.getLogger(__name__)

# Absolute tolerance: errors below these are considered acceptable
_MASS_TOL   = 1.0e-4   # 0.01 % relative mass error
_ENERGY_TOL = 5.0e-3   # 0.5 % relative energy error


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _area_average(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted area average of a radial profile (Nr,)."""
    return float(np.sum(values * weights))


def _mass_flow_kg_per_s(model, C_i, T, P, F, geometry) -> float:
    """Total mass flow at one axial cross-section [kg/s].

    m_dot = v_z * A_cross * sum_i( <C_i>_area * M_i )
    """
    v_z, _ = _local_transport_state(model, C_i, T, P, F)
    total_mass_conc = 0.0  # kg/m3 area-averaged
    for i, name in enumerate(model.species_order):
        M_i = model.catalog.species[name].molecular_weight_kg_per_mol
        total_mass_conc += M_i * _area_average(C_i[i], model.weights)
    return v_z * geometry.cross_section_area_m2 * total_mass_conc


def _enthalpy_flow_W(model, C_i, T, P, F, geometry) -> float:
    """Total enthalpy flow at one axial cross-section [W].

    H_dot = v_z * A_cross * sum_i( <C_i * h_i(T)>_area )
    where h_i(T) = R * T * nasa.h_RT(T)  [J/mol]
    """
    v_z, _ = _local_transport_state(model, C_i, T, P, F)
    H_dot = 0.0
    for i, name in enumerate(model.species_order):
        nasa  = model.catalog.species[name].nasa
        h_i   = RGAS * T * nasa.h_RT(T)          # (Nr,)  [J/mol]
        flux_i = C_i[i] * h_i                     # (Nr,)  [mol/m3 * J/mol = J/m3]
        H_dot += _area_average(flux_i, model.weights)
    return v_z * geometry.cross_section_area_m2 * H_dot


def _wall_heat_input_W(model, z, concentration_history, temperature_history,
                        pressure_history, total_flow_history) -> float:
    """Integrate wall → gas heat transfer over the full reactor length [W].

    Q_wall = integral_0^L  h_w_eff * (T_wall − T_wall_cell) * pi * D  dz

    Positive when the wall is hotter than the gas (heating); negative for
    a cooled reactor (typical methanation case: wall < gas near hot-spot).
    """
    geometry   = model.inputs.geometry
    heat_xfer  = model.inputs.heat_transfer
    T_wall     = float(heat_xfer.wall_temperature_K)
    D          = geometry.diameter_m
    Q_wall     = 0.0

    for zi in range(1, len(z)):
        dz  = float(z[zi] - z[zi - 1])
        C_i = concentration_history[zi]
        T   = temperature_history[zi]
        P   = pressure_history[zi]
        F   = total_flow_history[zi]

        v_z, props = _local_transport_state(model, C_i, T, P, F)

        wall_h = PackedBedTransport.wall_to_bed_heat_transfer(
            geometry, model.inputs.catalyst, props, v_z,
            area_factor=heat_xfer.area_factor,
        )
        h_w_eff   = 0.5 * (wall_h + float(heat_xfer.wall_heat_transfer_W_per_m2_K))
        T_wall_cell = float(T[-1])                      # outermost radial cell
        Q_wall += h_w_eff * (T_wall - T_wall_cell) * np.pi * D * dz

    return Q_wall


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def check_conservation(
    model,
    z: np.ndarray,
    concentration_history: list,
    temperature_history: list,
    pressure_history: list,
    total_flow_history: list,
    logger: logging.Logger | None = None,
) -> dict[str, float]:
    """Compute and log mass- and energy-balance errors after a MOL solve.

    Parameters
    ----------
    model                : FullChemistry2DReactorModel
    z                    : (Nz+1,) axial grid [m]
    concentration_history: list of (Ns, Nr) arrays, one per z-node
    temperature_history  : list of (Nr,) arrays
    pressure_history     : list of floats [Pa]
    total_flow_history   : list of floats [mol/s]
    logger               : if None, uses this module's LOGGER

    Returns
    -------
    dict with keys:
        mass_in_kg_per_s, mass_out_kg_per_s, mass_err,
        H_in_W, H_out_W, Q_wall_W, energy_err
    """
    log = logger or LOGGER
    geometry = model.inputs.geometry

    # ---- Mass balance ----
    m_in  = _mass_flow_kg_per_s(
        model,
        concentration_history[0], temperature_history[0],
        pressure_history[0],      total_flow_history[0],
        geometry,
    )
    m_out = _mass_flow_kg_per_s(
        model,
        concentration_history[-1], temperature_history[-1],
        pressure_history[-1],       total_flow_history[-1],
        geometry,
    )
    mass_err = (m_out - m_in) / max(abs(m_in), 1.0e-30)

    # ---- Energy balance ----
    H_in  = _enthalpy_flow_W(
        model,
        concentration_history[0], temperature_history[0],
        pressure_history[0],      total_flow_history[0],
        geometry,
    )
    H_out = _enthalpy_flow_W(
        model,
        concentration_history[-1], temperature_history[-1],
        pressure_history[-1],       total_flow_history[-1],
        geometry,
    )
    Q_wall     = _wall_heat_input_W(
        model, z, concentration_history,
        temperature_history, pressure_history, total_flow_history,
    )
    energy_err = (H_out - H_in - Q_wall) / max(abs(H_in), 1.0e-30)

    # ---- Report ----
    _log_conservation_table(
        log, m_in, m_out, mass_err, H_in, H_out, Q_wall, energy_err
    )

    return {
        "mass_in_kg_per_s":  m_in,
        "mass_out_kg_per_s": m_out,
        "mass_err":          mass_err,
        "H_in_W":            H_in,
        "H_out_W":           H_out,
        "Q_wall_W":          Q_wall,
        "energy_err":        energy_err,
    }


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def _log_conservation_table(
    log: logging.Logger,
    m_in: float, m_out: float, mass_err: float,
    H_in: float, H_out: float, Q_wall: float, energy_err: float,
) -> None:
    """Print a two-row conservation summary table."""
    sep  = "  " + "-" * 74
    hdr  = (
        f"  {'Balance':<14}  {'In [SI]':>14}  {'Out [SI]':>14}"
        f"  {'Source/Sink':>14}  {'Rel. error':>10}"
    )
    #                   label       In         Out       source/sink   error
    mass_row   = (
        f"  {'Mass [kg/s]':<14}  {m_in:>14.6e}  {m_out:>14.6e}"
        f"  {'—':>14}  {mass_err:>+10.4e}"
    )
    energy_row = (
        f"  {'Enthalpy [W]':<14}  {H_in:>14.3e}  {H_out:>14.3e}"
        f"  {Q_wall:>+14.3e}  {energy_err:>+10.4e}"
    )
    note_row   = (
        f"  {'':14}  {'':14}  {'':14}"
        f"  {'(Q_wall>0=heat-in)':>14}  {'':10}"
    )

    log.info("[MOL] Conservation check")
    log.info("[MOL] %s", sep)
    log.info("[MOL] %s", hdr)
    log.info("[MOL] %s", sep)
    log.info("[MOL] %s", mass_row)
    log.info("[MOL] %s", energy_row)
    log.info("[MOL] %s", note_row)
    log.info("[MOL] %s", sep)

    if abs(mass_err) > _MASS_TOL:
        log.warning(
            "[MOL] *** Mass balance error %.2e exceeds tolerance %.2e"
            " — check grid resolution or solver tolerances ***",
            mass_err, _MASS_TOL,
        )
    if abs(energy_err) > _ENERGY_TOL:
        log.warning(
            "[MOL] *** Energy balance error %.2e exceeds tolerance %.2e"
            " — check wall heat-transfer coefficient or grid resolution ***",
            energy_err, _ENERGY_TOL,
        )


__all__ = ["check_conservation"]
