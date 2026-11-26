"""
State packing / unpacking for the Method-of-Lines MOL solver.

Primary species variable
------------------------
Y_i  -- mass fraction of species i  [kg_i / kg_mix]  (dimensionless)

Using mass fractions instead of molar concentrations eliminates the
advection-expansion term that would otherwise appear in the concentration
form because the total mass flux  G = rho_g * v_z  is conserved along z.

State vector layout (flat, length  Ns*Nr + Nr + 2)
---------------------------------------------------
    [ Y_1(r_0) ... Y_1(r_{Nr-1}),
      Y_2(r_0) ... Y_2(r_{Nr-1}),
      ...
      Y_Ns(r_0) ... Y_Ns(r_{Nr-1}),
      T(r_0)   ... T(r_{Nr-1}),
      P,
      F_tot ]

Conversion  Y_i -> C_i  (per radial cell, via ideal-gas EOS)
--------------------------------------------------------------
    M_mix(r) = 1 / sum_k( Y_k(r) / M_k )          [kg/mol]
    rho_g(r) = P * M_mix(r) / (R * T(r))           [kg/m3]
    C_i(r)   = Y_i(r) * rho_g(r) / M_i            [mol/m3]
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .....chemistry import RGAS


@dataclass(frozen=True)
class MolState:
    """Unpacked IVP state for one axial position.

    Attributes
    ----------
    Y_i : (Ns, Nr)  species mass fractions       [kg_i / kg_mix]
    C_i : (Ns, Nr)  molar concentrations         [mol/m3]   (derived)
    T   : (Nr,)     temperature                  [K]
    P   : float     pressure                     [Pa]
    F   : float     total molar flow             [mol/s]
    """

    Y_i: np.ndarray
    C_i: np.ndarray
    T:   np.ndarray
    P:   float
    F:   float


def pack_initial_state(
    init_C: np.ndarray,
    init_T: np.ndarray,
    init_P: float,
    init_F: float,
    M_i: np.ndarray,
) -> np.ndarray:
    """Build the initial IVP state vector from molar concentrations.

    Converts  C_i  ->  Y_i = rho_i / rho_mix  then flattens into
    [Y_i (all species, all r), T, P, F].

    Parameters
    ----------
    init_C : (Ns, Nr)  inlet molar concentrations  [mol/m3]
    init_T : (Nr,)     inlet temperature            [K]
    init_P : float     inlet pressure               [Pa]
    init_F : float     inlet total molar flow       [mol/s]
    M_i    : (Ns,)     molar masses                 [kg/mol]
    """
    rho_i   = init_C * M_i[:, None]                        # (Ns, Nr)  [kg/m3]
    rho_mix = np.sum(rho_i, axis=0)                        # (Nr,)     [kg/m3]
    Y_i     = rho_i / np.maximum(rho_mix, 1.0e-30)         # (Ns, Nr)  [-]
    return np.concatenate([Y_i.flatten(), init_T, [init_P, init_F]])


def unpack_state(
    y_vec: np.ndarray,
    Ns: int,
    Nr: int,
    M_i: np.ndarray,
    model,
    grid,
) -> MolState:
    """Unpack a flat IVP vector into a MolState and apply physical floors.

    Parameters
    ----------
    y_vec : flat state vector of length Ns*Nr + Nr + 2
    Ns    : number of species
    Nr    : number of radial cells
    M_i   : (Ns,) molar masses [kg/mol]
    model : reactor model (provides floor_value, floor_concentration)
    grid  : numerics grid config (provides floor constants)
    """
    Y_i_raw = y_vec[: Ns * Nr].reshape((Ns, Nr))
    T_raw   = y_vec[Ns * Nr : Ns * Nr + Nr]
    P_raw   = float(y_vec[-2])
    F_raw   = float(y_vec[-1])

    Y_i = np.maximum(Y_i_raw, 0.0)
    T   = model.floor_value(T_raw, grid.temperature_floor_K,              beta=0.1)
    P   = float(model.floor_value(P_raw, grid.pressure_floor_Pa,          beta=1e-4))
    F   = float(model.floor_value(F_raw, grid.total_flow_floor_mol_per_s, beta=1e12))

    # Y_i -> C_i  (cell-local ideal-gas EOS)
    inv_M_mix = np.sum(Y_i / M_i[:, None], axis=0)     # (Nr,)  [mol/kg]
    M_mix     = 1.0 / np.maximum(inv_M_mix, 1.0e-12)   # (Nr,)  [kg/mol]
    rho_g     = P * M_mix / (RGAS * T)                 # (Nr,)  [kg/m3]
    C_i       = Y_i * rho_g / M_i[:, None]             # (Ns, Nr) [mol/m3]
    C_i       = model.floor_concentration(C_i)

    return MolState(Y_i=Y_i, C_i=C_i, T=T, P=P, F=F)


__all__ = ["MolState", "pack_initial_state", "unpack_state"]
