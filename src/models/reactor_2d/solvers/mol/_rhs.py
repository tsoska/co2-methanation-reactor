"""
RHS factory for the Method-of-Lines solver (mass-fraction formulation).

State vector layout
-------------------
  y = [ Y_1(r_1..r_Nr), ..., Y_Ns(r_1..r_Nr),   <- Ns×Nr mass fractions
        T(r_1..r_Nr),                              <- Nr temperatures
        P,                                         <- scalar pressure  [Pa]
        F ]                                        <- scalar total molar flow  [mol/s]

Equation set  (see inline comments in build_rhs for full derivations)
---------------------------------------------------------------------

  (S) Species  —  dY_i / dz   [kg_i/kg_mix / m]
  -----------------------------------------------------------
  Y_i  = mass fraction of species i (= ρ_i / ρ_g).
  G    = ρ_g · v_z  [kg/m²/s]  is the conserved total mass flux (dG/dz = 0).

      G · dY_i/dz = (1/r) ∂/∂r [r ρ_g D_eff ∂Y_i/∂r]
                  + M_i · ν_i · ṙ_rxn · (1 − ε)

      dY_i/dz = (D_r @ Y_i) / v_z
              + M_i · ν_i · ṙ_rxn · (1 − ε) / G

  D_r  is the Nr×Nr FVM matrix for  (1/r)∂/∂r[r D_eff ∂/∂r]
  with a zero-flux wall BC  (∂Y/∂r = 0 at r = R).

  (E) Temperature  —  dT / dz   [K/m]
  -----------------------------------------------------------
      ρ_g · cp_g · v_z · dT/dz
          = L_r_T.matrix @ T + L_r_T.source    <- radial conduction + wall BC  [W/m³]
          + heat_release                         <- Σ(-ΔH_rxn)·ṙ·(1-ε)        [W/m³]

  L_r_T is a named-tuple (matrix, source).
    matrix  ≈  (1/r)∂/∂r[r λ_eff ∂T/∂r]   with λ_eff from Bauer-Schlünder.
    source  carries the Robin wall-BC constant term: h_eff·T_wall·A_wall/V_cell.
  Rebuilt at every RHS call because λ_eff and h_eff depend on v_z.

  (P) Pressure  —  dP / dz   [Pa/m]
  -----------------------------------------------------------
      dP/dz = Ergun(v_z, geometry, mixture_properties)

  (F) Total molar flow  —  dF / dz   [mol/s/m]
  -----------------------------------------------------------
      dF/dz = Σ_i ν_i · <ṙ_rxn>_area · (1 − ε) · A_cross
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from .....physics.transport import PackedBedTransport
from ...equation.sources import total_flow_source_per_volume
from .._shared import (
    _local_transport_state,
    _temperature_radial_conduction_operator,
)
from ._reporter import MolProgressReporter
from ._state import unpack_state


def build_rhs(
    model,
    geometry,
    grid,
    D_r: np.ndarray,
    M_i: np.ndarray,
    z_eval: np.ndarray,
    reporter: MolProgressReporter,
    log_z_indices: list[int],
) -> tuple[Callable, dict]:
    """Build the RHS closure for the MOL IVP (mass-fraction formulation)."""
    Ns              = len(model.species_order)
    Nr              = grid.Nr
    porosity_factor = 1.0 - geometry.bed_porosity

    counters: dict[str, int] = {"rhs_evals": 0, "next_log_pointer": 0}

    def rhs(_z: float, state: np.ndarray) -> np.ndarray:
        counters["rhs_evals"] += 1

        s   = unpack_state(state, Ns, Nr, M_i, model, grid)
        Y_i = s.Y_i
        C_i = s.C_i
        T   = s.T
        P   = s.P
        F   = s.F

        v_z, properties = _local_transport_state(model, C_i, T, P, F)
        rho_g = properties.density_kg_per_m3
        cp_g  = properties.cp_mass_J_per_kg_K
        G     = rho_g * v_z

        L_r_T = _temperature_radial_conduction_operator(model, properties, v_z)
        rates, _enthalpies, heat_release = model.cell_reaction_terms(C_i, T, P)

        # ================================================================
        # (S)  Species  —  dY_i / dz
        # ================================================================
        #
        # Starting from the conservative species transport equation in
        # cylindrical coordinates (r, z), integrated over a radial FVM cell:
        #
        #   ∂(ρ_g v_z Y_i) / ∂z  =  (1/r) ∂/∂r [r ρ_g D_eff ∂Y_i/∂r]
        #                           + M_i · ν_i · ṙ_rxn · (1 - ε)
        #
        # The total mass flux  G = ρ_g · v_z  [kg/m²/s]  is conserved along z
        # (no net mass creation in the gas phase), so  ∂G/∂z = 0  and
        # the left-hand advection term simplifies to  G · ∂Y_i/∂z.
        #
        # Dividing both sides by G:
        #
        #   dY_i/dz = (1/v_z) · (1/r) ∂/∂r [r D_eff ∂Y_i/∂r]
        #             + (M_i · ν_i · ṙ_rxn · (1 - ε)) / G
        #
        # ── D_r  (Nr × Nr  FVM matrix, built once in solver.py) ──────────
        #
        #   D_r  approximates  (1/r) ∂/∂r [r D_eff ∂(·)/∂r]
        #   using a finite-volume discretisation on the Nr radial cells.
        #   D_eff = grid.radial_species_diffusivity_m2_s  [m²/s]  (uniform scalar).
        #   Wall BC: zero-flux  (∂Y_i/∂r = 0 at r = R)  → no boundary source.
        #   Units of  D_r @ Y_i:  [m²/s · kg/kg / m²] = [1/s]
        #   After dividing by v_z [m/s]:  [1/m]  = [dY/dz]  ✓
        #
        # ── Reaction source term ──────────────────────────────────────────
        #
        #   M_i [kg/mol] · ν_i [-] · ṙ_rxn [mol/m³/s] · (1-ε) [-]
        #   ─────────────────────────────────────────────────────────────
        #               G [kg/m²/s]
        #   = [kg/m³/s] / [kg/m²/s]  =  [1/m]  = [dY/dz]  ✓
        #
        #   ν_i is the net stoichiometric coefficient for species i (positive
        #   for products, negative for reactants).  ṙ_rxn is the volumetric
        #   reaction rate [mol_rxn/m³_bed/s].  The factor (1-ε) converts
        #   from catalyst volume to bed volume.
        # ================================================================
        dY_dz = np.empty_like(Y_i)
        for idx, nu in enumerate(model.stoichiometric_vector):
            dY_dz[idx] = (
                (D_r @ Y_i[idx]) / v_z
                + M_i[idx] * nu * rates * porosity_factor / G
            )

        # ================================================================
        # (E)  Temperature  —  dT / dz
        # ================================================================
        #
        # Steady-state energy balance on a radial FVM slice:
        #
        #   ρ_g · cp_g · v_z · ∂T/∂z  =  (1/r) ∂/∂r [r λ_eff ∂T/∂r]
        #                                 + (−ΔH_rxn) · ṙ_rxn · (1 − ε)
        #
        # Note: the unsteady accumulation term  ∂(ρ_cp_eff T)/∂t  is zero
        # in steady state, so the solid heat capacity  ρ_cat · cp_cat
        # does NOT appear here.  Only gas-phase properties matter.
        #
        # ── L_r_T  (named-tuple with .matrix and .source) ─────────────
        #
        #   L_r_T.matrix  approximates  (1/r) ∂/∂r [r λ_eff ∂T/∂r]  as a
        #   Nr × Nr FVM matrix.
        #
        #   λ_eff = max(λ_0, λ_Bauer-Schlünder(v_z))  [W/m/K]
        #   where λ_0 = grid.radial_thermal_conductivity_W_m_K.
        #
        #   Wall BC: Robin (convective)
        #     −λ_eff · ∂T/∂r|_R = h_eff · (T_surface − T_wall)
        #   where h_eff = 0.5 · (h_Li-Finlayson(v_z) + h_wall_config)  [W/m²/K].
        #   Linearising this BC introduces a constant flux at the outer cell:
        #     L_r_T.source  =  h_eff · T_wall · A_wall / V_cell  [W/m³]
        #   (the species operator has zero-flux BC, so it has no source vector)
        #
        #   Dividing by  ρ_g · cp_g · v_z  [J/m²/s/K]:
        #     units: [W/m³] / [J/m²/s/K] = [K/m] = [dT/dz]  ✓
        #
        #   heat_release  =  Σ_rxn (−ΔH_rxn) · ṙ_rxn · (1 − ε)  [W/m³]
        #   (returned directly by model.cell_reaction_terms)
        # ================================================================
        rho_g_cp_g_v_z = rho_g * cp_g * v_z
        dT_dz = (L_r_T.matrix @ T + L_r_T.source + heat_release) / rho_g_cp_g_v_z

        # ================================================================
        # (P)  Pressure  —  dP / dz       (F)  Total molar flow  —  dF / dz
        # ================================================================
        #
        # Ergun equation (packed bed):
        #
        #   dP/dz = − [ 150 μ (1-ε)² / (dp² ε³) · v_z
        #             + 1.75 ρ_g (1-ε) / (dp ε³) · v_z² ]
        #
        #   Units: [Pa/m]
        #   Implemented in PackedBedTransport.ergun_dPdz(geometry, properties, v_z)
        #
        # Total molar flow change due to reaction (mole number is NOT conserved):
        #
        #   dF/dz = Σ_i ν_i · <ṙ_rxn>_area · A_cross · (1 − ε)
        #
        #   where <ṙ_rxn>_area is the area-weighted mean reaction rate [mol/m³/s].
        #   Units: [mol/m³/s] · [m²] = [mol/s/m] → integrated over dz gives [mol/s]  ✓
        # ================================================================
        dP_dz = PackedBedTransport.ergun_dPdz(geometry, properties, v_z)
        dF_dz = (
            total_flow_source_per_volume(
                model.stoichiometric_vector, rates, model.weights, geometry.bed_porosity
            )
            * geometry.cross_section_area_m2
        )

        derivative = np.concatenate([dY_dz.flatten(), dT_dz, [dP_dz, dF_dz]])
        if not np.all(np.isfinite(derivative)):
            raise FloatingPointError("[MOL] RHS produced a non-finite derivative")

        ptr = counters["next_log_pointer"]
        while ptr < len(log_z_indices) and _z >= z_eval[log_z_indices[ptr]] - 1.0e-12:
            reporter.add_row(float(_z), counters["rhs_evals"], s, derivative)
            ptr += 1
        counters["next_log_pointer"] = ptr

        return derivative

    return rhs, counters


__all__ = ["build_rhs"]
