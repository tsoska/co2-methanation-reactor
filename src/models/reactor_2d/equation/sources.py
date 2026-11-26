from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AxialMarchingScales:
    dz_m: float
    superficial_velocity_m_per_s: float
    mean_total_concentration_mol_m3: float
    volumetric_heat_capacity_J_m3_K: float


@dataclass(frozen=True)
class ReactionSourceTerms:
    rates_mol_m3_s: np.ndarray
    heat_release_W_m3: np.ndarray


def species_reaction_source(
    stoichiometric_coefficient: float,
    rates_mol_m3_s: np.ndarray,
    bed_porosity: float,
) -> np.ndarray:
    return stoichiometric_coefficient * np.asarray(rates_mol_m3_s, dtype=float) * (1.0 - bed_porosity)


def heat_advection_coefficient(
    volumetric_heat_capacity_J_m3_K: float,
    superficial_velocity_m_per_s: float,
    dz_m: float,
) -> float:
    return volumetric_heat_capacity_J_m3_K * superficial_velocity_m_per_s / dz_m


def species_advection_coefficient(superficial_velocity_m_per_s: float, dz_m: float) -> float:
    return superficial_velocity_m_per_s / dz_m


def total_flow_source_per_volume(
    stoichiometric_vector: np.ndarray,
    rates_mol_m3_s: np.ndarray,
    radial_weights: np.ndarray,
    bed_porosity: float,
) -> float:
    total_stoichiometric_change = float(np.sum(stoichiometric_vector))
    area_mean_rate = float(np.sum(np.asarray(radial_weights, dtype=float) * np.asarray(rates_mol_m3_s, dtype=float)))
    return total_stoichiometric_change * area_mean_rate * (1.0 - bed_porosity)


__all__ = [
    "AxialMarchingScales",
    "ReactionSourceTerms",
    "species_reaction_source",
    "heat_advection_coefficient",
    "species_advection_coefficient",
    "total_flow_source_per_volume",
]
