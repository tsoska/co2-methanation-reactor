from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .sources import heat_advection_coefficient, species_advection_coefficient, species_reaction_source


@dataclass(frozen=True)
class SpeciesStepSystem:
    matrix: np.ndarray
    rhs_by_species: np.ndarray
    advection_coefficient: float


@dataclass(frozen=True)
class TemperatureStepSystem:
    matrix: np.ndarray
    rhs: np.ndarray
    advection_coefficient: float


@dataclass(frozen=True)
class CoupledTransportStepSystem:
    matrix: np.ndarray
    rhs: np.ndarray
    species_count: int
    radial_cell_count: int
    species_advection_coefficient: float
    heat_advection_coefficient: float


def assemble_species_step_system(
    concentrations_mol_m3: np.ndarray,
    radial_operator: np.ndarray,
    rates_mol_m3_s: np.ndarray,
    stoichiometric_vector: Sequence[float],
    bed_porosity: float,
    superficial_velocity_m_per_s: float,
    dz_m: float,
) -> SpeciesStepSystem:
    cell_count = int(concentrations_mol_m3.shape[1])
    identity = np.eye(cell_count)
    advective_species = species_advection_coefficient(superficial_velocity_m_per_s, dz_m)
    matrix = advective_species * identity - radial_operator
    rhs_by_species = np.zeros_like(concentrations_mol_m3, dtype=float)
    for index, coefficient in enumerate(stoichiometric_vector):
        source = species_reaction_source(coefficient, rates_mol_m3_s, bed_porosity)
        rhs_by_species[index] = advective_species * concentrations_mol_m3[index] + source
    return SpeciesStepSystem(matrix=matrix, rhs_by_species=rhs_by_species, advection_coefficient=advective_species)


def assemble_temperature_step_system(
    temperature_K: np.ndarray,
    radial_operator: np.ndarray,
    radial_source: np.ndarray,
    heat_release_W_m3: np.ndarray,
    volumetric_heat_capacity_J_m3_K: float,
    superficial_velocity_m_per_s: float,
    dz_m: float,
) -> TemperatureStepSystem:
    cell_count = int(temperature_K.shape[0])
    identity = np.eye(cell_count)
    advective_heat = heat_advection_coefficient(
        volumetric_heat_capacity_J_m3_K,
        superficial_velocity_m_per_s,
        dz_m,
    )
    matrix = advective_heat * identity - radial_operator
    rhs = advective_heat * temperature_K + radial_source + heat_release_W_m3
    return TemperatureStepSystem(matrix=matrix, rhs=rhs, advection_coefficient=advective_heat)


def assemble_coupled_transport_step_system(
    concentrations_mol_m3: np.ndarray,
    temperature_K: np.ndarray,
    species_radial_operator: np.ndarray,
    temperature_radial_operator: np.ndarray,
    temperature_radial_source: np.ndarray,
    rates_mol_m3_s: np.ndarray,
    heat_release_W_m3: np.ndarray,
    stoichiometric_vector: Sequence[float],
    bed_porosity: float,
    volumetric_heat_capacity_J_m3_K: float,
    superficial_velocity_m_per_s: float,
    dz_m: float,
) -> CoupledTransportStepSystem:
    species_count, radial_cell_count = concentrations_mol_m3.shape
    species_adv = species_advection_coefficient(superficial_velocity_m_per_s, dz_m)
    heat_adv = heat_advection_coefficient(volumetric_heat_capacity_J_m3_K, superficial_velocity_m_per_s, dz_m)
    block_size = species_count * radial_cell_count + radial_cell_count
    matrix = np.zeros((block_size, block_size), dtype=float)
    rhs = np.zeros(block_size, dtype=float)

    species_matrix = species_adv * np.eye(radial_cell_count) - species_radial_operator
    temperature_matrix = heat_adv * np.eye(radial_cell_count) - temperature_radial_operator
    for species_index, coefficient in enumerate(stoichiometric_vector):
        start = species_index * radial_cell_count
        stop = start + radial_cell_count
        source = species_reaction_source(coefficient, rates_mol_m3_s, bed_porosity)
        matrix[start:stop, start:stop] = species_matrix
        rhs[start:stop] = species_adv * concentrations_mol_m3[species_index] + source

    temperature_start = species_count * radial_cell_count
    temperature_stop = temperature_start + radial_cell_count
    matrix[temperature_start:temperature_stop, temperature_start:temperature_stop] = temperature_matrix
    rhs[temperature_start:temperature_stop] = heat_adv * temperature_K + temperature_radial_source + heat_release_W_m3
    return CoupledTransportStepSystem(
        matrix=matrix,
        rhs=rhs,
        species_count=species_count,
        radial_cell_count=radial_cell_count,
        species_advection_coefficient=species_adv,
        heat_advection_coefficient=heat_adv,
    )


__all__ = [
    "SpeciesStepSystem",
    "TemperatureStepSystem",
    "CoupledTransportStepSystem",
    "assemble_species_step_system",
    "assemble_temperature_step_system",
    "assemble_coupled_transport_step_system",
]
