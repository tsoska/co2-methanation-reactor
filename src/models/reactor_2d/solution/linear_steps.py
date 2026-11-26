from __future__ import annotations

import numpy as np

from ....numerics.solvers.linear_systems import solve_dense_linear_system_guarded
from ..equation.assembly import CoupledTransportStepSystem, SpeciesStepSystem, TemperatureStepSystem


def solve_species_step(system: SpeciesStepSystem) -> np.ndarray:
    next_concentrations = np.zeros_like(system.rhs_by_species, dtype=float)
    for index in range(system.rhs_by_species.shape[0]):
        next_concentrations[index] = solve_dense_linear_system_guarded(system.matrix, system.rhs_by_species[index])
    return next_concentrations


def solve_temperature_step(system: TemperatureStepSystem) -> np.ndarray:
    return solve_dense_linear_system_guarded(system.matrix, system.rhs)


def solve_coupled_transport_step(system: CoupledTransportStepSystem) -> tuple[np.ndarray, np.ndarray]:
    solution = solve_dense_linear_system_guarded(system.matrix, system.rhs)
    species_values = solution[: system.species_count * system.radial_cell_count]
    temperature_values = solution[system.species_count * system.radial_cell_count :]
    concentrations = species_values.reshape((system.species_count, system.radial_cell_count))
    temperature = temperature_values.reshape((system.radial_cell_count,))
    return concentrations, temperature


__all__ = [
    "solve_species_step",
    "solve_temperature_step",
    "solve_coupled_transport_step",
]
