from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LayerNumericalDiagnostics:
    layer_index: int
    species_matrix_condition: float
    temperature_matrix_condition: float
    axial_solver_nfev: int
    axial_solver_step_size_m: float
    min_concentration_mol_m3: float
    max_concentration_mol_m3: float
    min_temperature_K: float
    max_temperature_K: float
    pressure_bar: float
    total_molar_flow_mol_s: float
    eos_area_mean_relative_mismatch: float
    eos_max_relative_mismatch: float


def matrix_condition(matrix: np.ndarray) -> float:
    try:
        return float(np.linalg.cond(matrix))
    except np.linalg.LinAlgError:
        return float("inf")


def layer_diagnostics(
    layer_index: int,
    species_matrix: np.ndarray,
    temperature_matrix: np.ndarray,
    concentrations_mol_m3: np.ndarray,
    temperature_K: np.ndarray,
    pressure_Pa: float,
    total_molar_flow_mol_s: float,
    eos_area_mean_relative_mismatch: float = 0.0,
    eos_max_relative_mismatch: float = 0.0,
    axial_solver_nfev: int = 0,
    axial_solver_step_size_m: float = 0.0,
) -> LayerNumericalDiagnostics:
    return LayerNumericalDiagnostics(
        layer_index=int(layer_index),
        species_matrix_condition=matrix_condition(species_matrix),
        temperature_matrix_condition=matrix_condition(temperature_matrix),
        axial_solver_nfev=int(axial_solver_nfev),
        axial_solver_step_size_m=float(axial_solver_step_size_m),
        min_concentration_mol_m3=float(np.min(concentrations_mol_m3)),
        max_concentration_mol_m3=float(np.max(concentrations_mol_m3)),
        min_temperature_K=float(np.min(temperature_K)),
        max_temperature_K=float(np.max(temperature_K)),
        pressure_bar=float(pressure_Pa / 1.0e5),
        total_molar_flow_mol_s=float(total_molar_flow_mol_s),
        eos_area_mean_relative_mismatch=float(eos_area_mean_relative_mismatch),
        eos_max_relative_mismatch=float(eos_max_relative_mismatch),
    )


def diagnostics_rows(diagnostics: list[LayerNumericalDiagnostics]) -> list[dict]:
    return [diagnostic.__dict__.copy() for diagnostic in diagnostics]
