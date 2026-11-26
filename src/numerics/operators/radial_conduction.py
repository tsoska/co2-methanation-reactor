from __future__ import annotations

import numpy as np

from .common import RadialOperatorResult, radial_axisymmetric_operator
from .method import RadialDiscretizationMethod, normalize_radial_discretization

def radial_conduction_operator_fvm(
    cells: int,
    radius_m: float,
    conductivity_W_m_K: float,
    wall_coefficient_W_m2_K: float,
    wall_temperature_K: float,
) -> RadialOperatorResult:
    return radial_axisymmetric_operator(
        cells,
        radius_m,
        conductivity_W_m_K,
        wall_coefficient=wall_coefficient_W_m2_K,
        wall_value=wall_temperature_K,
    )



def radial_conduction_operator_fem(
    cells: int,
    radius_m: float,
    conductivity_W_m_K: float,
    wall_coefficient_W_m2_K: float,
    wall_temperature_K: float,
) -> RadialOperatorResult:
    if cells < 2:
        raise ValueError("FEM radial conduction requires at least 2 radial degrees of freedom")
    if radius_m <= 0.0:
        raise ValueError("radius_m must be positive")

    nodes = np.linspace(0.0, float(radius_m), int(cells), dtype=float)
    mass = np.zeros((cells, cells), dtype=float)
    stiffness = np.zeros((cells, cells), dtype=float)
    source = np.zeros(cells, dtype=float)

    gauss_points = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    for element in range(cells - 1):
        left = nodes[element]
        right = nodes[element + 1]
        width = right - left
        if width <= 0.0:
            raise ValueError("FEM mesh has non-positive element width")

        integral_r = 0.5 * (right**2 - left**2)
        local_stiffness = conductivity_W_m_K * integral_r / (width**2) * np.asarray([[1.0, -1.0], [-1.0, 1.0]], dtype=float)

        local_mass = np.zeros((2, 2), dtype=float)
        for xi in gauss_points:
            radius = 0.5 * (right + left) + 0.5 * width * xi
            phi_left = (right - radius) / width
            phi_right = (radius - left) / width
            jacobian = 0.5 * width
            local_mass[0, 0] += radius * phi_left * phi_left * jacobian
            local_mass[0, 1] += radius * phi_left * phi_right * jacobian
            local_mass[1, 0] += radius * phi_right * phi_left * jacobian
            local_mass[1, 1] += radius * phi_right * phi_right * jacobian

        indices = (element, element + 1)
        for row_local, row_global in enumerate(indices):
            for col_local, col_global in enumerate(indices):
                mass[row_global, col_global] += local_mass[row_local, col_local]
                stiffness[row_global, col_global] += local_stiffness[row_local, col_local]

    if wall_coefficient_W_m2_K > 0.0:
        robin = float(radius_m) * float(wall_coefficient_W_m2_K)
        stiffness[-1, -1] += robin
        source[-1] += robin * float(wall_temperature_K)

    operator_matrix = -np.linalg.solve(mass, stiffness)
    source_vector = np.linalg.solve(mass, source)
    return RadialOperatorResult(matrix=operator_matrix, source=source_vector)


def radial_conduction_operator(
    cells: int,
    radius_m: float,
    conductivity_W_m_K: float,
    wall_coefficient_W_m2_K: float,
    wall_temperature_K: float,
    method: str = "fvm",
) -> RadialOperatorResult:
    selected = normalize_radial_discretization(method)
    if selected == RadialDiscretizationMethod.FVM:
        return radial_conduction_operator_fvm(
            cells,
            radius_m,
            conductivity_W_m_K,
            wall_coefficient_W_m2_K,
            wall_temperature_K,
        )
    if selected == RadialDiscretizationMethod.FEM:
        return radial_conduction_operator_fem(
            cells,
            radius_m,
            conductivity_W_m_K,
            wall_coefficient_W_m2_K,
            wall_temperature_K,
        )
    raise AssertionError("unreachable radial discretization branch")


__all__ = [
    "RadialOperatorResult",
    "radial_conduction_operator",
    "radial_conduction_operator_fvm",
    "radial_conduction_operator_fem",
]
