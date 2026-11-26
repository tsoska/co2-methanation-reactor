from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RadialOperatorResult:
    matrix: np.ndarray
    source: np.ndarray


def radial_axisymmetric_operator(
    cells: int,
    radius_m: float,
    coefficient: float,
    wall_coefficient: float = 0.0,
    wall_value: float = 0.0,
) -> RadialOperatorResult:
    if cells < 1:
        raise ValueError("cells must be positive")
    if radius_m <= 0.0:
        raise ValueError("radius_m must be positive")

    deta = 1.0 / cells
    eta = (np.arange(cells, dtype=float) + 0.5) * deta
    operator = np.zeros((cells, cells), dtype=float)
    source = np.zeros(cells, dtype=float)

    for cell in range(cells):
        eta_cell = eta[cell]
        if cell > 0:
            eta_west = cell * deta
            west = coefficient / radius_m**2 * eta_west / (eta_cell * deta**2)
            operator[cell, cell - 1] += west
            operator[cell, cell] -= west

        eta_east = (cell + 1) * deta
        if cell < cells - 1:
            east = coefficient / radius_m**2 * eta_east / (eta_cell * deta**2)
            operator[cell, cell + 1] += east
            operator[cell, cell] -= east
        elif wall_coefficient > 0.0:
            wall = wall_coefficient / radius_m * eta_east / (eta_cell * deta)
            operator[cell, cell] -= wall
            source[cell] += wall * wall_value

    return RadialOperatorResult(matrix=operator, source=source)


__all__ = ["RadialOperatorResult", "radial_axisymmetric_operator"]