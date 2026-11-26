from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LinearSolveReport:
    solution: np.ndarray
    residual_norm: float
    condition_number: float


def solve_dense_linear_system(matrix: np.ndarray, rhs: np.ndarray, with_report: bool = False):
    solution = np.linalg.solve(matrix, rhs)
    if not with_report:
        return solution
    residual = matrix @ solution - rhs
    return LinearSolveReport(
        solution=solution,
        residual_norm=float(np.linalg.norm(residual)),
        condition_number=float(np.linalg.cond(matrix)),
    )


def solve_dense_linear_system_guarded(matrix: np.ndarray, rhs: np.ndarray, diagonal_shift: float = 1e-10):
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        scale = max(float(np.linalg.norm(matrix, ord=np.inf)), 1.0)
        shifted = matrix + diagonal_shift * scale * np.eye(matrix.shape[0])
        return np.linalg.solve(shifted, rhs)


__all__ = ["LinearSolveReport", "solve_dense_linear_system", "solve_dense_linear_system_guarded"]
