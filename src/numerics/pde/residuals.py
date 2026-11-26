from __future__ import annotations

import numpy as np


def linear_system_residual(matrix: np.ndarray, solution: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=float) @ np.asarray(solution, dtype=float) - np.asarray(rhs, dtype=float)


def residual_norms(residual: np.ndarray) -> dict[str, float]:
    data = np.asarray(residual, dtype=float)
    return {
        "l2": float(np.linalg.norm(data)),
        "linf": float(np.max(np.abs(data))) if data.size else 0.0,
    }


__all__ = ["linear_system_residual", "residual_norms"]
