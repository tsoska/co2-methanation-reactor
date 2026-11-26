from __future__ import annotations

import numpy as np


def radial_face_gradients(cell_values: np.ndarray, edges_m: np.ndarray) -> np.ndarray:
    values = np.asarray(cell_values, dtype=float)
    edges = np.asarray(edges_m, dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    gradients = np.zeros(len(edges), dtype=float)
    gradients[1:-1] = (values[1:] - values[:-1]) / np.maximum(centers[1:] - centers[:-1], 1e-30)
    gradients[0] = 0.0
    gradients[-1] = gradients[-2] if len(gradients) > 2 else 0.0
    return gradients


def radial_diffusive_flux(cell_values: np.ndarray, edges_m: np.ndarray, coefficient: float) -> np.ndarray:
    return -coefficient * radial_face_gradients(cell_values, edges_m)


def axial_convective_flux(field_values: np.ndarray, velocity_m_s: float) -> np.ndarray:
    return velocity_m_s * np.asarray(field_values, dtype=float)


__all__ = ["axial_convective_flux", "radial_diffusive_flux", "radial_face_gradients"]
