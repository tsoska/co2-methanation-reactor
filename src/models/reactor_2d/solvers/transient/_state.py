"""Cell-centred field packing for physical-time 2D MOL (not the axial MOL)."""
from __future__ import annotations

import numpy as np


def pack_state(concentrations: np.ndarray, temperature: np.ndarray) -> np.ndarray:
    """C shape (Ns,Nz,Nr) in mol/m3; T shape (Nz,Nr) in K."""
    c = np.asarray(concentrations, dtype=float)
    temp = np.asarray(temperature, dtype=float)
    if c.ndim != 3 or temp.shape != c.shape[1:]:
        raise ValueError("Expected concentration (Ns,Nz,Nr) and temperature (Nz,Nr)")
    return np.concatenate((c.ravel(), temp.ravel()))


def unpack_state(state: np.ndarray, n_species: int, nz: int, nr: int) -> tuple[np.ndarray, np.ndarray]:
    expected = (n_species + 1) * nz * nr
    vec = np.asarray(state, dtype=float)
    if vec.ndim != 1 or vec.size != expected:
        raise ValueError(f"State length must be {expected}, got {vec.shape}")
    split = n_species * nz * nr
    return vec[:split].reshape((n_species, nz, nr)), vec[split:].reshape((nz, nr))


__all__ = ["pack_state", "unpack_state"]
