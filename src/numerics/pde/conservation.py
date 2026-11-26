from __future__ import annotations

import numpy as np


def balance_error(inlet: float, outlet: float, integrated_source: float) -> float:
    return float(outlet - inlet - integrated_source)


def relative_balance_error(inlet: float, outlet: float, integrated_source: float, floor: float = 1e-30) -> float:
    return abs(balance_error(inlet, outlet, integrated_source)) / max(abs(inlet), abs(outlet), abs(integrated_source), floor)


def species_inventory(concentrations_mol_m3: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.sum(np.asarray(concentrations_mol_m3, dtype=float) * np.asarray(weights, dtype=float)[None, :], axis=1)


__all__ = ["balance_error", "relative_balance_error", "species_inventory"]
