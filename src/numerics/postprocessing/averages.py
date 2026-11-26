from __future__ import annotations

import numpy as np


def area_average(values: np.ndarray, weights: np.ndarray) -> np.ndarray | float:
	data = np.asarray(values, dtype=float)
	if data.ndim == 1:
		return float(np.sum(weights * data))
	return np.sum(weights[None, :] * data, axis=1)


def bulk_mole_fractions_from_concentrations(
	concentrations: np.ndarray,
	species_order: tuple[str, ...],
	weights: np.ndarray,
	floor: float,
) -> dict[str, float]:
	mean_concentrations = [area_average(concentrations[index], weights) for index, _ in enumerate(species_order)]
	total = max(float(sum(mean_concentrations)), floor)
	return {name: float(mean_concentrations[index] / total) for index, name in enumerate(species_order)}


__all__ = ["area_average", "bulk_mole_fractions_from_concentrations"]
