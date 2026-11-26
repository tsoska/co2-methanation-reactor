from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RGAS = 8.31446261815324
ATM_PA = 101325.0


# NASA seven-coefficient representation: McBride et al. (1993), NASA TM-4513.
@dataclass(frozen=True)
class NasaPolynomial:
	low: np.ndarray
	high: np.ndarray
	switch_temperature_K: float = 1000.0
	high_temperature_limit_K: float = 3500.0

	def coefficients(self, temperature_K: float | np.ndarray) -> np.ndarray:
		if isinstance(temperature_K, np.ndarray):
			return np.where(temperature_K[:, None] < self.switch_temperature_K, self.low, self.high).T
		if temperature_K < self.switch_temperature_K:
			return self.low
		return self.high

	def cp_R(self, temperature_K: float | np.ndarray) -> float | np.ndarray:
		a1, a2, a3, a4, a5, _, _ = self.coefficients(temperature_K)
		T = temperature_K
		return a1 + a2 * T + a3 * T**2 + a4 * T**3 + a5 * T**4

	def h_RT(self, temperature_K: float | np.ndarray) -> float | np.ndarray:
		a1, a2, a3, a4, a5, a6, _ = self.coefficients(temperature_K)
		T = temperature_K
		return a1 + a2 * T / 2.0 + a3 * T**2 / 3.0 + a4 * T**3 / 4.0 + a5 * T**4 / 5.0 + a6 / T

	def s_R(self, temperature_K: float | np.ndarray) -> float | np.ndarray:
		a1, a2, a3, a4, a5, _, a7 = self.coefficients(temperature_K)
		T = temperature_K
		return a1 * np.log(T) + a2 * T + a3 * T**2 / 2.0 + a4 * T**3 / 3.0 + a5 * T**4 / 4.0 + a7


@dataclass(frozen=True)
class SpeciesThermo:
	name: str
	molecular_weight_kg_per_mol: float
	lennard_jones_sigma_m: float
	lennard_jones_epsilon_K: float
	nasa: NasaPolynomial

	def cp_molar(self, temperature_K: float) -> float:
		return self.nasa.cp_R(temperature_K) * RGAS

	def cp_mass(self, temperature_K: float) -> float:
		return self.cp_molar(temperature_K) / self.molecular_weight_kg_per_mol


__all__ = ["ATM_PA", "NasaPolynomial", "RGAS", "SpeciesThermo"]
