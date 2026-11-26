from __future__ import annotations

from typing import Dict, Mapping

import numpy as np

from .mixture_properties import MixtureProperties, MixtureState
from .thermo_nasa import NasaPolynomial, RGAS, SpeciesThermo


class SpeciesCatalog:
	def __init__(self, species: Mapping[str, SpeciesThermo]):
		self.species = dict(species)

	@classmethod
	def methanation(cls) -> "SpeciesCatalog":
		data = {
			"O2": (0.03200, 346e-12, 107.0,
				   [3.78245636E+00, -2.99673416E-03, 9.84730201E-06, -9.68129509E-09, 3.24372837E-12, -1.06394356E+03, 3.65767573E+00],
				   [3.28253784E+00, 1.48308754E-03, -7.57966669E-07, 2.09470555E-10, -2.16717794E-14, -1.08845772E+03, 5.45323129E+00]),
			"CO2": (0.04401, 330e-12, 244.0,
					[2.35677352E+00, 8.98459677E-03, -7.12356269E-06, 2.45919022E-09, -1.43699548E-13, -4.83719697E+04, 9.90105222E+00],
					[3.85746029E+00, 4.41437026E-03, -2.21481404E-06, 5.23490188E-10, -4.72084164E-14, -4.87591660E+04, 2.27163806E+00]),
			"H2": (0.00202, 289e-12, 38.0,
				   [2.34433112E+00, 7.98052075E-03, -1.94781510E-05, 2.01572094E-08, -7.37611761E-12, -9.17935173E+02, 6.83010238E-01],
				   [3.33727920E+00, -4.94024731E-05, 4.99456778E-07, -1.79566394E-10, 2.00255376E-14, -9.50158922E+02, -3.20502331E+00]),
			"CH4": (0.01604, 380e-12, 140.0,
					[5.14987613E+00, -1.36709788E-02, 4.91800599E-05, -4.84743026E-08, 1.66693956E-11, -1.02466476E+04, -4.64130376E+00],
					[7.48514950E-02, 1.33909467E-02, -5.73285809E-06, 1.22292535E-09, -1.01815230E-13, -9.46834459E+03, 1.84373180E+01]),
			"H2O": (0.01802, 265e-12, 572.0,
					[4.19864056E+00, -2.03643410E-03, 6.52040211E-06, -5.48797062E-09, 1.77197817E-12, -3.02937267E+04, -8.49032208E-01],
					[3.03399249E+00, 2.17691804E-03, -1.64072518E-07, -9.70419870E-11, 1.68200992E-14, -3.00042971E+04, 4.96677010E+00]),
			"CO": (0.02801, 376e-12, 98.0,
				   [3.57953347E+00, -6.10353680E-04, 1.01681433E-06, 9.07005884E-10, -9.04424499E-13, -1.43440860E+04, 3.50840928E+01],
				   [2.71518561E+00, 2.06252743E-03, -9.98825771E-07, 2.30053008E-10, -2.03647716E-14, -1.41518724E+04, 7.81868772E+00]),
			"N2": (0.02801, 364e-12, 97.0,
				   [3.29867700E+00, 1.40824040E-03, -3.96322200E-06, 5.64151500E-09, -2.44485400E-12, -1.02089990E+03, 3.95037200E+00],
				   [2.92664000E+00, 1.48797680E-03, -5.68476000E-07, 1.00970380E-10, -6.75335100E-15, -9.22797700E+02, 5.98052800E+00]),
		}
		species = {
			name: SpeciesThermo(
				name=name,
				molecular_weight_kg_per_mol=mw,
				lennard_jones_sigma_m=sigma,
				lennard_jones_epsilon_K=epsilon,
				nasa=NasaPolynomial(low=np.asarray(low, dtype=float), high=np.asarray(high, dtype=float)),
			)
			for name, (mw, sigma, epsilon, low, high) in data.items()
		}
		return cls(species)

	def normalize_mole_fractions(self, mole_fractions: Mapping[str, float]) -> Dict[str, float]:
		total = float(sum(max(v, 0.0) for v in mole_fractions.values()))
		if total <= 0.0:
			raise ValueError("Mole fractions must sum to a positive value")
		return {name: max(float(value), 0.0) / total for name, value in mole_fractions.items() if name in self.species}

	def mixture_properties(self, state: MixtureState) -> MixtureProperties:
		x = self.normalize_mole_fractions(state.mole_fractions)
		T = float(state.temperature_K)
		P = float(state.pressure_Pa)
		molecular_weight = sum(xi * self.species[name].molecular_weight_kg_per_mol for name, xi in x.items())
		cp_molar = sum(xi * self.species[name].cp_molar(T) for name, xi in x.items())
		cp_mass = cp_molar / molecular_weight
		density = P * molecular_weight / (RGAS * T)
		viscosities = {name: self._species_viscosity(self.species[name], T) for name in x}
		conductivities = {name: self._species_conductivity(self.species[name], T) for name in x}
		viscosity = self._wilke_like_average(x, viscosities)
		conductivity = self._wilke_like_average(x, conductivities)
		diffusivity = max(1e-12, 6.0 / 5.0 * viscosity / density)
		return MixtureProperties(
			molecular_weight_kg_per_mol=molecular_weight,
			density_kg_per_m3=density,
			cp_molar_J_per_mol_K=cp_molar,
			cp_mass_J_per_kg_K=cp_mass,
			viscosity_Pa_s=viscosity,
			conductivity_W_per_m_K=conductivity,
			diffusivity_m2_per_s=diffusivity,
		)

	def reaction_delta_h_J_per_mol(self, temperature_K: float | np.ndarray, stoichiometry: Mapping[str, float]) -> float | np.ndarray:
		return RGAS * temperature_K * sum(
			coefficient * self.species[name].nasa.h_RT(temperature_K)
			for name, coefficient in stoichiometry.items()
		)

	def equilibrium_constant(self, temperature_K: float | np.ndarray, stoichiometry: Mapping[str, float]) -> float | np.ndarray:
		delta_h_RT = sum(coefficient * self.species[name].nasa.h_RT(temperature_K) for name, coefficient in stoichiometry.items())
		delta_s_R = sum(coefficient * self.species[name].nasa.s_R(temperature_K) for name, coefficient in stoichiometry.items())
		res = np.exp(np.clip(-delta_h_RT + delta_s_R, -120.0, 120.0))
		return res if isinstance(temperature_K, np.ndarray) else float(res)

	@staticmethod
	def _species_viscosity(species: SpeciesThermo, temperature_K: float) -> float:
		return 5.0 * np.sqrt(np.pi * species.molecular_weight_kg_per_mol / 6.02214076e23 * 1.380649e-23 * temperature_K) / (16.0 * np.pi * species.lennard_jones_sigma_m**2)

	@staticmethod
	def _species_conductivity(species: SpeciesThermo, temperature_K: float) -> float:
		cv_mass = max(species.cp_mass(temperature_K) - RGAS / species.molecular_weight_kg_per_mol, 1.0)
		return 25.0 * np.sqrt(np.pi * species.molecular_weight_kg_per_mol / 6.02214076e23 * 1.380649e-23 * temperature_K) / (32.0 * np.pi * species.lennard_jones_sigma_m**2) * cv_mass

	@staticmethod
	def _wilke_like_average(x: Mapping[str, float], values: Mapping[str, float]) -> float:
		arithmetic = sum(x[name] * values[name] for name in x)
		harmonic = 1.0 / sum(x[name] / max(values[name], 1e-30) for name in x)
		return float(0.5 * (arithmetic + harmonic))


__all__ = ["SpeciesCatalog", "SpeciesThermo"]
