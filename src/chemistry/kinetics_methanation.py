from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from .mixture_properties import MixtureState
from .species_catalog import SpeciesCatalog
from .thermo_nasa import ATM_PA, RGAS


@dataclass(frozen=True)
class MethanationKineticsConfig:
	k0_mol_per_m3_s_atm_order: float = 1.8e4
	activation_energy_J_per_mol: float = 70_000.0
	reaction_order: float = 0.15
	catalyst_density_kg_per_m3: float = 1244.0
	effectiveness_factor: float = 1.0
	reversible: bool = True
	model_name: str = "project_default"
	zhang_apply_author_scaling: bool = True
	zhang_temperature_override_K: float | None = None


@dataclass(frozen=True)
class ReactionRateResult:
	forward_rate_mol_per_m3_s: float
	net_rate_mol_per_m3_s: float
	equilibrium_constant: float
	reaction_enthalpy_J_per_mol: float
	partial_pressures_atm: Dict[str, float]


class MethanationKinetics:
	stoichiometry = {"CO2": -1.0, "H2": -4.0, "CH4": 1.0, "H2O": 2.0}

	def __init__(self, catalog: SpeciesCatalog | None = None, config: MethanationKineticsConfig | None = None):
		self.catalog = catalog or SpeciesCatalog.methanation()
		self.config = config or MethanationKineticsConfig()

	@staticmethod
	def _safe(x: float, eps: float = 1e-300) -> float:
		return x if abs(x) > eps else eps

	def _project_default_rate(self, partial_atm: Dict[str, float], temperature_K: float) -> tuple[float, float]:
		k = self.config.catalyst_density_kg_per_m3 * self.config.k0_mol_per_m3_s_atm_order * np.exp(
			-self.config.activation_energy_J_per_mol / (RGAS * temperature_K)
		)
		n = self.config.reaction_order
		forward_drive = partial_atm["CO2"] ** n * partial_atm["H2"] ** (4.0 * n)
		equilibrium_constant = self.catalog.equilibrium_constant(temperature_K, self.stoichiometry)
		reverse_drive = 0.0
		if self.config.reversible:
			reverse_drive = partial_atm["CH4"] ** n * partial_atm["H2O"] ** (2.0 * n) / max(equilibrium_constant ** n, 1e-30)
		forward_rate = float(k * forward_drive)
		net_rate = float(self.config.effectiveness_factor * k * (forward_drive - reverse_drive))
		return forward_rate, net_rate

	# Historical benchmark rate variants: Zhang et al. (2020), doi:10.1016/j.ces.2019.115276.
	def _zhang_model_a_rate(self, T: float, partial_MPa: Dict[str, float]) -> float:
		k1 = 3.46e-4 * np.exp((77500.0 / RGAS) * (1.0 / 555.0 - 1.0 / T))
		KOH = 0.5 * np.exp((22400.0 / RGAS) * (1.0 / 555.0 - 1.0 / T))
		KH2 = 0.44 * np.exp((-6200.0 / RGAS) * (1.0 / 555.0 - 1.0 / T))
		Kmix = 0.88 * np.exp((-10000.0 / RGAS) * (1.0 / 555.0 - 1.0 / T))
		Keq = np.exp(4400.0 / T - 4.036)
		PH2 = max(partial_MPa.get("H2", 0.0), 0.0)
		PCO2 = max(partial_MPa.get("CO2", 0.0), 0.0)
		PCH4 = max(partial_MPa.get("CH4", 0.0), 0.0)
		PH2O = max(partial_MPa.get("H2O", 0.0), 0.0)
		denom = 1.0 + KOH * (PH2O / np.sqrt(self._safe(PH2))) + KH2 * np.sqrt(self._safe(PH2)) + Kmix * np.sqrt(self._safe(PCO2))
		driving = 1.0
		if self.config.reversible:
			driving = 1.0 - (PCH4 * PH2O**2) / self._safe((PH2**4) * PCO2 * Keq)
		rate_mol_per_gcat_s = k1 * np.sqrt(self._safe(PH2)) * np.sqrt(self._safe(PCO2)) / self._safe(denom) * driving
		if self.config.zhang_apply_author_scaling:
			rate_mol_per_gcat_s /= 8.0
		return float(rate_mol_per_gcat_s * 1000.0 * self.config.catalyst_density_kg_per_m3)

	def _zhang_model_b_rate(self, T: float, partial_MPa: Dict[str, float]) -> float:
		k = 6.41e-5 * np.exp((93600.0 / RGAS) * (1.0 / 555.0 - 1.0 / T))
		KOH = 0.62 * np.exp((64300.0 / RGAS) * (1.0 / 555.0 - 1.0 / T))
		Keq = 137.0 * (T ** -3.998) * np.exp(158700.0 / (RGAS * T))
		PH2 = max(partial_MPa.get("H2", 0.0), 0.0)
		PCO2 = max(partial_MPa.get("CO2", 0.0), 0.0)
		PCH4 = max(partial_MPa.get("CH4", 0.0), 0.0)
		PH2O = max(partial_MPa.get("H2O", 0.0), 0.0)
		denom = 1.0 + KOH * (PH2O / np.sqrt(self._safe(PH2)))
		driving = 1.0
		if self.config.reversible:
			driving = 1.0 - (PCH4 * PH2O**2) / self._safe((PH2**4) * PCO2 * Keq)
		rate_mol_per_gcat_s = k * (self._safe(PH2) ** 0.31) * (self._safe(PCO2) ** 0.16) / self._safe(denom) * driving
		return float(rate_mol_per_gcat_s * 1000.0 * self.config.catalyst_density_kg_per_m3)

	def _zhang_model_c_rate(self, T: float, partial_MPa: Dict[str, float]) -> float:
		k = 1.36e2 * np.exp(-2.28e4 / (RGAS * T))
		PCO2 = max(partial_MPa.get("CO2", 0.0), 0.0)
		rate_mol_per_gcat_h = k * PCO2 / (1.0 + 270.0 * PCO2)
		if self.config.zhang_apply_author_scaling:
			rate_mol_per_gcat_h /= 40.0
		rate_mol_per_gcat_s = rate_mol_per_gcat_h / 3600.0
		return float(rate_mol_per_gcat_s * 1000.0 * self.config.catalyst_density_kg_per_m3)

	def rate(self, state: MixtureState) -> ReactionRateResult:
		x = self.catalog.normalize_mole_fractions(state.mole_fractions)
		T = float(state.temperature_K)
		T_kinetics = float(self.config.zhang_temperature_override_K) if self.config.zhang_temperature_override_K is not None else T
		pressure_atm = state.pressure_Pa / ATM_PA
		pressure_MPa = state.pressure_Pa / 1.0e6
		partial = {name: max(x.get(name, 0.0) * pressure_atm, 0.0) for name in self.stoichiometry}
		partial_MPa = {name: max(x.get(name, 0.0) * pressure_MPa, 0.0) for name in self.stoichiometry}
		model_name = self.config.model_name.lower().strip()
		if model_name in {"project_default", "legacy", "arrhenius_power_law"}:
			forward_rate, net_rate = self._project_default_rate(partial, T_kinetics)
		elif model_name == "zhang_a":
			net_rate = self._zhang_model_a_rate(T_kinetics, partial_MPa)
			forward_rate = net_rate
		elif model_name == "zhang_b":
			net_rate = self._zhang_model_b_rate(T_kinetics, partial_MPa)
			forward_rate = net_rate
		elif model_name == "zhang_c":
			net_rate = self._zhang_model_c_rate(T_kinetics, partial_MPa)
			forward_rate = net_rate
		else:
			raise ValueError(f"Unknown kinetics model_name '{self.config.model_name}'")
		net_rate = float(self.config.effectiveness_factor * net_rate)
		forward_rate = float(self.config.effectiveness_factor * forward_rate)
		equilibrium_constant = self.catalog.equilibrium_constant(T, self.stoichiometry)
		reaction_enthalpy = self.catalog.reaction_delta_h_J_per_mol(T, self.stoichiometry)
		return ReactionRateResult(
			forward_rate_mol_per_m3_s=float(forward_rate),
			net_rate_mol_per_m3_s=float(net_rate),
			equilibrium_constant=float(equilibrium_constant),
			reaction_enthalpy_J_per_mol=float(reaction_enthalpy),
			partial_pressures_atm=partial,
		)


__all__ = ["MethanationKinetics", "MethanationKineticsConfig", "ReactionRateResult"]
