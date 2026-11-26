from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class MixtureState:
	pressure_Pa: float
	temperature_K: float
	mole_fractions: Mapping[str, float]


@dataclass(frozen=True)
class MixtureProperties:
	molecular_weight_kg_per_mol: float
	density_kg_per_m3: float
	cp_molar_J_per_mol_K: float
	cp_mass_J_per_kg_K: float
	viscosity_Pa_s: float
	conductivity_W_per_m_K: float
	diffusivity_m2_per_s: float


def mole_fractions_from_flows(species_order: Sequence[str], flows_mol_per_s: Sequence[float]) -> Dict[str, float]:
	flows = np.maximum(np.asarray(flows_mol_per_s, dtype=float), 0.0)
	total = float(np.sum(flows))
	if total <= 0.0:
		return {name: 0.0 for name in species_order}
	return {name: float(flow / total) for name, flow in zip(species_order, flows)}


__all__ = ["MixtureProperties", "MixtureState", "mole_fractions_from_flows"]
