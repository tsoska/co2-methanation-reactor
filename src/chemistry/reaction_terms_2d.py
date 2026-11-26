from __future__ import annotations

import numpy as np

from .mixture_properties import MixtureState


class Reactor2DReactionTermsMixin:
    def cell_reaction_terms(self, concentrations: np.ndarray, temperature: np.ndarray, pressure: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        total_concentration = self.floor_concentration(np.sum(concentrations, axis=0))

        rates = np.zeros(self.inputs.grid.Nr, dtype=float)
        enthalpies = np.zeros(self.inputs.grid.Nr, dtype=float)
        heat_release = np.zeros(self.inputs.grid.Nr, dtype=float)
        for cell in range(self.inputs.grid.Nr):
            mole_fraction = {
                name: float(self.safe_divide(concentrations[index, cell], total_concentration[cell]))
                for index, name in enumerate(self.species_order)
            }
            state = MixtureState(pressure_Pa=pressure, temperature_K=float(temperature[cell]), mole_fractions=mole_fraction)
            rate = self.kinetics.rate(state)
            rates[cell] = rate.net_rate_mol_per_m3_s
            enthalpies[cell] = rate.reaction_enthalpy_J_per_mol
            heat_release[cell] = -rate.reaction_enthalpy_J_per_mol * rate.net_rate_mol_per_m3_s * (1.0 - self.inputs.geometry.bed_porosity)
        return rates, enthalpies, heat_release


__all__ = ["Reactor2DReactionTermsMixin"]
