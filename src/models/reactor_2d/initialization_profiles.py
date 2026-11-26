from __future__ import annotations

import numpy as np

from ...chemistry import RGAS


class Reactor2DInitializationMixin:
    def initial_profiles(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        x0 = self.inputs.inlet.normalized_mole_fractions()
        total_concentration = self.inputs.inlet.pressure_Pa / (RGAS * self.inputs.inlet.temperature_K)
        concentrations = np.vstack([
            np.full(self.inputs.grid.Nr, total_concentration * x0.get(name, 0.0), dtype=float)
            for name in self.species_order
        ])
        temperature = np.full(self.inputs.grid.Nr, self.inputs.inlet.temperature_K, dtype=float)
        return concentrations, temperature, float(self.inputs.inlet.pressure_Pa), float(self.inputs.inlet.total_molar_flow_mol_per_s)


__all__ = ["Reactor2DInitializationMixin"]
