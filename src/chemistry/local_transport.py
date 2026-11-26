"""Vectorized form of the SpeciesCatalog dilute-gas transport model."""
import numpy as np
from .thermo_nasa import RGAS


class LocalGasTransport:
    def __init__(self, model):
        inlet = model.inputs.inlet
        self.species = [model.catalog.species[n] for n in model.species_order]
        self.mass = np.array([s.molecular_weight_kg_per_mol for s in self.species])
        self.mu_unit = np.array([model.catalog._species_viscosity(s, 1.) for s in self.species])
        self.xin = np.array([inlet.normalized_mole_fractions().get(n, 0.) for n in model.species_order])
        c = self.xin * inlet.pressure_Pa / (RGAS * inlet.temperature_K)
        self.reference = self.evaluate(c, np.asarray(inlet.temperature_K))

    def evaluate(self, c, t):
        shape = np.shape(t)
        temp = np.maximum(np.asarray(t).reshape(-1), 250.)
        conc = np.maximum(c.reshape(len(self.species), -1), 0.)
        total = conc.sum(axis=0)
        x = np.where(total > 1e-12, conc / np.maximum(total, 1e-12), self.xin[:, None])
        mu = self.mu_unit[:, None] * np.sqrt(temp)
        cv = np.stack([(s.nasa.cp_R(temp) - 1.) * RGAS / m for s, m in zip(self.species, self.mass)])
        def mix(values):
            return (np.sum(x * values, axis=0) + 1. / np.sum(x / values, axis=0)) / 2.
        viscosity = mix(mu)
        conductivity = mix(2.5 * mu * np.maximum(cv, 1.))
        density = np.maximum(self.mass @ conc, 1e-10)
        return tuple(v.reshape(shape) for v in (viscosity, conductivity, 1.2 * viscosity / density))

    def ratios(self, c, t):
        return tuple(v / ref for v, ref in zip(self.evaluate(c, t), self.reference))
