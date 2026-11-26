from __future__ import annotations

from .species_catalog import SpeciesCatalog


def methanation_equilibrium_constant(temperature_K: float) -> float:
    return SpeciesCatalog.methanation().equilibrium_constant(
        temperature_K,
        {"CO2": -1.0, "H2": -4.0, "CH4": 1.0, "H2O": 2.0},
    )


__all__ = ["methanation_equilibrium_constant"]
