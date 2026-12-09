"""Axial packed-bed transport correlations shared by the 1D and 2D models."""

import numpy as np


def edwards_richardson(molecular_diffusivity, superficial_velocity,
                       particle_diameter, bed_porosity):
    """Return the axial dispersion coefficient [m²/s] using interstitial speed."""
    # Keep imaginary perturbations used by the complex-step Jacobian.
    speed = np.where(superficial_velocity.real >= 0, superficial_velocity, -superficial_velocity)
    speed_length = speed * particle_diameter / bed_porosity
    return (0.73 * molecular_diffusivity
            + 0.5 * speed_length**2 / (speed_length + 9.7 * molecular_diffusivity))


def specchia_conductivities(gas_conductivity, pellet_conductivity, gas_volumetric_cp,
                            superficial_velocity, particle_diameter, tube_diameter, bed_porosity):
    """Return stagnant and flow-induced axial conductivities [W/(m K)], Specchia-type."""
    stagnant = gas_conductivity * (
        bed_porosity + (1.0 - bed_porosity)
        / (0.312 * bed_porosity**2.32 + (2.0 / 3.0) * gas_conductivity / pellet_conductivity)
    )
    speed = np.where(superficial_velocity.real >= 0, superficial_velocity, -superficial_velocity)
    dispersive = (gas_volumetric_cp * speed * particle_diameter
                  / (2.0 * (1.0 + 19.4 * (particle_diameter / tube_diameter)**2)))
    return stagnant, dispersive
