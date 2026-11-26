from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")


def save_full_2d_vs_steady_1d_methanation(full_2d_result, steady1d_result, output_png: Path):
    import matplotlib.pyplot as plt

    output_png.parent.mkdir(parents=True, exist_ok=True)
    z2 = np.asarray(full_2d_result.z_m)
    z1 = np.asarray(steady1d_result.z_m)
    profiles = [
        (np.asarray(full_2d_result.area_mean_temperature_K), np.asarray(steady1d_result.temperature_K), "Temperature [K]"),
        (np.asarray(full_2d_result.conversion_CO2), np.asarray(steady1d_result.conversion_CO2), "CO2 conversion [-]"),
        (np.asarray(full_2d_result.pressure_bar), np.asarray(steady1d_result.pressure_bar), "Pressure [bar]"),
        (np.asarray(full_2d_result.area_mean_mole_fraction["CH4"]), np.asarray(steady1d_result.mole_fractions["CH4"]), "CH4 mole fraction [-]"),
        (np.asarray(full_2d_result.area_mean_mole_fraction["CO2"]), np.asarray(steady1d_result.mole_fractions["CO2"]), "CO2 mole fraction [-]"),
        (np.asarray(full_2d_result.area_mean_mole_fraction["H2"]), np.asarray(steady1d_result.mole_fractions["H2"]), "H2 mole fraction [-]"),
        (np.asarray(full_2d_result.area_mean_mole_fraction["H2O"]), np.asarray(steady1d_result.mole_fractions["H2O"]), "H2O mole fraction [-]"),
        (np.asarray(full_2d_result.reaction_rate_mol_m3_s).mean(axis=1), np.asarray(steady1d_result.reaction_rate_mol_per_m3_s), "Rate [mol/m³/s]"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(19, 8), constrained_layout=True)
    for axis, (full_2d_values, ode_values, ylabel) in zip(axes.reshape(-1), profiles):
        axis.plot(z2, full_2d_values, label="Full 2D area mean", linewidth=2.2)
        axis.plot(z1, ode_values, label="Stiff 1D plug-flow ODE", linewidth=2.0, linestyle="--")
        axis.set_xlabel("Axial position z [m]")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3)
        axis.legend()
    fig.savefig(output_png, dpi=180)
    plt.close(fig)


__all__ = ["save_full_2d_vs_steady_1d_methanation"]
